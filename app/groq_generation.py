import json
import re
from dataclasses import asdict
from typing import Callable

import httpx

from app.generation import (
    AGENTIC_REFUSAL_TEXT,
    AGENTIC_SYSTEM_PROMPT,
    GenerationRateLimitError,
    GenerationResult,
    REFUSAL_TEXT,
    SYSTEM_PROMPT,
    WEB_SEARCH_DESCRIPTION,
    _safe_search_domains,
    estimate_tokens,
    normalize,
)
from app.web_search import WebSearchError, WebSearchResult


GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqGenerator:
    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        timeout_seconds: float = 30.0,
    ):
        if not api_key or not api_key.strip():
            raise ValueError("GROQ_API_KEY is required to use Groq")
        if not model or not model.strip():
            raise ValueError("GROQ_MODEL must not be empty")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

    def generate(self, question: str, chunks: list[dict]) -> GenerationResult:
        contents = json.dumps({
            "question": question,
            "retrieved_context": [
                {
                    "chunk_id": chunk.get("chunk_id", f"retrieved-{index}"),
                    "text": chunk["text"],
                }
                for index, chunk in enumerate(chunks, start=1)
            ],
        })
        response = self._completion([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": contents},
        ], json_mode=True)
        payload = self._json_content(response)
        answer = payload.get("answer")
        answerable = payload.get("answerable")
        cited_chunk_ids = payload.get("cited_chunk_ids")
        retrieved_ids = [
            chunk.get("chunk_id", f"retrieved-{index}")
            for index, chunk in enumerate(chunks, 1)
        ]
        self._validate_answer(
            answer,
            answerable,
            cited_chunk_ids,
            retrieved_ids,
            REFUSAL_TEXT,
        )
        input_tokens, output_tokens, token_source = self._usage(
            response,
            f"{SYSTEM_PROMPT}\n{contents}",
            answer,
        )
        return GenerationResult(
            answer.strip(),
            answerable,
            cited_chunk_ids,
            f"groq:{self.model}",
            input_tokens,
            output_tokens,
            token_source,
        )

    def generate_agentic(
        self,
        question: str,
        chunks: list[dict],
        web_search: Callable[[str, str, list[str]], list[WebSearchResult]],
        max_tool_calls: int,
        post_search_span: Callable | None = None,
        on_tool_call: Callable[[], None] | None = None,
        on_route_decision: Callable[[bool], None] | None = None,
    ) -> GenerationResult:
        if max_tool_calls < 1:
            raise ValueError("At least one web-search tool call must be allowed")
        contents = json.dumps({
            "question": question,
            "retrieved_context": [
                {
                    "chunk_id": chunk.get("chunk_id", f"retrieved-{index}"),
                    "document_id": chunk.get("document_id"),
                    "filename": chunk.get("filename"),
                    "page": chunk.get("page"),
                    "section": chunk.get("section"),
                    "chunk_index": chunk.get("chunk_index"),
                    "similarity_score": chunk.get("score"),
                    "text": chunk["text"],
                }
                for index, chunk in enumerate(chunks, start=1)
            ],
        })
        messages = [
            {"role": "system", "content": AGENTIC_SYSTEM_PROMPT},
            {"role": "user", "content": contents},
        ]
        tools = [{
            "type": "function",
            "function": {
                "name": "web_search",
                "description": WEB_SEARCH_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "A concise public-web search query.",
                        },
                        "include_domains": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Always provide this array. Include official domains "
                                "when the question names an institution or standard; "
                                "otherwise use an empty array."
                            ),
                        },
                    },
                    "required": ["query", "include_domains"],
                },
            },
        }]
        sources: list[WebSearchResult] = []
        tool_calls_used = 0
        search_performed = False
        tool_call_seen = False
        input_tokens = 0
        output_tokens = 0
        token_source = "provider"

        def record_usage(completion: dict, request_messages: list[dict]) -> None:
            nonlocal input_tokens, output_tokens, token_source
            message = self._message(completion)
            message_text = message.get("content")
            if message_text is None:
                message_text = json.dumps(message.get("tool_calls") or [])
            prompt_count, completion_count, source = self._usage(
                completion,
                f"{AGENTIC_SYSTEM_PROMPT}\n{json.dumps(request_messages)}",
                str(message_text),
            )
            input_tokens += prompt_count
            output_tokens += completion_count
            if source == "estimated":
                token_source = "estimated"

        response = self._completion(messages, tools=tools)
        record_usage(response, messages)
        message = self._message(response)
        calls = message.get("tool_calls") or []
        if on_route_decision is not None:
            on_route_decision(bool(calls))

        while calls:
            if not isinstance(calls, list):
                raise RuntimeError("Groq returned invalid web-search tool calls")
            tool_call_seen = True
            if on_tool_call is not None:
                on_tool_call()
            assistant_message = {
                "role": "assistant",
                "content": message.get("content"),
                "tool_calls": calls,
            }
            messages.append(assistant_message)
            for call in calls:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict) or function.get("name") != "web_search":
                    raise RuntimeError("Groq requested an unregistered function")
                try:
                    arguments = json.loads(function.get("arguments", ""))
                except (TypeError, ValueError) as exc:
                    raise RuntimeError("Groq returned invalid web-search arguments") from exc
                if (
                    not isinstance(arguments, dict)
                    or not {"query", "include_domains"} <= set(arguments)
                    or set(arguments) - {"query", "include_domains"}
                ):
                    raise RuntimeError("Groq returned invalid web-search arguments")
                call_id = call.get("id")
                query = arguments["query"]
                if not isinstance(call_id, str) or not call_id:
                    raise RuntimeError("Groq returned an invalid web-search call ID")
                if not isinstance(query, str) or not query.strip():
                    raise RuntimeError("Groq returned an invalid web-search query")
                include_domains = _safe_search_domains(
                    arguments["include_domains"],
                    question,
                )
                if tool_calls_used >= max_tool_calls:
                    result = {"error": "tool_call_limit_reached", "results": []}
                else:
                    question_terms = set(re.findall(r"[\w]+", question.casefold()))
                    safe_terms = [
                        term
                        for term in re.findall(r"[\w]+", query)
                        if term.casefold() in question_terms
                    ]
                    safe_query = " ".join(safe_terms) or question[:512]
                    tool_calls_used += 1
                    search_performed = True
                    found = web_search(
                        safe_query[:512],
                        f"search-{tool_calls_used}",
                        include_domains,
                    )
                    if not isinstance(found, list) or any(
                        not isinstance(item, WebSearchResult) for item in found
                    ):
                        raise RuntimeError("Web-search tool returned invalid sources")
                    known_ids = {source.source_id for source in sources}
                    if any(source.source_id in known_ids for source in found):
                        raise RuntimeError("Web-search tool returned duplicate source IDs")
                    sources.extend(found)
                    result = {"results": [asdict(source) for source in found]}
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": "web_search",
                    "content": json.dumps(result),
                })
            if tool_calls_used >= max_tool_calls:
                break
            if post_search_span is None:
                request_messages = list(messages)
                response = self._completion(messages, tools=tools)
            else:
                with post_search_span():
                    request_messages = list(messages)
                    response = self._completion(messages, tools=tools)
            record_usage(response, request_messages)
            message = self._message(response)
            calls = message.get("tool_calls") or []

        messages.append({
            "role": "user",
            "content": (
                "Return the final answer as a JSON object with answer (string), "
                "answerable (boolean), cited_chunk_ids (string array), and "
                "cited_web_source_ids (string array). Use only supplied evidence "
                "IDs. If evidence is insufficient, set answerable false, cite no "
                "sources, and use exactly this refusal text: "
                f"{AGENTIC_REFUSAL_TEXT!r}. Do not request more tools."
            ),
        })
        final_context = (
            post_search_span()
            if search_performed and post_search_span is not None
            else None
        )
        if final_context is None:
            final_response = self._completion(messages, json_mode=True)
        else:
            with final_context:
                final_response = self._completion(messages, json_mode=True)
        record_usage(final_response, messages)
        payload = self._json_content(final_response)
        answer = payload.get("answer")
        answerable = payload.get("answerable")
        cited_chunk_ids = payload.get("cited_chunk_ids")
        cited_web_source_ids = payload.get("cited_web_source_ids")
        retrieved_ids = [
            chunk.get("chunk_id", f"retrieved-{index}")
            for index, chunk in enumerate(chunks, 1)
        ]
        self._validate_answer(
            answer,
            answerable,
            cited_chunk_ids,
            retrieved_ids,
            AGENTIC_REFUSAL_TEXT,
            require_chunk_citation=False,
        )
        if (
            not isinstance(cited_web_source_ids, list)
            or any(not isinstance(item, str) for item in cited_web_source_ids)
        ):
            raise RuntimeError("Groq returned invalid web citations")
        returned_source_ids = {source.source_id for source in sources}
        if any(source_id not in returned_source_ids for source_id in cited_web_source_ids):
            raise RuntimeError("Groq cited a web source that was not returned")
        if answerable and not (cited_chunk_ids or cited_web_source_ids):
            raise RuntimeError("An answerable response must cite its evidence")
        if not answerable and cited_web_source_ids:
            raise RuntimeError("A refusal cannot include citations")
        if not answerable and normalize(answer) != normalize(AGENTIC_REFUSAL_TEXT):
            raise RuntimeError("A refusal must use the required refusal text")

        return GenerationResult(
            answer=answer.strip(),
            answerable=answerable,
            cited_chunk_ids=cited_chunk_ids,
            model=f"groq:{self.model}",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            token_source=token_source,
            cited_web_source_ids=cited_web_source_ids,
            web_sources=sources,
            web_search_performed=search_performed,
            web_search_tool_called=tool_call_seen,
        )

    def _completion(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        json_mode: bool = False,
    ) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools is not None:
            payload.update({"tools": tools, "tool_choice": "auto"})
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            response = httpx.post(
                GROQ_CHAT_COMPLETIONS_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise RuntimeError("Groq provider timed out") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError("Groq provider is unavailable") from exc
        if response.status_code == 429:
            raise GenerationRateLimitError("Groq rate limit exceeded")
        if response.status_code >= 400:
            raise RuntimeError(
                f"Groq provider rejected the request (HTTP {response.status_code})"
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise RuntimeError("Groq returned invalid JSON") from exc
        if not isinstance(body, dict):
            raise RuntimeError("Groq returned an invalid response")
        return body

    @staticmethod
    def _message(response: dict) -> dict:
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError("Groq returned an invalid completion")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise RuntimeError("Groq returned an invalid completion message")
        return message

    @classmethod
    def _json_content(cls, response: dict) -> dict:
        content = cls._message(response).get("content")
        if not isinstance(content, str):
            raise RuntimeError("Groq returned an empty structured response")
        try:
            payload = json.loads(content)
        except ValueError as exc:
            raise RuntimeError("Groq returned invalid structured output") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("Groq returned invalid structured output")
        return payload

    @staticmethod
    def _validate_answer(
        answer: object,
        answerable: object,
        cited_chunk_ids: object,
        retrieved_ids: list[str],
        refusal_text: str,
        require_chunk_citation: bool = True,
    ) -> None:
        if (
            not isinstance(answer, str)
            or not answer.strip()
            or not isinstance(answerable, bool)
            or not isinstance(cited_chunk_ids, list)
            or any(not isinstance(item, str) for item in cited_chunk_ids)
        ):
            raise RuntimeError("Groq returned invalid structured answer")
        if any(chunk_id not in retrieved_ids for chunk_id in cited_chunk_ids):
            raise RuntimeError("Groq cited a chunk that was not retrieved")
        if answerable and require_chunk_citation and not cited_chunk_ids:
            raise RuntimeError("An answerable response must cite retrieved chunks")
        if not answerable and cited_chunk_ids:
            raise RuntimeError("A refusal cannot include citations")
        if not answerable and normalize(answer) != normalize(refusal_text):
            raise RuntimeError("A refusal must use the required refusal text")
        if answerable and normalize(answer) == normalize(refusal_text):
            raise RuntimeError("A refusal cannot be marked answerable")

    @staticmethod
    def _usage(
        response: dict,
        request_text: str,
        answer: str,
    ) -> tuple[int, int, str]:
        usage = response.get("usage")
        if isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
            if (
                isinstance(prompt_tokens, int)
                and not isinstance(prompt_tokens, bool)
                and prompt_tokens >= 0
                and isinstance(completion_tokens, int)
                and not isinstance(completion_tokens, bool)
                and completion_tokens >= 0
            ):
                return prompt_tokens, completion_tokens, "provider"
        return estimate_tokens(request_text), estimate_tokens(answer), "estimated"
