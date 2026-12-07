import json
from types import SimpleNamespace

import pytest

from app.generation import GenerationRateLimitError
from app.groq_generation import GroqGenerator
from app.web_search import WebSearchResult


def groq_response(content=None, *, tool_calls=None, usage=None):
    return SimpleNamespace(
        status_code=200,
        json=lambda: {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls,
                },
            }],
            "usage": usage or {"prompt_tokens": 20, "completion_tokens": 8},
        },
    )


def test_groq_document_generation_uses_structured_json_and_validates_citations(
    monkeypatch,
):
    payload = json.dumps({
        "answer": "The passage says the answer is supported.",
        "answerable": True,
        "cited_chunk_ids": ["doc-1:0"],
    })
    requests = []
    monkeypatch.setattr(
        "app.groq_generation.httpx.post",
        lambda url, **kwargs: (
            requests.append((url, kwargs))
            or groq_response(payload)
        ),
    )

    result = GroqGenerator("test-key", "openai/gpt-oss-20b").generate(
        "What is supported?",
        [{"chunk_id": "doc-1:0", "text": "The passage says the answer is supported."}],
    )

    assert result.model == "groq:openai/gpt-oss-20b"
    assert result.cited_chunk_ids == ["doc-1:0"]
    assert result.input_tokens == 20
    assert requests[0][1]["json"]["response_format"] == {"type": "json_object"}
    assert requests[0][1]["headers"]["Authorization"] == "Bearer test-key"


def test_groq_generation_preserves_rate_limit_signal(monkeypatch):
    def rate_limited(*args, **kwargs):
        return SimpleNamespace(status_code=429)

    monkeypatch.setattr("app.groq_generation.httpx.post", rate_limited)

    with pytest.raises(GenerationRateLimitError, match="Groq rate limit"):
        GroqGenerator("test-key", "openai/gpt-oss-20b").generate(
            "Question?",
            [{"chunk_id": "doc-1:0", "text": "Context."}],
        )


def test_groq_generation_rejects_unretrieved_citations(monkeypatch):
    payload = json.dumps({
        "answer": "Unsupported answer.",
        "answerable": True,
        "cited_chunk_ids": ["not-retrieved"],
    })
    monkeypatch.setattr(
        "app.groq_generation.httpx.post",
        lambda *args, **kwargs: groq_response(payload),
    )

    with pytest.raises(RuntimeError, match="not retrieved"):
        GroqGenerator("test-key", "openai/gpt-oss-20b").generate(
            "Question?",
            [{"chunk_id": "doc-1:0", "text": "Retrieved context."}],
        )


def test_groq_agentic_generation_runs_search_and_validates_web_citations(monkeypatch):
    source = WebSearchResult(
        source_id="search-1-1",
        title="Public fact",
        url="https://example.org/fact",
        snippet="The public fact is 42.",
    )
    final = json.dumps({
        "answer": "The public fact is 42.",
        "answerable": True,
        "cited_chunk_ids": [],
        "cited_web_source_ids": [source.source_id],
    })
    calls = [
        groq_response(
            tool_calls=[{
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "web_search",
                    "arguments": json.dumps({
                        "query": "public fact",
                        "include_domains": [],
                    }),
                },
            }],
        ),
        groq_response("The search result is sufficient."),
        groq_response(final),
    ]
    requests = []

    def post(url, **kwargs):
        requests.append(kwargs["json"])
        return calls.pop(0)

    monkeypatch.setattr("app.groq_generation.httpx.post", post)
    search_calls = []
    route_decisions = []
    tool_observations = []

    result = GroqGenerator("test-key", "openai/gpt-oss-20b").generate_agentic(
        "What is the public fact?",
        [],
        lambda query, source_prefix, domains: (
            search_calls.append((query, source_prefix, domains)) or [source]
        ),
        max_tool_calls=2,
        on_route_decision=route_decisions.append,
        on_tool_call=lambda: tool_observations.append(True),
    )

    assert route_decisions == [True]
    assert tool_observations == [True]
    assert search_calls == [("public fact", "search-1", [])]
    assert result.cited_web_source_ids == [source.source_id]
    assert result.web_search_performed is True
    assert result.web_search_tool_called is True
    assert result.input_tokens == 60
    assert requests[0]["tools"][0]["function"]["name"] == "web_search"
    assert requests[-1]["response_format"] == {"type": "json_object"}
