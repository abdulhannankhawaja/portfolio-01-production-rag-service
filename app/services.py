import logging
import uuid
from contextlib import nullcontext
from pathlib import Path

from app.config import Settings
from app.generation import (
    AGENTIC_REFUSAL_TEXT,
    SYSTEM_PROMPT,
    Generator,
    GenerationRateLimitError,
    GenerationResult,
    REFUSAL_TEXT,
)
from app.groq_generation import GroqGenerator
from app.guardrails import (
    contains_sensitive_output,
    is_grounded,
    validate_question,
)
from app.ingestion import extract_text, sha256_bytes, split_text
from app.observability import Observability
from app.schemas import Citation, DocumentOut, QuestionResponse
from app.storage import (
    DuplicateDocumentError,
    EmbeddingRateLimitError,
    VectorStore,
)
from app.web_search import (
    TavilySearch,
    WebSearchAuthenticationError,
    WebSearchError,
    WebSearchRateLimitError,
    WebSearchResult,
)

logger = logging.getLogger(__name__)


class ServiceError(Exception):
    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


def _document_response(document_id: str, item: dict) -> DocumentOut:
    filename = item["filename"]
    return DocumentOut(
        id=document_id,
        filename=filename,
        file_type=Path(filename).suffix.lower(),
        size_bytes=item.get("size_bytes", 0),
        chunk_count=item["chunk_count"],
        sha256=item["sha256"],
    )


class RAGService:
    """Coordinate upload, retrieval, generation, and response validation."""

    def __init__(
        self,
        store: VectorStore,
        generator: Generator,
        settings: Settings,
        telemetry: Observability | None = None,
        web_search: TavilySearch | None = None,
        fallback_generator: GroqGenerator | None = None,
    ):
        self.store = store
        self.generator = generator
        self.settings = settings
        self.telemetry = telemetry
        self.web_search = web_search
        self.fallback_generator = fallback_generator

    def upload_document(
        self,
        owner_id: str,
        filename: str,
        content: bytes,
    ) -> DocumentOut:
        suffix = Path(filename).suffix.lower()
        if suffix not in {".pdf", ".docx", ".txt", ".md", ".pptx"}:
            raise ServiceError(
                415,
                "Only PDF, DOCX, TXT, MD, and PPTX files are supported",
            )
        if not content:
            raise ServiceError(400, "Uploaded file is empty")
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if len(content) > max_bytes:
            raise ServiceError(413, f"File exceeds {self.settings.max_upload_mb} MB")

        sha256 = sha256_bytes(content)
        try:
            if self.store.has_hash(sha256, owner_id):
                raise ServiceError(409, "This document has already been uploaded")
            pages = extract_text(content, filename)
            tokenizer = (
                self.store.get_tokenizer()
                if hasattr(self.store, "get_tokenizer")
                else getattr(self.store, "tokenizer", None)
            )
            chunks = split_text(
                pages,
                self.settings.chunk_size,
                self.settings.chunk_overlap,
                tokenizer=tokenizer,
            )
            if not chunks:
                raise ServiceError(400, "Document contains no extractable text")
            document_id = str(uuid.uuid4())
            self.store.add_document(
                document_id,
                owner_id,
                sha256,
                filename,
                chunks,
                len(content),
            )
        except ServiceError:
            raise
        except DuplicateDocumentError as exc:
            raise ServiceError(409, "This document has already been uploaded") from exc
        except EmbeddingRateLimitError as exc:
            raise ServiceError(429, "Embedding provider rate limit exceeded") from exc
        except ValueError as exc:
            raise ServiceError(400, str(exc)) from exc
        except Exception as exc:
            raise ServiceError(503, "Document ingestion service is unavailable") from exc

        return DocumentOut(
            id=document_id,
            filename=filename,
            file_type=suffix,
            size_bytes=len(content),
            chunk_count=len(chunks),
            sha256=sha256,
        )

    def list_documents(self, owner_id: str) -> list[DocumentOut]:
        try:
            documents = []
            for document_id in self.store.list_document_ids(owner_id):
                item = self.store.get_document(document_id, owner_id)
                if item:
                    documents.append(_document_response(document_id, item))
            return documents
        except Exception as exc:
            raise ServiceError(503, "Document registry is unavailable") from exc

    def get_document(self, document_id: str, owner_id: str) -> DocumentOut:
        try:
            item = self.store.get_document(document_id, owner_id)
        except Exception as exc:
            raise ServiceError(503, "Document registry is unavailable") from exc
        if not item:
            raise ServiceError(404, "Document not found")
        return _document_response(document_id, item)

    def delete_document(self, document_id: str, owner_id: str) -> None:
        try:
            deleted = self.store.delete_document(document_id, owner_id)
        except Exception as exc:
            raise ServiceError(503, "Document deletion is incomplete") from exc
        if not deleted:
            raise ServiceError(404, "Document not found")

    def ask(
        self,
        question: str,
        top_k: int | None,
        owner_id: str,
    ) -> QuestionResponse:
        try:
            question = validate_question(question, self.settings.max_question_chars)
        except ValueError as exc:
            raise ServiceError(400, str(exc)) from exc

        try:
            retrieval_span = (
                self.telemetry.span(
                    "retrieval",
                    {
                        "top_k": top_k or self.settings.top_k,
                        "embedding_provider": self.settings.embedding_provider,
                    },
                )
                if self.telemetry
                else nullcontext()
            )
            with retrieval_span:
                retrieved = self.store.query(
                    question,
                    top_k or self.settings.top_k,
                    owner_id,
                )
        except EmbeddingRateLimitError as exc:
            raise ServiceError(429, "Embedding provider rate limit exceeded") from exc
        except Exception as exc:
            raise ServiceError(503, "Retrieval service is unavailable") from exc

        fetched = [
            {
                **chunk,
                "chunk_id": chunk.get("chunk_id", f"retrieved-{rank}"),
                "rank": rank,
            }
            for rank, chunk in enumerate(retrieved, start=1)
        ]
        agentic_enabled = self.settings.web_search_enabled
        if self.telemetry:
            with self.telemetry.span(
                "reranking",
                {"enabled": False, "strategy": "vector_similarity_order"},
            ) as span:
                span.skip("No separate reranker is configured")
            score_filter_span = self.telemetry.span(
                "score_diagnostics" if agentic_enabled else "score_filter",
                {"minimum_score": self.settings.min_retrieval_score},
            )
        else:
            score_filter_span = nullcontext()
        with score_filter_span:
            eligible = [
                chunk for chunk in fetched
                if self.settings.min_retrieval_score is None
                or chunk["score"] >= self.settings.min_retrieval_score
            ]
        if self.telemetry:
            self.telemetry.set_question_metrics(
                input_tokens=None,
                output_tokens=None,
                token_source="unavailable",
                cost_usd=0.0 if not self.generator.api_key else None,
                model=(
                    self.generator.model
                    if agentic_enabled or eligible
                    else "refusal"
                ),
                retrieved_chunks=len(fetched),
            )
        refusal_text = AGENTIC_REFUSAL_TEXT if agentic_enabled else REFUSAL_TEXT
        topic_clarification = (
            self.generator.generate_topic_clarification(question, fetched)
            if agentic_enabled
            else None
        )
        if not eligible and not agentic_enabled:
            if self.telemetry:
                with self.telemetry.span(
                    "llm_call",
                    {"provider": "not_called", "reason": "no_chunks_above_threshold"},
                ) as span:
                    span.skip("No retrieved chunks passed the score threshold")
            return self._response(
                REFUSAL_TEXT,
                [],
                fetched,
                "refusal",
                True,
                False,
            )

        if agentic_enabled and topic_clarification is not None:
            topic_span = (
                self.telemetry.span(
                    "topic_clarification",
                    {
                        "provider": "local",
                        "retrieved_chunks": len(fetched),
                    },
                )
                if self.telemetry
                else nullcontext()
            )
            with topic_span:
                generated = topic_clarification
            self._record_no_search_route("local", "short_topic_match")
        elif agentic_enabled:
            if not self.generator.api_key:
                raise ServiceError(
                    503,
                    "Agentic web search requires configured Gemini credentials",
                )
            if self.web_search is None:
                raise ServiceError(
                    503,
                    "Agentic web search is enabled but Tavily is not configured",
                )
            generation_stage = "document"
            try:
                active_generator = self.generator
                document_generation_span = (
                    self.telemetry.span(
                        "llm_call" if eligible else "extractive_generation",
                        {
                            "provider": "gemini" if eligible else "not_called",
                            "model": self.generator.model,
                            "retrieved_chunks": len(eligible),
                        },
                    )
                    if self.telemetry
                    else nullcontext()
                )
                try:
                    with document_generation_span:
                        generated = self.generator.generate(question, eligible)
                except GenerationRateLimitError as exc:
                    if self.fallback_generator is None:
                        raise
                    fallback_span = (
                        self.telemetry.span(
                            "llm_fallback",
                            {
                                "from_provider": "gemini",
                                "to_provider": "groq",
                                "reason": "rate_limit",
                            },
                        )
                        if self.telemetry
                        else nullcontext()
                    )
                    try:
                        with fallback_span:
                            generated = self.fallback_generator.generate(
                                question,
                                eligible,
                            )
                    except GenerationRateLimitError as fallback_exc:
                        raise ServiceError(
                            429,
                            "Gemini and Groq generation providers are rate-limited",
                        ) from fallback_exc
                    except Exception as fallback_exc:
                        raise ServiceError(
                            503,
                            "Groq fallback generation is unavailable",
                        ) from fallback_exc
                    active_generator = self.fallback_generator

                if generated.answerable:
                    self._record_no_search_route(
                        (
                            "groq"
                            if active_generator is self.fallback_generator
                            else "gemini"
                        ),
                        "document_answer",
                    )

                if not generated.answerable:
                    generation_stage = "web_fallback"
                    search_cache: dict[
                        tuple[str, str, tuple[str, ...]],
                        list[WebSearchResult],
                    ] = {}
                    routing_span_context = (
                        self.telemetry.span(
                            "agent_routing",
                            {
                                "provider": (
                                    "groq"
                                    if active_generator is self.fallback_generator
                                    else "gemini"
                                ),
                                "tool_selection": "AUTO",
                                "trigger": "document_refusal",
                            },
                        )
                        if self.telemetry
                        else nullcontext(None)
                    )
                    with routing_span_context as routing_span:
                        def observe_tool_call() -> None:
                            if routing_span is not None:
                                routing_span.attributes["tool_call_observed"] = True

                        def observe_route_decision(will_search: bool) -> None:
                            if routing_span is not None:
                                routing_span.attributes.update({
                                    "route_decision_observed": True,
                                    "tool_call_observed": will_search,
                                })

                        def perform_search(
                            query: str,
                            source_prefix: str,
                            include_domains: list[str] | None = None,
                        ):
                            search_key = (
                                query,
                                source_prefix,
                                tuple(include_domains or []),
                            )
                            if search_key in search_cache:
                                return search_cache[search_key]
                            if self.telemetry:
                                self.telemetry.set_web_search_performed(True)
                                search_context = self.telemetry.span(
                                    "web_search",
                                    {
                                        "provider": self.settings.web_search_provider,
                                        "success": False,
                                    },
                                )
                            else:
                                search_context = nullcontext(None)
                            with search_context as search_span:
                                results = self.web_search.search(
                                    query,
                                    source_prefix,
                                    include_domains or [],
                                )
                                if search_span is not None:
                                    search_span.attributes.update({
                                        "success": True,
                                        "result_count": len(results),
                                    })
                                search_cache[search_key] = results
                                return results

                        def generate_agentic(provider) -> GenerationResult:
                            return provider.generate_agentic(
                                question,
                                fetched,
                                perform_search,
                                self.settings.web_search_max_tool_calls,
                                post_search_span=(
                                    (
                                        lambda: self.telemetry.span(
                                            "post_search_generation"
                                        )
                                    )
                                    if self.telemetry
                                    else None
                                ),
                                on_tool_call=observe_tool_call,
                                on_route_decision=observe_route_decision,
                            )

                        try:
                            generated = generate_agentic(active_generator)
                        except GenerationRateLimitError:
                            if (
                                active_generator is not self.generator
                                or self.fallback_generator is None
                            ):
                                raise
                            if routing_span is not None:
                                routing_span.attributes.update({
                                    "provider": "groq",
                                    "fallback_reason": "gemini_rate_limit",
                                })
                            fallback_span = (
                                self.telemetry.span(
                                    "llm_fallback",
                                    {
                                        "from_provider": "gemini",
                                        "to_provider": "groq",
                                        "reason": "rate_limit",
                                    },
                                )
                                if self.telemetry
                                else nullcontext()
                            )
                            with fallback_span:
                                generated = generate_agentic(self.fallback_generator)
                        if routing_span is not None:
                            routing_span.attributes["tool_call_observed"] = (
                                generated.web_search_tool_called
                            )
            except GenerationRateLimitError as exc:
                raise ServiceError(429, "LLM rate limit exceeded") from exc
            except WebSearchRateLimitError as exc:
                raise ServiceError(429, "Web search provider rate limit exceeded") from exc
            except WebSearchAuthenticationError as exc:
                raise ServiceError(503, "Web search provider credentials were rejected") from exc
            except WebSearchError as exc:
                raise ServiceError(503, "Web search provider is unavailable") from exc
            except Exception as exc:
                root_error = exc
                while root_error.__cause__ is not None:
                    root_error = root_error.__cause__
                error_traceback = root_error.__traceback__
                while error_traceback is not None and error_traceback.tb_next is not None:
                    error_traceback = error_traceback.tb_next
                error_location = (
                    f"{Path(error_traceback.tb_frame.f_code.co_filename).name}:"
                    f"{error_traceback.tb_lineno}"
                    if error_traceback is not None
                    else "unknown"
                )
                logger.warning(
                    "answer generation failed stage=%s error_type=%s location=%s",
                    generation_stage,
                    type(root_error).__name__,
                    error_location,
                )
                raise ServiceError(503, "Answer generation is unavailable") from exc
        else:
            generation_span = (
                self.telemetry.span(
                    "llm_call" if self.generator.api_key else "extractive_generation",
                    {
                        "provider": "gemini" if self.generator.api_key else "local",
                        "model": self.generator.model,
                        "retrieved_chunks": len(eligible),
                    },
                )
                if self.telemetry
                else nullcontext()
            )
            try:
                with generation_span:
                    generated = self.generator.generate(question, eligible)
            except GenerationRateLimitError as exc:
                if self.fallback_generator is None:
                    raise ServiceError(429, "LLM rate limit exceeded") from exc
                fallback_span = (
                    self.telemetry.span(
                        "llm_fallback",
                        {
                            "from_provider": "gemini",
                            "to_provider": "groq",
                            "reason": "rate_limit",
                        },
                    )
                    if self.telemetry
                    else nullcontext()
                )
                try:
                    with fallback_span:
                        generated = self.fallback_generator.generate(
                            question,
                            eligible,
                        )
                except GenerationRateLimitError as fallback_exc:
                    raise ServiceError(
                        429,
                        "Gemini and Groq generation providers are rate-limited",
                    ) from fallback_exc
                except Exception as fallback_exc:
                    raise ServiceError(
                        503,
                        "Groq fallback generation is unavailable",
                    ) from fallback_exc
            except Exception as exc:
                raise ServiceError(503, "Answer generation is unavailable") from exc

        if self.telemetry:
            self.telemetry.set_question_metrics(
                input_tokens=generated.input_tokens,
                output_tokens=generated.output_tokens,
                token_source=generated.token_source,
                cost_usd=generated.cost_usd,
                model=generated.model,
                retrieved_chunks=len(fetched),
            )

            self.telemetry.set_answer_metrics(
                answer_source="none" if not generated.answerable else None,
                refusal=not generated.answerable,
                web_search_performed=generated.web_search_performed,
            )

        generation_chunks = fetched if agentic_enabled else eligible
        retrieved_by_id = {chunk["chunk_id"]: chunk for chunk in generation_chunks}
        if any(chunk_id not in retrieved_by_id for chunk_id in generated.cited_chunk_ids):
            raise ServiceError(503, "Answer generation returned invalid citations")
        if not generated.answerable:
            return self._response(
                AGENTIC_REFUSAL_TEXT if agentic_enabled else REFUSAL_TEXT,
                [],
                fetched,
                generated.model,
                True,
                False,
                answer_source="none",
                web_search_performed=generated.web_search_performed,
            )

        cited_ids = list(dict.fromkeys(generated.cited_chunk_ids))
        if not cited_ids and not generated.cited_web_source_ids:
            raise ServiceError(503, "Answer generation returned no citations")
        cited_chunks = [retrieved_by_id[chunk_id] for chunk_id in cited_ids]
        sources_by_id = {
            source.source_id: source
            for source in generated.web_sources
        }
        if any(source_id not in sources_by_id for source_id in generated.cited_web_source_ids):
            raise ServiceError(503, "Answer generation returned invalid web citations")
        cited_sources = [
            sources_by_id[source_id]
            for source_id in dict.fromkeys(generated.cited_web_source_ids)
        ]
        sensitive_values = (
            self.settings.gemini_api_key,
            self.settings.cohere_api_key,
            SYSTEM_PROMPT,
        )
        if contains_sensitive_output(generated.answer, sensitive_values):
            return self._response(
                refusal_text,
                [],
                fetched,
                "refusal",
                True,
                False,
                answer_source="none",
                web_search_performed=generated.web_search_performed,
            )

        answer = generated.answer.strip()
        markers = [
            *(f"[{index}]" for index in range(1, len(cited_chunks) + 1)),
            *(f"[web:{source.source_id}]" for source in cited_sources),
        ]
        answer += " " + " ".join(markers)
        trusted_sources = [
            {
                "source_id": source.source_id,
                "snippet": source.snippet,
            }
            for source in cited_sources
        ]
        if not is_grounded(answer, cited_chunks, trusted_sources):
            return self._response(
                refusal_text,
                [],
                fetched,
                "refusal",
                True,
                False,
                answer_source="none",
                web_search_performed=generated.web_search_performed,
            )
        answer_source = (
            "mixed"
            if cited_chunks and cited_sources
            else "documents"
            if cited_chunks
            else "web"
        )
        if self.telemetry:
            self.telemetry.set_answer_metrics(
                answer_source=answer_source,
                refusal=False,
                web_search_performed=generated.web_search_performed,
            )
        return self._response(
            answer,
            cited_chunks,
            fetched,
            generated.model,
            False,
            True,
            answer_source=answer_source,
            web_search_performed=generated.web_search_performed,
            web_sources=cited_sources,
        )

    def _record_no_search_route(self, provider: str, trigger: str) -> None:
        if self.telemetry is None:
            return
        with self.telemetry.span(
            "agent_routing",
            {
                "provider": provider,
                "trigger": trigger,
                "route_decision_observed": True,
                "tool_call_observed": False,
            },
        ):
            pass

    @staticmethod
    def _response(
        answer: str,
        cited_chunks: list[dict],
        retrieved: list[dict],
        model: str,
        refusal: bool,
        grounded: bool,
        *,
        answer_source: str = "none",
        web_search_performed: bool = False,
        web_sources: list[WebSearchResult] | None = None,
    ) -> QuestionResponse:
        def citation(chunk: dict, rank: int) -> Citation:
            return Citation(
                chunk_id=chunk["chunk_id"],
                document_id=chunk["document_id"],
                filename=chunk["filename"],
                page=chunk.get("page"),
                section=chunk.get("section"),
                chunk_index=chunk["chunk_index"],
                rank=chunk.get("rank", rank),
                text=chunk["text"],
                score=chunk["score"],
            )

        return QuestionResponse(
            answer=answer,
            citations=[
                citation(chunk, rank)
                for rank, chunk in enumerate(cited_chunks, start=1)
            ],
            retrieved_chunks=[
                citation(chunk, rank)
                for rank, chunk in enumerate(retrieved, start=1)
            ],
            grounded=grounded,
            refusal=refusal,
            model=model,
            answer_source=answer_source,
            web_search_performed=web_search_performed,
            web_sources=[
                {
                    "source_id": source.source_id,
                    "title": source.title,
                    "url": source.url,
                    "snippet": source.snippet,
                    "published_date": source.published_date,
                }
                for source in web_sources or []
            ],
        )
