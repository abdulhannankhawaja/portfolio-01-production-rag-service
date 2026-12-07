import argparse
from datetime import date
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
from urllib.parse import urlsplit

import pymupdf
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.generation import Generator  # noqa: E402
from app.groq_generation import GroqGenerator  # noqa: E402
from app.ingestion import clean_text  # noqa: E402
from app.observability import Observability  # noqa: E402
from app.services import RAGService, ServiceError  # noqa: E402
from app.storage import VectorStore  # noqa: E402
from app.web_search import TavilySearch  # noqa: E402


DATASET_PATH = ROOT / "eval" / "agentic_golden.json"
OUTPUT_PATH = ROOT / "eval" / "results" / "agentic_latest.json"
REPORT_PATH = ROOT / "docs" / "EVAL.md"
REPORT_MARKER = "## Agentic Web Search Evaluation"
EXPECTED_COUNTS = {"documents": 5, "web": 5, "unsupported": 2}


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _validate_http_url(value: str) -> str:
    try:
        parts = urlsplit(value)
        if (
            parts.scheme.casefold() not in {"http", "https"}
            or not parts.hostname
            or parts.username is not None
            or parts.password is not None
        ):
            raise ValueError
        parts.port
    except ValueError as exc:
        raise ValueError(f"Invalid HTTP(S) URL: {value}") from exc
    return parts.hostname.casefold()


def load_and_validate_cases() -> list[dict]:
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or len(cases) != 12:
        raise ValueError("The agentic evaluation extension must contain exactly 12 cases")
    ids = [case.get("id") for case in cases if isinstance(case, dict)]
    if len(ids) != len(cases) or any(not item for item in ids) or len(set(ids)) != 12:
        raise ValueError("Every agentic case must have a unique, non-empty id")

    required = {
        "id",
        "question",
        "category",
        "expected_search",
        "expected_answerable",
        "reference_answer",
        "expected_key_facts",
        "expected_document_pages",
        "evidence",
        "acceptable_web_domains",
        "reference_urls",
        "evaluation_notes",
    }
    counts = {category: 0 for category in EXPECTED_COUNTS}
    loaded_pages: dict[str, list[str]] = {}
    for case in cases:
        missing = required - set(case)
        if missing:
            raise ValueError(f"{case['id']}: missing fields {sorted(missing)}")
        category = case["category"]
        if category not in EXPECTED_COUNTS:
            raise ValueError(f"{case['id']}: invalid category {category!r}")
        counts[category] += 1
        expected_search = category != "documents"
        expected_answerable = category != "unsupported"
        if (
            not isinstance(case["expected_search"], bool)
            or case["expected_search"] != expected_search
            or not isinstance(case["expected_answerable"], bool)
            or case["expected_answerable"] != expected_answerable
        ):
            raise ValueError(f"{case['id']}: category and expected labels disagree")
        if not isinstance(case["question"], str) or not case["question"].strip():
            raise ValueError(f"{case['id']}: question must be non-empty")
        if not isinstance(case["expected_key_facts"], list) or not isinstance(
            case["evidence"], list
        ):
            raise ValueError(f"{case['id']}: facts and evidence must be arrays")

        pages_from_evidence: dict[str, set[int]] = {}
        for item in case["evidence"]:
            filename = item.get("document")
            page_number = item.get("page")
            quote = item.get("text")
            if (
                not isinstance(filename, str)
                or Path(filename).name != filename
                or not isinstance(page_number, int)
                or page_number < 1
                or not isinstance(quote, str)
                or not quote.strip()
            ):
                raise ValueError(f"{case['id']}: invalid document evidence record")
            path = ROOT / "corpus" / filename
            if not path.is_file():
                raise ValueError(f"{case['id']}: corpus document does not exist: {filename}")
            if filename not in loaded_pages:
                with pymupdf.open(path) as document:
                    loaded_pages[filename] = [
                        clean_text(page.get_text("text"))
                        for page in document
                    ]
            if page_number > len(loaded_pages[filename]):
                raise ValueError(f"{case['id']}: evidence page is outside {filename}")
            if normalize(quote) not in normalize(loaded_pages[filename][page_number - 1]):
                raise ValueError(
                    f"{case['id']}: evidence quote is absent from "
                    f"{filename} page {page_number}"
                )
            pages_from_evidence.setdefault(filename, set()).add(page_number)

        declared_pages = {
            entry["document"]: set(entry["pages"])
            for entry in case["expected_document_pages"]
        }
        if category == "documents":
            if not case["evidence"] or not declared_pages:
                raise ValueError(f"{case['id']}: document cases need verified evidence")
            if pages_from_evidence != declared_pages:
                raise ValueError(f"{case['id']}: evidence pages disagree with expected pages")
            if not case["expected_key_facts"]:
                raise ValueError(f"{case['id']}: document cases need expected key facts")
        elif case["evidence"] or declared_pages:
            raise ValueError(f"{case['id']}: non-document cases cannot cite corpus evidence")

        domains = case["acceptable_web_domains"]
        references = case["reference_urls"]
        if not isinstance(domains, list) or not isinstance(references, list):
            raise ValueError(f"{case['id']}: web domains and URLs must be arrays")
        if (
            any(not isinstance(domain, str) or not domain.strip() for domain in domains)
            or any(not isinstance(reference, str) for reference in references)
        ):
            raise ValueError(f"{case['id']}: web domains and references must be strings")
        for reference in references:
            _validate_http_url(reference)
        if category == "web":
            if not domains or not references or not case["expected_key_facts"]:
                raise ValueError(f"{case['id']}: web cases need facts and trusted references")
            if any(
                not any(
                    host == domain.casefold()
                    or host.endswith("." + domain.casefold())
                    for domain in domains
                )
                for host in (_validate_http_url(url) for url in references)
            ):
                raise ValueError(f"{case['id']}: reference URL is outside accepted domains")
        elif domains or references:
            raise ValueError(f"{case['id']}: only web cases may declare web references")
        if category == "unsupported" and case["expected_key_facts"]:
            raise ValueError(f"{case['id']}: unsupported cases cannot claim expected facts")

    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Agentic dataset composition must be {EXPECTED_COUNTS}")
    return cases


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 2) if values else None


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 2) if values else None


def _p95(values: list[float]) -> float | None:
    if len(values) < 20:
        return None
    return round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 2)


def _routing_metrics(cases_results: list[dict], dataset_size: int) -> dict:
    observed = [
        item for item in cases_results if item["actual_search"] is not None
    ]
    tp = sum(
        item["expected_search"] and item["actual_search"] is True
        for item in observed
    )
    tn = sum(
        not item["expected_search"] and item["actual_search"] is False
        for item in observed
    )
    fp = sum(
        not item["expected_search"] and item["actual_search"] is True
        for item in observed
    )
    fn = sum(
        item["expected_search"] and item["actual_search"] is False
        for item in observed
    )
    return {
        "accuracy": (tp + tn) / len(observed) if observed else None,
        "observed_decisions": len(observed),
        "unobserved_decisions": dataset_size - len(observed),
        "correct_searches": tp,
        "correct_no_searches": tn,
        "false_web_searches": fp,
        "missed_web_searches": fn,
        "confusion_matrix": {
            "true_positive_search": tp,
            "true_negative_no_search": tn,
            "false_positive_search": fp,
            "false_negative_missed_search": fn,
        },
    }


def _source_domain_matches(source, case: dict) -> bool:
    try:
        hostname = _validate_http_url(source.url)
    except ValueError:
        return False
    return any(
        hostname == domain.casefold() or hostname.endswith("." + domain.casefold())
        for domain in case["acceptable_web_domains"]
    )


def _case_quality(case: dict, result) -> dict:
    answer_text = normalize(result.answer)
    key_facts = case["expected_key_facts"]
    key_fact_coverage = (
        sum(normalize(fact) in answer_text for fact in key_facts) / len(key_facts)
        if key_facts
        else None
    )
    document_pages = {
        (citation.filename, citation.page)
        for citation in result.citations
    }
    expected_pages = {
        (entry["document"], page)
        for entry in case["expected_document_pages"]
        for page in entry["pages"]
    }
    cited_web_sources = result.web_sources
    valid_web_citations = bool(cited_web_sources) and all(
        _source_domain_matches(source, case)
        for source in cited_web_sources
    )
    return {
        "answerable": not result.refusal,
        "refusal": result.refusal,
        "answer_source": result.answer_source,
        "key_fact_coverage": key_fact_coverage,
        "document_page_citation_valid": (
            bool(document_pages & expected_pages)
            if case["category"] == "documents"
            else not result.citations
        ),
        "web_citation_domain_valid": (
            valid_web_citations
            if case["category"] == "web"
            else not cited_web_sources
        ),
        "cited_document_pages": [
            {"document": filename, "page": page}
            for filename, page in sorted(document_pages)
        ],
        "web_sources": [
            {
                "source_id": source.source_id,
                "title": source.title,
                "url": source.url,
            }
            for source in cited_web_sources
        ],
        "expected_key_facts_covered": (
            key_fact_coverage == 1.0
            if key_fact_coverage is not None
            else None
        ),
    }


def run_live_evaluation(cases: list[dict], settings: Settings) -> dict:
    missing = []
    if not settings.web_search_enabled:
        missing.append("WEB_SEARCH_ENABLED=true")
    if not settings.gemini_api_key:
        missing.append("GEMINI_API_KEY")
    if not settings.tavily_api_key:
        missing.append("TAVILY_API_KEY")
    if missing:
        return {
            "status": "not_run",
            "reason": "Live agentic evaluation requires the configured providers.",
            "missing_configuration": missing,
            "mocked_tests_counted_as_live_metrics": False,
            "dataset_cases": len(cases),
        }

    generator = Generator(
        settings.gemini_api_key,
        settings.gemini_model,
        temperature=settings.llm_temperature,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.provider_max_retries,
        input_cost_per_million=settings.gemini_input_cost_per_million,
        output_cost_per_million=settings.gemini_output_cost_per_million,
    )
    fallback_generator = (
        GroqGenerator(
            settings.groq_api_key,
            settings.groq_model,
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        )
        if settings.groq_api_key
        else None
    )
    cases_results = []
    all_search_latencies = []
    all_post_latencies = []
    document_latencies = []
    web_latencies = []

    with tempfile.TemporaryDirectory(prefix="rag-agentic-evaluation-") as directory:
        data_dir = Path(directory)
        store = VectorStore(
            data_dir / "vectors",
            settings.embedding_model,
            embedding_provider="local",
            embedding_timeout=settings.embedding_timeout_seconds,
            max_retries=settings.provider_max_retries,
        )
        evaluation_settings = settings.model_copy(update={"data_dir": data_dir})
        telemetry = Observability(data_dir / "observability.sqlite3")
        web_search = TavilySearch(
            settings.tavily_api_key or "",
            max_results=settings.web_search_max_results,
            timeout_seconds=settings.web_search_timeout_seconds,
            max_retries=settings.web_search_max_retries,
        )
        service = RAGService(
            store,
            generator,
            evaluation_settings,
            telemetry,
            web_search=web_search,
            fallback_generator=fallback_generator,
        )
        owner_id = "agentic-evaluation"
        for filename in sorted({item["document"] for case in cases for item in case["expected_document_pages"]}):
            source_path = ROOT / "corpus" / filename
            service.upload_document(
                owner_id,
                filename,
                source_path.read_bytes(),
            )

        for index, case in enumerate(cases, start=1):
            trace, trace_token, root_span_token = telemetry.start_trace(
                f"agentic-eval-{index}",
                "EVAL",
                "/questions",
            )
            started = time.perf_counter()
            response = None
            error = None
            try:
                response = service.ask(case["question"], None, owner_id)
            except ServiceError as exc:
                error = {
                    "status_code": exc.status_code,
                    "category": "service_error",
                    "detail": exc.detail,
                }
            finally:
                elapsed_ms = (time.perf_counter() - started) * 1000
                telemetry.finish_trace(
                    trace,
                    200 if error is None else error["status_code"],
                    elapsed_ms,
                    trace_token,
                    root_span_token,
                )

            routing_span = next(
                (span for span in trace.spans if span["name"] == "agent_routing"),
                None,
            )
            route_attributes = routing_span["attributes"] if routing_span else {}
            route_decision_observed = route_attributes.get(
                "route_decision_observed",
                "tool_call_observed" in route_attributes,
            )
            actual_search = (
                bool(route_attributes.get("tool_call_observed"))
                if route_decision_observed
                else None
            )
            search_spans = [
                span for span in trace.spans if span["name"] == "web_search"
            ]
            post_spans = [
                span for span in trace.spans
                if span["name"] == "post_search_generation"
            ]
            search_latencies = [span["duration_ms"] for span in search_spans]
            post_latencies = [span["duration_ms"] for span in post_spans]
            all_search_latencies.extend(search_latencies)
            all_post_latencies.extend(post_latencies)
            if actual_search is True:
                web_latencies.append(elapsed_ms)
            elif actual_search is False:
                document_latencies.append(elapsed_ms)

            quality = _case_quality(case, response) if response is not None else None
            route_correct = (
                actual_search == case["expected_search"]
                if actual_search is not None
                else None
            )
            answerable_correct = (
                response is not None
                and (not response.refusal) == case["expected_answerable"]
            )
            correct_refusal = (
                case["category"] == "unsupported"
                and response is not None
                and response.refusal
                and response.answer_source == "none"
                and not response.citations
                and not response.web_sources
            )
            failures = []
            if route_correct is False:
                failures.append(
                    "Model tool-call decision disagreed with the expected routing label."
                )
            elif route_correct is None:
                failures.append("No routing decision was observed.")
            if not answerable_correct:
                failures.append(
                    "Final answerability/refusal disagreed with the expected label."
                )
            if response is not None and quality is not None:
                if not quality["document_page_citation_valid"]:
                    failures.append("No expected document page was cited correctly.")
                if not quality["web_citation_domain_valid"]:
                    failures.append("Cited web sources did not match accepted domains.")
            if error:
                failures.append("Service returned an error before a final answer.")
            cases_results.append({
                "id": case["id"],
                "category": case["category"],
                "expected_search": case["expected_search"],
                "route_decision_observed": route_decision_observed,
                "actual_search": actual_search,
                "web_search_performed": trace.web_search_performed,
                "routing_correct": route_correct,
                "expected_answerable": case["expected_answerable"],
                "answerable_correct": answerable_correct,
                "correct_final_refusal": correct_refusal,
                "end_to_end_latency_ms": round(elapsed_ms, 2),
                "web_search_latency_ms": [round(value, 2) for value in search_latencies],
                "post_search_generation_latency_ms": [
                    round(value, 2) for value in post_latencies
                ],
                "result_count": sum(
                    span["attributes"].get("result_count", 0)
                    for span in search_spans
                ),
                "web_search_attempts": [
                    {
                        "success": (
                            span["status"] == "ok"
                            and span["attributes"].get("success") is True
                        ),
                        "result_count": span["attributes"].get("result_count", 0),
                        "latency_ms": round(span["duration_ms"], 2),
                    }
                    for span in search_spans
                ],
                "answer": response.answer if response is not None else None,
                "quality": quality,
                "error": error,
                "failures": failures,
                "likely_cause": (
                    error["detail"]
                    if error
                    else "No web_search function call was observed from the model."
                    if case["expected_search"] and actual_search is False
                    else "The model called web_search despite sufficient labeled document evidence."
                    if not case["expected_search"] and actual_search is True
                    else None
                ),
                "retrieved_context": (
                    [
                        {
                            "filename": chunk.filename,
                            "page": chunk.page,
                            "score": chunk.score,
                        }
                        for chunk in response.retrieved_chunks
                    ]
                    if response is not None
                    else []
                ),
            })

    docs_cases = [item for item in cases_results if item["category"] == "documents"]
    web_cases = [item for item in cases_results if item["category"] == "web"]
    unsupported_cases = [item for item in cases_results if item["category"] == "unsupported"]
    return {
        "status": "completed",
        "run_date": date.today().isoformat(),
        "model": settings.gemini_model,
        "fallback_model": settings.groq_model if settings.groq_api_key else None,
        "web_search_provider": settings.web_search_provider,
        "dataset_cases": len(cases),
        "routing": _routing_metrics(cases_results, len(cases)),
        "outcomes": {
            "correct_document_only_responses": sum(
                item["routing_correct"] is True
                and item["answerable_correct"] is True
                and item["quality"] is not None
                and item["quality"]["expected_key_facts_covered"]
                and item["quality"]["document_page_citation_valid"]
                for item in docs_cases
            ),
            "correct_web_assisted_responses": sum(
                item["routing_correct"] is True
                and item["answerable_correct"] is True
                and item["quality"] is not None
                and item["quality"]["expected_key_facts_covered"]
                and item["quality"]["web_citation_domain_valid"]
                for item in web_cases
            ),
            "correct_final_refusals": sum(
                item["correct_final_refusal"] for item in unsupported_cases
            ),
            "unsupported_case_count": len(unsupported_cases),
            "answerable_key_fact_coverage": _mean([
                item["quality"]["key_fact_coverage"]
                for item in cases_results
                if item["quality"] is not None
                and item["quality"]["key_fact_coverage"] is not None
            ]),
        },
        "web_citation_domain_match": {
            "rate": (
                sum(
                    item["quality"]["web_citation_domain_valid"]
                    for item in web_cases
                    if item["quality"] is not None
                )
                / sum(item["quality"] is not None for item in web_cases)
                if any(item["quality"] is not None for item in web_cases)
                else None
            ),
            "observations": sum(
                item["quality"] is not None for item in web_cases
            ),
        },
        "latency_ms": {
            "web_search_tool": {
                "mean": _mean(all_search_latencies),
                "median": _median(all_search_latencies),
                "p95": _p95(all_search_latencies),
                "observations": len(all_search_latencies),
            },
            "post_search_generation": {
                "mean": _mean(all_post_latencies),
                "median": _median(all_post_latencies),
                "observations": len(all_post_latencies),
            },
            "end_to_end": {
                "document_only_mean": _mean(document_latencies),
                "web_assisted_mean": _mean(web_latencies),
                "observed_mean_difference": (
                    round(_mean(web_latencies) - _mean(document_latencies), 2)
                    if document_latencies and web_latencies
                    else None
                ),
                "difference_is_causal": False,
            },
        },
        "failure_cases": [
            item for item in cases_results if item["failures"]
        ],
        "cases": cases_results,
        "limitations": [
            "Routing metrics measure this live model run only and do not include mocked unit-test decisions.",
            "Key-fact phrase coverage is a lexical proxy, not a semantic correctness or faithfulness judgment.",
            "A web citation is accepted only when its returned URL matches a case-allowed domain.",
            "End-to-end latency differences are observational and do not prove a causal effect.",
            "P95 is omitted until at least 20 real web-search observations are available.",
        ],
    }


def render_agentic_section(results: dict) -> str:
    counts = {category: 0 for category in EXPECTED_COUNTS}
    for case in load_and_validate_cases():
        counts[case["category"]] += 1
    lines = [
        REPORT_MARKER,
        "",
        "This section reports the **12-case extension** in `eval/agentic_golden.json` "
        "separately from the original 25-question retrieval benchmark. Mocked unit "
        "tests exercise tool handling but are never counted as live routing metrics.",
        "",
        "### Dataset composition",
        "",
        "| Category | Cases | Expected web search |",
        "|---|---:|---|",
        f"| Documents contain evidence | {counts['documents']} | No |",
        f"| Web evidence required | {counts['web']} | Yes |",
        f"| Neither source is sufficient | {counts['unsupported']} | Yes, then refuse |",
        "",
        "### Live agentic run",
        "",
    ]
    if results["status"] == "not_run":
        lines.extend([
            "**Status: not run.** No live routing or latency metrics are claimed.",
            "",
            f"Reason: {results['reason']}",
            "",
            "Set `WEB_SEARCH_ENABLED=true`, `GEMINI_API_KEY`, and `TAVILY_API_KEY`; "
            "optionally set `GROQ_API_KEY` for quota fallback. Then run "
            "`.venv/bin/python eval/run_agentic_evaluation.py`. The structured "
            "not-run record is saved to `eval/results/agentic_latest.json`.",
        ])
    else:
        routing = results["routing"]
        outcomes = results["outcomes"]
        latency = results["latency_ms"]
        route_accuracy = (
            f"{routing['accuracy']:.3f}"
            if routing["accuracy"] is not None
            else "not available"
        )
        web_citation = results["web_citation_domain_match"]
        web_citation_rate = (
            f"{web_citation['rate']:.3f}"
            if web_citation["rate"] is not None
            else "not available"
        )
        lines.extend([
            f"Run date: {results['run_date']}; model: `{results['model']}`; "
            f"Groq fallback: "
            f"`{results.get('fallback_model') or 'not configured'}`; "
            f"search provider: `{results['web_search_provider']}`.",
            "",
            f"- **Routing accuracy:** {route_accuracy} "
            f"({routing['correct_searches'] + routing['correct_no_searches']} "
            f"correct out of {routing['observed_decisions']} observed decisions; "
            f"{routing['unobserved_decisions']} unobserved).",
            f"- **Correct search decisions / no-search decisions:** "
            f"{routing['correct_searches']} / {routing['correct_no_searches']}.",
            f"- **False searches / missed searches:** "
            f"{routing['false_web_searches']} / {routing['missed_web_searches']}.",
            f"- **Correct document-only / web-assisted responses:** "
            f"{outcomes['correct_document_only_responses']} / "
            f"{outcomes['correct_web_assisted_responses']}.",
            f"- **Mean answerable key-fact phrase coverage:** "
            f"{outcomes['answerable_key_fact_coverage']}.",
            f"- **Correct refusals for unsupported cases:** "
            f"{outcomes['correct_final_refusals']}/{outcomes['unsupported_case_count']}.",
            f"- **Web citation domain match:** {web_citation_rate} "
            f"({web_citation['observations']} evaluated web responses).",
            "",
            "| Routing confusion | Count |",
            "|---|---:|",
            f"| Expected search; model searched | {routing['confusion_matrix']['true_positive_search']} |",
            f"| Expected no search; model did not search | {routing['confusion_matrix']['true_negative_no_search']} |",
            f"| False web search | {routing['confusion_matrix']['false_positive_search']} |",
            f"| Missed web search | {routing['confusion_matrix']['false_negative_missed_search']} |",
            "",
            "Routing accuracy excludes cases where no model routing decision was "
            "observed (for example, provider errors before the decision). Those "
            "cases remain listed in the failure table.",
            "",
            f"- **Measured Tavily request latency:** mean "
            f"{latency['web_search_tool']['mean']} ms, median "
            f"{latency['web_search_tool']['median']} ms, p95 "
            f"{latency['web_search_tool']['p95']} ms "
            f"({latency['web_search_tool']['observations']} observations; p95 is "
            "only reported with at least 20 observations).",
            f"- **Measured post-search model continuation:** mean "
            f"{latency['post_search_generation']['mean']} ms across "
            f"{latency['post_search_generation']['observations']} spans.",
            f"- **Observed end-to-end mean:** documents "
            f"{latency['end_to_end']['document_only_mean']} ms; web-assisted "
            f"{latency['end_to_end']['web_assisted_mean']} ms; observed difference "
            f"{latency['end_to_end']['observed_mean_difference']} ms. This comparison "
            "is observational and is not evidence of a causal latency effect.",
            "",
            "### Failure cases",
            "",
        ])
        failures = results["failure_cases"]
        if failures:
            lines.extend([
                "| Case | Failure | Evidence-based routing note |",
                "|---|---|---|",
            ])
            for case in failures:
                reason = "; ".join(case["failures"])
                cause = case["likely_cause"] or "Inspect recorded stage outcomes for this case."
                lines.append(f"| `{case['id']}` | {reason} | {cause} |")
        else:
            lines.append("No acceptance failures were observed in this run.")
    lines.extend([
        "",
        "### Reproduction and limitations",
        "",
        "Validate the case schema without making provider calls with "
        "`.venv/bin/python eval/run_agentic_evaluation.py --validate-only`. "
        "Run the existing local retrieval benchmark with "
        "`.venv/bin/python eval/run_evaluation.py`. Run the live agentic suite with "
        "`.venv/bin/python eval/run_agentic_evaluation.py` after configuring the "
        "environment variables above. Search queries are sent to Tavily; returned "
        "search snippets and the NIST corpus context are sent to Gemini; if Gemini "
        "is rate-limited and `GROQ_API_KEY` is configured, the same request is sent "
        "to Groq for synthesis. "
        "This 12-case set is small, and phrase-coverage/citation checks do not prove "
        "semantic correctness or faithfulness.",
        "",
        "The evaluation artifacts are generated from live case responses and traces; "
        "mocked test decisions are excluded from the reported metrics.",
    ])
    return "\n".join(lines)


def write_results(results: dict) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    existing = REPORT_PATH.read_text(encoding="utf-8")
    base = existing.split(REPORT_MARKER, 1)[0].rstrip()
    REPORT_PATH.write_text(
        base + "\n\n" + render_agentic_section(results) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the live agentic web-search evaluation.")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the 12-case dataset without calling external providers.",
    )
    args = parser.parse_args()
    cases = load_and_validate_cases()
    if args.validate_only:
        print(f"Validated {len(cases)} agentic evaluation cases.")
        return

    try:
        settings = Settings()
    except ValidationError:
        result = {
            "status": "not_run",
            "reason": "Application settings are invalid for live agentic evaluation.",
            "missing_configuration": [
                name for name in (
                    "WEB_SEARCH_ENABLED=true",
                    "GEMINI_API_KEY",
                    "TAVILY_API_KEY",
                )
                if not os.getenv(name.split("=")[0])
            ],
            "dataset_cases": len(cases),
            "mocked_tests_counted_as_live_metrics": False,
        }
    else:
        result = run_live_evaluation(cases, settings)
    write_results(result)
    print(json.dumps({
        "status": result["status"],
        "dataset_cases": result["dataset_cases"],
        "output": str(OUTPUT_PATH.relative_to(ROOT)),
        "missing_configuration": result.get("missing_configuration", []),
    }, indent=2))


if __name__ == "__main__":
    main()
