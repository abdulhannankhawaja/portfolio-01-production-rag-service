import httpx
import pytest

from app.web_search import (
    TavilySearch,
    WebSearchAuthenticationError,
    WebSearchRateLimitError,
    WebSearchRequestError,
    WebSearchResponseError,
    WebSearchUnavailableError,
)


def provider_response(results, status_code=200):
    return httpx.Response(status_code, json={"results": results})


def result(url="https://example.com/article", **overrides):
    return {
        "title": "Example article",
        "url": url,
        "content": "Relevant evidence from the source.",
        "published_date": "2026-01-01",
        "score": 0.8,
        **overrides,
    }


def test_tavily_results_are_normalized_deduplicated_and_bounded(monkeypatch):
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return provider_response([
            result(),
            result("https://EXAMPLE.com/article#section"),
            result("https://example.org/second"),
        ])

    monkeypatch.setattr("app.web_search.httpx.post", post)
    search = TavilySearch("test-key", max_results=2, max_retries=0)

    sources = search.search("  public facts  ", "case-2")

    assert len(sources) == 2
    assert sources[0].source_id == "case-2-1"
    assert sources[0].url == "https://example.com/article"
    assert sources[0].snippet == "Relevant evidence from the source."
    assert sources[1].source_id == "case-2-2"
    assert calls[0][0] == "https://api.tavily.com/search"
    assert calls[0][1]["json"]["query"] == "public facts"
    assert calls[0][1]["json"]["include_answer"] is False
    assert calls[0][1]["json"]["include_raw_content"] is False
    assert calls[0][1]["json"]["max_results"] == 2


def test_tavily_receives_validated_domain_filters(monkeypatch):
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs["json"])
        return provider_response([])

    monkeypatch.setattr("app.web_search.httpx.post", post)

    TavilySearch("test-key").search(
        "NIST speed of light",
        include_domains=["physics.nist.gov"],
    )

    assert calls[0]["include_domains"] == ["physics.nist.gov"]


def test_tavily_discards_results_outside_requested_domains(monkeypatch):
    monkeypatch.setattr(
        "app.web_search.httpx.post",
        lambda *args, **kwargs: provider_response([
            result("https://physics.nist.gov/constants"),
            result("https://nist.gov/constants"),
            result("https://notnist.gov/constants"),
            result("https://wikipedia.org/wiki/Speed_of_light"),
        ]),
    )

    sources = TavilySearch("test-key").search(
        "NIST speed of light",
        include_domains=["nist.gov"],
    )

    assert [source.url for source in sources] == [
        "https://physics.nist.gov/constants",
        "https://nist.gov/constants",
    ]


def test_empty_results_are_a_valid_provider_response(monkeypatch):
    monkeypatch.setattr(
        "app.web_search.httpx.post",
        lambda *args, **kwargs: provider_response([]),
    )
    assert TavilySearch("test-key").search("unknown fact") == []


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "file:///etc/passwd",
        "https://user:password@example.com/",
        "not a URL",
    ],
)
def test_rejects_malformed_or_unsafe_source_urls(monkeypatch, url):
    monkeypatch.setattr(
        "app.web_search.httpx.post",
        lambda *args, **kwargs: provider_response([result(url)]),
    )
    with pytest.raises(WebSearchResponseError, match="source URL"):
        TavilySearch("test-key").search("query")


def test_invalid_provider_payload_is_not_silently_accepted(monkeypatch):
    monkeypatch.setattr(
        "app.web_search.httpx.post",
        lambda *args, **kwargs: provider_response({"unexpected": "shape"}),
    )
    with pytest.raises(WebSearchResponseError, match="result list"):
        TavilySearch("test-key").search("query")


def test_provider_retries_timeouts_only_up_to_the_configured_limit(monkeypatch):
    attempts = []

    def post(*args, **kwargs):
        attempts.append(1)
        raise httpx.TimeoutException("timeout")

    monkeypatch.setattr("app.web_search.httpx.post", post)
    monkeypatch.setattr("app.web_search.time.sleep", lambda _: None)
    with pytest.raises(WebSearchUnavailableError, match="timed out"):
        TavilySearch("test-key", max_retries=2).search("query")
    assert len(attempts) == 3


@pytest.mark.parametrize("status_code", [429, 500, 503])
def test_provider_retries_transient_http_errors(monkeypatch, status_code):
    attempts = []

    def post(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            return provider_response([], status_code)
        return provider_response([result()])

    monkeypatch.setattr("app.web_search.httpx.post", post)
    monkeypatch.setattr("app.web_search.time.sleep", lambda _: None)
    sources = TavilySearch("test-key", max_retries=1).search("query")
    assert len(attempts) == 2
    assert len(sources) == 1


def test_tavily_rate_limit_retry_honors_retry_after(monkeypatch):
    attempts = []
    delays = []

    def post(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(
                429,
                json={},
                headers={"Retry-After": "4"},
            )
        return provider_response([result()])

    monkeypatch.setattr("app.web_search.httpx.post", post)
    monkeypatch.setattr("app.web_search.time.sleep", delays.append)

    sources = TavilySearch("test-key", max_retries=1).search("query")

    assert len(sources) == 1
    assert len(attempts) == 2
    assert delays == [4.0]


@pytest.mark.parametrize(
    ("status_code", "error"),
    [
        (401, WebSearchAuthenticationError),
        (403, WebSearchAuthenticationError),
        (429, WebSearchRateLimitError),
        (503, WebSearchUnavailableError),
    ],
)
def test_provider_errors_are_distinguished(monkeypatch, status_code, error):
    monkeypatch.setattr(
        "app.web_search.httpx.post",
        lambda *args, **kwargs: provider_response([], status_code),
    )
    with pytest.raises(error):
        TavilySearch("test-key", max_retries=0).search("query")


def test_invalid_queries_are_rejected_before_provider_request(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "app.web_search.httpx.post",
        lambda *args, **kwargs: calls.append(1),
    )
    search = TavilySearch("test-key")
    for query in ("", " "):
        with pytest.raises(WebSearchRequestError):
            search.search(query)
    with pytest.raises(WebSearchRequestError, match="too long"):
        search.search("x" * 513)
    assert calls == []


def test_provider_rejects_malformed_individual_results(monkeypatch):
    monkeypatch.setattr(
        "app.web_search.httpx.post",
        lambda *args, **kwargs: provider_response([{"url": "https://example.com"}]),
    )
    with pytest.raises(WebSearchResponseError, match="invalid result"):
        TavilySearch("test-key").search("query")


def test_enabled_web_search_requires_gemini_and_tavily_keys():
    from pydantic import ValidationError

    from app.config import Settings

    disabled = Settings(
        _env_file=None,
        web_search_enabled=False,
        web_search_provider="unsupported",
    )
    assert disabled.web_search_enabled is False
    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        Settings(_env_file=None, web_search_enabled=True)
    with pytest.raises(ValidationError, match="WEB_SEARCH_PROVIDER"):
        Settings(
            _env_file=None,
            web_search_enabled=True,
            web_search_provider="unsupported",
            gemini_api_key="gemini-test",
            tavily_api_key="tavily-test",
        )
    configured = Settings(
        _env_file=None,
        web_search_enabled=True,
        gemini_api_key="gemini-test",
        tavily_api_key="tavily-test",
    )
    assert configured.web_search_enabled is True


def test_groq_fallback_settings_are_optional_and_model_is_configurable():
    from app.config import Settings

    without_groq = Settings(_env_file=None)
    with_groq = Settings(
        _env_file=None,
        groq_api_key="groq-test",
        groq_model="openai/gpt-oss-120b",
    )

    assert without_groq.groq_api_key is None
    assert without_groq.groq_model == "openai/gpt-oss-20b"
    assert with_groq.groq_api_key == "groq-test"
    assert with_groq.groq_model == "openai/gpt-oss-120b"
