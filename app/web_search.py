from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import re
import time
from urllib.parse import urlsplit, urlunsplit

import httpx


TAVILY_SEARCH_URL = "https://api.tavily.com/search"
MAX_QUERY_CHARS = 512
MAX_SNIPPET_CHARS = 1200


class WebSearchError(RuntimeError):
    pass


class WebSearchAuthenticationError(WebSearchError):
    pass


class WebSearchRateLimitError(WebSearchError):
    pass


class WebSearchUnavailableError(WebSearchError):
    pass


class WebSearchResponseError(WebSearchError):
    pass


class WebSearchRequestError(WebSearchError):
    pass


@dataclass(frozen=True)
class WebSearchResult:
    source_id: str
    title: str
    url: str
    snippet: str
    published_date: str | None = None
    score: float | None = None


def _validated_url(value: object) -> tuple[str, str]:
    if not isinstance(value, str):
        raise WebSearchResponseError("Search provider returned a malformed source URL")
    try:
        parts = urlsplit(value.strip())
        hostname = parts.hostname
        if (
            parts.scheme.lower() not in {"http", "https"}
            or not hostname
            or parts.username is not None
            or parts.password is not None
        ):
            raise ValueError
        port = parts.port
    except ValueError as exc:
        raise WebSearchResponseError("Search provider returned a malformed source URL") from exc

    host = hostname.casefold()
    if port and not ((parts.scheme.lower() == "http" and port == 80) or (
        parts.scheme.lower() == "https" and port == 443
    )):
        host = f"{host}:{port}"
    normalized = urlunsplit((
        parts.scheme.lower(),
        host,
        parts.path or "/",
        parts.query,
        "",
    ))
    return value.strip(), normalized


class TavilySearch:
    def __init__(
        self,
        api_key: str,
        max_results: int = 5,
        timeout_seconds: float = 10.0,
        max_retries: int = 1,
    ):
        if not api_key or not api_key.strip():
            raise ValueError("TAVILY_API_KEY is required to use web search")
        if not 1 <= max_results <= 10:
            raise ValueError("Web search result count must be between 1 and 10")
        if timeout_seconds <= 0:
            raise ValueError("Web search timeout must be positive")
        if not 0 <= max_retries <= 3:
            raise ValueError("Web search retries must be between 0 and 3")
        self.api_key = api_key
        self.max_results = max_results
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def search(
        self,
        query: str,
        source_prefix: str = "search-1",
        include_domains: list[str] | None = None,
    ) -> list[WebSearchResult]:
        if not isinstance(query, str) or not query.strip():
            raise WebSearchRequestError("Web search query must not be empty")
        query = query.strip()
        if len(query) > MAX_QUERY_CHARS:
            raise WebSearchRequestError("Web search query is too long")
        if include_domains is None:
            include_domains = []
        if (
            not isinstance(include_domains, list)
            or len(include_domains) > 3
            or any(
                not isinstance(domain, str)
                or not re.fullmatch(
                    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}",
                    domain,
                )
                for domain in include_domains
            )
        ):
            raise WebSearchRequestError("Web search domains are invalid")

        payload = {
            "query": query,
            "search_depth": "basic",
            "max_results": self.max_results,
            "include_answer": False,
            "include_raw_content": False,
            "include_published_date": True,
        }
        if include_domains:
            payload["include_domains"] = include_domains
        response = self._request(payload)
        try:
            body = response.json()
        except ValueError as exc:
            raise WebSearchResponseError("Search provider returned invalid JSON") from exc
        raw_results = body.get("results") if isinstance(body, dict) else None
        if not isinstance(raw_results, list):
            raise WebSearchResponseError("Search provider returned an invalid result list")

        results: list[WebSearchResult] = []
        seen_urls: set[str] = set()
        for item in raw_results:
            if not isinstance(item, dict):
                raise WebSearchResponseError("Search provider returned an invalid result")
            title = item.get("title")
            content = item.get("content")
            published_date = item.get("published_date")
            score = item.get("score")
            if (
                not isinstance(title, str)
                or not title.strip()
                or not isinstance(content, str)
                or not content.strip()
                or (published_date is not None and not isinstance(published_date, str))
                or (
                    score is not None
                    and (
                        isinstance(score, bool)
                        or not isinstance(score, (int, float))
                        or not math.isfinite(score)
                        or not 0 <= score <= 1
                    )
                )
            ):
                raise WebSearchResponseError("Search provider returned an invalid result")
            url, normalized_url = _validated_url(item.get("url"))
            if include_domains:
                hostname = urlsplit(normalized_url).hostname
                if hostname is None or not any(
                    hostname == domain or hostname.endswith("." + domain)
                    for domain in include_domains
                ):
                    continue
            if normalized_url in seen_urls:
                continue
            seen_urls.add(normalized_url)
            results.append(WebSearchResult(
                source_id=f"{source_prefix}-{len(results) + 1}",
                title=title.strip()[:300],
                url=url,
                snippet=content.strip()[:MAX_SNIPPET_CHARS],
                published_date=published_date,
                score=float(score) if score is not None else None,
            ))
            if len(results) >= self.max_results:
                break
        return results

    def _request(self, payload: dict) -> httpx.Response:
        for attempt in range(self.max_retries + 1):
            try:
                response = httpx.post(
                    TAVILY_SEARCH_URL,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout_seconds,
                )
            except httpx.TimeoutException as exc:
                if attempt < self.max_retries:
                    time.sleep(1.0 * (2**attempt))
                    continue
                raise WebSearchUnavailableError("Web search provider timed out") from exc
            except httpx.HTTPError as exc:
                if attempt < self.max_retries:
                    time.sleep(1.0 * (2**attempt))
                    continue
                raise WebSearchUnavailableError("Web search provider is unavailable") from exc

            if response.status_code in {401, 403}:
                raise WebSearchAuthenticationError(
                    "Web search provider rejected its configured API key"
                )
            if response.status_code == 429:
                if attempt < self.max_retries:
                    delay = max(
                        1.0 * (2**attempt),
                        self._retry_after_seconds(response) or 0.0,
                    )
                    if delay <= 30:
                        time.sleep(delay)
                        continue
                raise WebSearchRateLimitError("Web search provider rate limit exceeded")
            if response.status_code >= 500:
                if attempt < self.max_retries:
                    time.sleep(1.0 * (2**attempt))
                    continue
                raise WebSearchUnavailableError("Web search provider is unavailable")
            if response.status_code >= 400:
                raise WebSearchRequestError(
                    f"Web search provider rejected the request (HTTP {response.status_code})"
                )
            return response
        raise WebSearchUnavailableError("Web search provider is unavailable")

    @staticmethod
    def _retry_after_seconds(response: httpx.Response) -> float | None:
        retry_after = response.headers.get("Retry-After")
        if retry_after is None:
            return None
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(retry_after)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                return max(
                    0.0,
                    (retry_at - datetime.now(timezone.utc)).total_seconds(),
                )
            except (TypeError, ValueError, OverflowError):
                return None
