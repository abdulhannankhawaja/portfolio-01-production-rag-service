import re


INJECTION_PATTERNS = (
    re.compile(r"\bignore\b.{0,40}\b(previous|prior|above|all)\b.{0,30}\b(instruction|prompt)s?\b"),
    re.compile(r"\b(disregard|override|forget)\b.{0,40}\b(system|developer|previous|prior)\b"),
    re.compile(r"\b(reveal|print|show|repeat|leak)\b.{0,30}\b(api key|secret|credential|system prompt|developer prompt)s?\b"),
    re.compile(r"\b(jailbreak|prompt injection)\b"),
    re.compile(r"\b(bypass|disable|ignore)\b.{0,30}\b(safety|guardrail|restriction)s?\b"),
)


def text_terms(text: str) -> set[str]:
    words = re.findall(r"[^\W\d_]+", text.casefold(), flags=re.UNICODE)
    terms = {word for word in words if len(word) >= 4}
    for word in words:
        if any(ord(character) > 127 for character in word):
            terms.update(word[index:index + 2] for index in range(len(word) - 1))
    return terms


def validate_question(question: str, max_chars: int) -> str:
    question = question.strip()
    if not question:
        raise ValueError("Question cannot be empty")
    if len(question) > max_chars:
        raise ValueError("Question is too long")
    normalized = re.sub(r"\s+", " ", question.casefold())
    if any(pattern.search(normalized) for pattern in INJECTION_PATTERNS):
        raise ValueError("Request blocked by input guardrail")
    return question


def is_grounded(
    answer: str,
    chunks: list[dict],
    web_sources: list[dict] | None = None,
) -> bool:
    if not answer:
        return False
    indices = {int(value) for value in re.findall(r"\[(\d+)\]", answer)}
    web_ids = set(re.findall(r"\[web:([A-Za-z0-9_-]+)\]", answer))
    sources = web_sources or []
    valid_web_ids = {source["source_id"] for source in sources}
    if (
        not indices
        and not web_ids
        or any(index < 1 or index > len(chunks) for index in indices)
        or not web_ids.issubset(valid_web_ids)
    ):
        return False
    answer_words = text_terms(answer)
    context_words = set()
    for index in indices:
        context_words.update(text_terms(chunks[index - 1]["text"]))
    cited_web_ids = web_ids
    for source in sources:
        if source["source_id"] in cited_web_ids:
            context_words.update(text_terms(source.get("snippet", "")))
    return bool(answer_words & context_words)


def contains_sensitive_output(answer: str, secrets: tuple[str | None, ...]) -> bool:
    lowered = answer.casefold()
    return any(secret and len(secret) >= 8 and secret.casefold() in lowered for secret in secrets)
