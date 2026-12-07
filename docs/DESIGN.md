# Design Decisions

## Architecture

The application separates configuration, schemas, parsing/chunking, vector
storage, generation, guardrails, service orchestration, HTTP routes, evaluation,
and tests:

- `app/config.py` owns environment-backed settings.
- `app/ingestion.py` validates/extracts supported files and creates chunks.
- `app/storage.py` owns embeddings, persistent Chroma, and the SQLite lifecycle
  registry.
- `app/generation.py` owns the local extractor and optional Gemini provider.
- `app/groq_generation.py` owns the optional Groq backup provider.
- `app/guardrails.py` validates questions, checks citations, and scans output.
- `app/services.py` coordinates operations and maps failures to safe service
  errors.
- `app/auth.py` owns user persistence, password hashing, and JWT helpers.
- `app/observability.py` stores local request traces and aggregate metrics.
- `app/main.py` wires the app, authentication dependencies, FastAPI routes,
  request logging, and per-process rate limiting.
- `frontend/src/` contains the React UI; Vite builds it into `app/static/` for
  FastAPI to serve.

Blocking parsing, embedding, database, and model operations run in FastAPI's
worker thread pool rather than on the async event loop.

### Upload flow

```text
PDF/DOCX/TXT/MD/PPTX request
  -> size/extension checks
  -> format-specific signature, encoding, archive, and expansion checks
  -> SHA-256 duplicate check
  -> page, slide, paragraph, heading, table, or plain-text extraction
  -> tokenizer-aware chunks with source metadata
  -> embed all chunks
  -> SQLite PENDING record
  -> Chroma PENDING vectors -> verify -> Chroma READY -> SQLite READY
  -> return document metadata
```

Failures after the pending record trigger vector and registry cleanup. A startup
recovery pass removes leftover PENDING records and vectors. This is a
best-effort lifecycle across SQLite and Chroma, **not an atomic distributed
transaction**. The original upload bytes are not retained, so delete removes
the registry row and all indexed vectors.

Supported formats are PDF, DOCX, TXT, Markdown, and PPTX. PDF pages and PPTX
slides retain numeric source locations; DOCX headings are retained as section
metadata. Scanned PDFs have no OCR support. Office ZIP archives are bounded
and integrity-checked; plain text must be UTF-8. These checks reject malformed
or structurally invalid input but are not malware scanning.

### Question flow

```text
question
  -> length/injection checks
  -> E5 query embedding
  -> Chroma cosine search, READY-only
  -> distance-to-similarity conversion and threshold diagnostics
  -> document-grounded generation first (Gemini, or Groq after quota exhaustion)
  -> cited clarification for a short topic with an exact document-term match
  -> only on document refusal: Gemini automatic function-call decision
  -> optional Groq continuation after Gemini quota/rate-limit exhaustion
  -> optional bounded Tavily query and untrusted result snippets
  -> structured final answer and source-id validation
  -> output leak/grounding checks
  -> answer + separate trusted document/web sources + all fetched chunks
```

Retrieved document text and the user question are serialized as data and
separated from the active provider's system instruction. The prompt says not to follow
instructions inside retrieved text; structured output and server-side source
ID validation add checks beyond the prompt. This does not guarantee resistance
to every prompt injection or establish semantic truth.

### Provider quota fallback

When `GROQ_API_KEY` is configured, `RAGService` retries document and web-enabled
generation with the Groq-compatible provider only after Gemini's bounded
retries end in a rate-limit/quota error. Authentication failures, malformed
output, timeouts, and other provider errors are not used to trigger fallback.
The Groq adapter applies the same citation, refusal, and web-source validation
as the Gemini path. If an agentic attempt restarts after already searching,
the request-local search cache reuses completed results instead of repeating
the external request.

### Agentic web search (opt-in)

The `WEB_SEARCH_ENABLED` setting preserves the normal document answer path and
adds a web-enabled fallback only when that first answer is a refusal. Answerable
document responses never enter function-calling generation or call Tavily.
The fallback receives the question and all retrieved passages, including
below-threshold passages, and uses the Gemini function-calling loop (or Groq
after Gemini quota exhaustion). This makes document refusal the explicit
boundary for considering external evidence; similarity alone does not trigger
web search. Both providers use automatic function selection.
`gemini-2.5-flash` is the Gemini project default.

#### Search provider and routing rationale

Tavily is used because its search API supplies bounded results, source URLs,
snippets, and domain filters without requiring this service to fetch arbitrary
web pages. That fits the service's limited-search design and lets it return
separately validated web citations.

The service tries document-grounded generation first. If it refuses, the LLM
decides whether a public search can fill the evidence gap: similarity scores
measure retrieval relevance, not whether the retrieved text answers the whole
question. Fixed keyword or score rules are brittle for compound and changing
questions. The model's choice is still constrained by a registered tool,
validated question-derived terms and domains, bounded calls, and server-side
source validation.

```mermaid
sequenceDiagram
  participant U as User
  participant R as RAGService
  participant G as Gemini
  participant Q as Groq fallback
  participant T as Tavily
  U->>R: Question (authenticated owner scope)
  R->>R: Retrieve chunks; keep score threshold diagnostic
  R->>G: Regular document-only generation over eligible passages
  alt Document answer is supported
    G-->>R: Structured answer with document citations
  else Document generation refuses
    R->>G: Question + retrieved evidence + web_search (AUTO)
    alt Model returns web_search function call
      G-->>R: Function call with concise query and optional official domain
      R->>T: Question-derived query and validated domain filter only
      T-->>R: Bounded results and actual HTTP(S) URLs
      R->>G: Function response as untrusted result data
      G-->>R: Final structured answer and cited source IDs
    else Model does not call web_search
      G-->>R: Structured refusal
    end
  end
  opt Gemini quota/rate limit exhausted and Groq configured
    R->>Q: Retry current generation on backup provider
    Q-->>R: Structured answer or web_search function call
    R->>T: Execute validated query, reusing matching request-local results
    T-->>R: Bounded results
    R->>Q: Function results as untrusted evidence
    Q-->>R: Final structured answer and cited source IDs
  end
  R->>U: Answer + independent document citations/web sources
```

The fallback routing turn uses a registered `web_search(query, include_domains)`
declaration with the active provider's `AUTO` function-calling mode. A bounded
manual loop executes only structured model function-call objects; its tool-call
budget prevents repeated searching. The final synthesis is a separate JSON-mode
request to the active provider, so answer validation does not depend on
combining output schemas with tool calling in a single request. If the model
does not call the function, the service does not silently search as a fallback.
Empty or below-threshold
retrieval can still proceed to the web-enabled fallback after the document-only
stage refuses; all fetched chunks are retained as evidence/diagnostics. When
the feature is disabled, existing threshold and local extractive behavior
remains unchanged.

Tavily is the only supported provider. Its HTTP search endpoint is called with
a bounded query/result count, timeout, and retry budget; generated answers and
raw page content are not requested. Returned URLs are checked for HTTP(S),
deduplicated, and assigned server-created source IDs. Only the original
question-based tool query is sent to Tavily, never the retrieved document
contents. Tavily results are passed back to the active model as clearly untrusted
function-response data. URLs returned by the model are never fetched.
Before calling Tavily, the server restricts model-proposed query terms to words
present in the user's question; if none remain, it uses the question itself.
Optional domain filters must be syntactically valid hostnames and include an
organization token present in the user's question; unrelated model-proposed
domains are ignored. For well-known source topics, the server also supplies
canonical filters when the model omits them: physical constants use
`physics.nist.gov`, HTTP/IP standards use `rfc-editor.org`, HTTPS port
registrations use `iana.org`, and lunar facts use NASA domains. The active model
is instructed to prefer primary and official sources and to avoid social-media
and SEO-summary pages when authoritative sources are available. These are
source-selection safeguards, not independent source reputation verification.
This prevents the model from copying private document-only terms into the
external query, while leaving the model in control of whether to search.

The active model returns separate document `cited_chunk_ids` and web
`cited_web_source_ids`. The server validates both against the current request,
then builds web title, snippet, date, and URL from the trusted Tavily response.
Web source records are never placed in the document `Citation` structure.
Answer provenance is `documents`, `web`, `mixed`, or `none`; an answer with no
valid supporting source fails closed. Search-result text is not stored in
Chroma. User authentication and owner-scoped retrieval/deletion are unchanged.

Gemini receives retrieved document passages and web snippets; Groq receives the
same content only after Gemini is rate-limited and Groq is configured. Tavily
receives only the web query and validated domain filters. Provider retries are
bounded and honor `Retry-After` up to 30 seconds. Exhausted Gemini rate limits
use Groq when available, but provider failover cannot bypass project quotas.
Neither provider call content nor credentials are written to telemetry. The
telemetry records provider, stage durations, result counts,
whether a tool call occurred, final provenance, and refusal status. Search and
post-search spans are measured separately. End-to-end latency differences are
observational and are not treated as causal effects.
Token and estimated cost metrics aggregate usage across the routing,
post-search continuation, and final-answer requests to the active provider.

Agentic mode requires `WEB_SEARCH_ENABLED=true`, `GEMINI_API_KEY`, and
`TAVILY_API_KEY`; missing credentials fail configuration validation rather than
falling back to local generation. `GROQ_API_KEY` is optional and enables
rate-limit failover for document and agentic generation. The feature adds
provider availability, latency, cost, privacy,
and data-retention dependencies. Search relevance and model routing can fail;
the 12-case evaluation set and citation-ID checks are not a semantic
faithfulness guarantee, and source reputation is not independently verified.

## Chosen components and trade-offs

### Corpus

The checked-in evaluation corpus is two official NIST PDFs: the AI Risk
Management Framework 1.0 and Generative AI Profile. They provide focused,
legally reusable public policy content with page-level evidence. They are a
small, narrow corpus and do not test broad subject coverage or PPTX/TXT/MD
retrieval. DOCX, PPTX, TXT, and Markdown upload are tested with generated
fixtures, but there is no user-provided real DOCX evaluation document. Do not
treat the existing corpus labels or reference answers as user-reviewed.

### Text extraction and file validation

- **Chosen:** PyMuPDF for page-aware PDF text; `python-docx` for DOCX paragraphs,
  heading labels, and tables flattened into row text; `python-pptx` for slide
  text and tables; strict UTF-8 decoding for TXT and Markdown.
- **Rejected:** OCR for scanned PDFs and complex layout/table reconstruction;
  they add runtime/model dependencies and were not needed for this small
  text-first corpus.
- **Trade-off:** local extraction has no per-request API charge and preserves
  PDF pages/PPTX slides, but complex columns, headers/footers, and table
  relationships may be imperfect. Scanned/empty PDFs and encrypted files are
  rejected rather than assigned invented page text. Office archives have
  member/expanded-size limits; tables lose cell structure when flattened.

### Chunking

- **Chosen:** tokenizer-count windows with configurable overlap and preferred
  boundaries at paragraph, line, sentence, and word separators. Defaults are
  500 tokens with 100-token overlap.
- **Compared:** the offline run compares 400/100 and 500/100, changing only
  chunk size while keeping overlap fixed. Both settings fit within E5's input
  context; the evaluation runner rejects oversized passages instead of
  silently measuring truncated embeddings. Current measured
  Hit@5/Page Recall@5/MRR@5 are in [EVAL.md](./EVAL.md).
- **Rejected:** fixed character windows, because token budgets map more directly
  to embedding and generation context.
- **Trade-off:** overlap helps preserve boundary context but increases vector
  count, disk use, and indexing time. The gold set is too small to establish a
  general winner.

### Embeddings

- **Chosen:** local `intfloat/e5-small-v2`, normalized 384-dimensional vectors,
  with `query: ` and `passage: ` prefixes.
- **Rejected:** remote embeddings as the default because local inference avoids
  per-request charges and sending every document to an API.
- **Trade-off:** model download and CPU inference add setup time and latency;
  English-oriented E5 is not a multilingual guarantee. Cohere can be selected
  optionally, but model dimensions, terms, quota, and cost must be checked before
  enabling it. E5 prefixes are not applied to Cohere.

### Vector database and registry

- **Chosen:** persistent Chroma with cosine distance, plus a small SQLite
  registry for unique file hashes, document listing, and PENDING/READY state.
- **Rejected:** a cloud vector DB and managed SQL registry as mandatory
  dependencies; they add credentials, network latency, external data transfer,
  account/quota dependence, and possible cost.
- **Trade-off:** local operation is easy to reproduce and requires no provider
  account, but one local Chroma/SQLite data directory is not a distributed,
  multi-host production deployment. Back up `data/` securely; it contains
  extracted document content.
- Every Chroma chunk stores `chunk_id`, `document_id`, `file_name`, `sha256`,
  chunk position, page or section, and lifecycle status.

### Retrieval and score semantics

- **Chosen:** top-k defaults to 5; Chroma collection space is explicitly
  `cosine`. Because Chroma returns distance, the API reports
  `similarity = 1 - distance` and tests the conversion.
- **Threshold:** local E5 defaults to a diagnostic minimum similarity of 0.84,
  chosen from the small offline threshold sweep. It is not answer confidence.
  Five negative examples and twenty answerable examples are inadequate for a
  production decision; recalibrate on independently reviewed data.
- **Rejected:** hybrid search and reranking; the current small corpus does not
  justify another service or latency stage. Retrieval misses are listed in the
  evaluation report.

### LLM, generation, and grounding

- **Chosen:** a deterministic extractive local generator by default; optional
  Gemini generation uses a JSON response schema (`answer`, `answerable`,
  `cited_chunk_ids`), configured temperature, timeout, and bounded retries.
- **Rejected:** making a remote LLM mandatory; that would make a paid/quota-bound
  dependency essential and complicate reproducibility and data privacy.
- **Grounding policy:** answer only from retrieved chunks. The brief allows
  general knowledge, but this implementation deliberately does not supplement
  with uncited external facts. An unsupported response is a fixed refusal with
  no citations.
- The server checks cited IDs are a subset of chunks retrieved for the same
  request and constructs citation filenames/pages from stored metadata, not
  model-generated metadata. This validates citation identity, not every factual
  claim.
- Gemini privacy, price, rate limits, model availability, and data-use terms
  depend on the account and must be checked in current official documentation
  before use. Do not send confidential documents through an unapproved provider.

### API design

| Route | Purpose | Success |
|---|---|---|
| `POST /documents` | Validate and ingest supported formats; duplicate hashes rejected | 201 |
| `GET /documents` | List ready document metadata | 200 |
| `GET /documents/{id}` | Fetch one document's metadata | 200 |
| `DELETE /documents/{id}` | Delete vectors and registry row | 204 |
| `POST /questions` | Return answer, citations, and retrieved chunks | 200 |
| `POST /auth/signup` | Create an account with an Argon2id password hash | 201 |
| `POST /auth/login` | Authenticate and issue a signed bearer token | 200 |
| `GET /observability` | Get local metrics and recent request traces | 200 |
| `GET /health` | Process liveness | 200 |

`/ask` remains as an undocumented compatibility alias. Errors use consistent
FastAPI details: 400 invalid/extraction guardrail, 404 missing document, 409
duplicate, 413 too large, 415 unsupported type, 422 schema validation, 429
rate-limited, and 503 provider/storage failures. Upstream internals are not
returned to clients.

The question response includes `citations` built from trusted retrieved data
and `retrieved_chunks` for every answer, including refusals. Each fetched item
includes its rank, source, text, stable ID, and cosine similarity.

### Guardrails and limitations

- Empty, over-length, and common prompt-injection/jailbreak phrases are blocked
  before retrieval. Pattern checks are not a complete injection detector.
- Retrieval thresholding is a heuristic off-topic/weak-evidence gate, not a
  semantic confidence measure.
- Retrieved file text is untrusted. Gemini output must match the JSON schema and
  cite only retrieved IDs; local extraction does not execute document text.
- Document ownership is enforced for list, get, delete, and retrieval APIs.
  Passwords are stored as Argon2id hashes and access tokens are signed JWTs.
- Secret values are checked in generated answers. This scan does not detect
  every transformed, encoded, or partial leak.
- Citation-ID checks and lexical overlap do not prove answer correctness,
  faithfulness, or that every sentence is supported. Human review remains
  necessary.
- Upload checks are not a substitute for antivirus or general malware scanning.
- In-memory rate limiting is per process/IP and does not coordinate multiple
  workers. Local SQLite/Chroma storage is single-instance, not a distributed
  deployment.

## Evaluation and testing

The evaluation runner uses real text from the checked-in PDFs, 25 questions,
20 answerable and 5 out-of-corpus, and compares two chunking settings. It
reports retrieval, threshold/refusal behavior, local answer key-term overlap,
and citation-ID/page coverage. See [EVAL.md](./EVAL.md) for definitions,
results, misses, and limitations.

The tests run API behaviors with deterministic fakes plus a real local
Chroma/SQLite upload → query → delete path using fixed test embeddings. Tests
cover success and error cases, cleanup, score conversion, citations, rate
limits, and malformed provider results. The Jupyter notebook runs the service
pipeline on the checked-in NIST PDF corpus using a temporary local store. It
does not demonstrate a user-provided DOCX corpus, independently reviewed
labels, or human-graded answer quality.
