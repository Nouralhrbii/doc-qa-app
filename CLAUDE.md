# CLAUDE.md — doc-qa-app

This file gives Claude (and any AI coding assistant) the context needed to work
effectively in this codebase without asking repetitive questions.

---

## What this project is

A production-ready REST API that answers natural language questions grounded in
uploaded documents. Built as Phase 1 of an AI-103 certification portfolio.

Stack: Python 3.11+, FastAPI, Azure OpenAI (GPT-4o + text-embedding-3-large),
Azure AI Search (hybrid BM25 + HNSW vector), Azure AI Content Safety,
Azure AI Evaluation, Pydantic v2, structlog.

---

## Project structure

```
doc-qa-app/
├── api/
│   ├── main.py              # FastAPI app — POST /ask, GET /health, lifespan
│   └── models.py            # AskRequest, AskResponse, HealthResponse
├── config/
│   ├── settings.py          # Pydantic-settings — all config from env vars
│   └── logging_config.py    # Structured JSON logging (stdout, Azure Monitor)
├── src/
│   ├── ingestion/
│   │   ├── loader.py        # Load PDF/DOCX/TXT/MD → Document objects
│   │   ├── chunker.py       # Fixed / sentence / paragraph chunking → Chunk objects
│   │   ├── embedder.py      # Embed chunks → list[dict] for Azure AI Search
│   │   └── indexer.py       # Create index schema + upload documents
│   ├── retrieval/
│   │   └── searcher.py      # Hybrid search (BM25 + HNSW + RRF) → list[RetrievedChunk]
│   ├── generation/
│   │   ├── generator.py     # GPT-4o grounded generation → GenerationResult
│   │   └── prompt_templates.py  # System prompt + context builder
│   ├── safety/
│   │   └── content_safety.py    # Azure AI Content Safety — 4 harm categories
│   └── evaluation/
│       ├── evaluator.py     # Azure AI Evaluation — groundedness, relevance, coherence
│       └── metrics.py       # Local fast checks — citation, length, refusal
├── scripts/
│   ├── ingest_docs.py       # CLI: load → chunk → embed → index
│   └── run_evaluation.py    # CLI: evaluate pipeline on eval_set.json
├── tests/
│   ├── conftest.py          # Shared fixtures (stub_env, chunk fixtures)
│   ├── test_loader.py
│   ├── test_chunker.py
│   ├── test_retrieval.py
│   ├── test_generation.py
│   ├── test_safety.py
│   ├── test_metrics.py
│   └── test_api.py
├── data/
│   ├── raw/                 # Drop source documents here (.pdf, .docx, .md, .txt)
│   └── eval_set.json        # 20 Q&A pairs for evaluation
├── conftest.py              # ROOT conftest — stubs azure.* + sets env vars before import
├── docs/architecture.md
├── Dockerfile
├── docker-compose.yml
├── startup.sh               # Azure App Service startup command
├── Makefile
├── pytest.ini
├── requirements.txt
└── .env.example
```

---

## Key conventions

### Authentication
Always use `DefaultAzureCredential` — never hardcode API keys. In production
the App Service managed identity is used. Locally, `AzureCliCredential` picks
up from `az login`. See `embedder.py::get_openai_client()`.

### Settings
All configuration lives in `config/settings.py` via `pydantic-settings`. Every
value comes from environment variables or `.env`. Never import raw `os.environ`
in business logic — always import `from config.settings import settings`.

### Chunking
Three strategies in `chunker.py`:
- `FIXED` — token window with overlap (baseline, fast)
- `SENTENCE` — split on sentence boundaries (good for FAQs, prose)
- `PARAGRAPH` — split on `\n\n` (good for structured docs with headers)

Default strategy for `data/raw/` is `sentence`. Change with `--strategy` flag.

### Pipeline flow (request)
```
POST /ask
  → content_safety.check_text(question)       # 400 if blocked
  → searcher.search(query, top_k)             # BM25 + HNSW + RRF
  → generator.generate_answer(question, chunks) # GPT-4o temp=0
  → content_safety.check_text(answer)         # 500 if blocked
  → AskResponse
```

### Pipeline flow (ingestion)
```
scripts/ingest_docs.py
  → loader.load_from_folder(folder)           # → list[Document]
  → chunker.chunk_documents(docs, strategy)   # → list[Chunk]
  → indexer.create_index(overwrite)           # create/recreate index
  → embedder.embed_chunks(chunks)             # → list[dict] with embeddings
  → indexer.upload_documents(documents)       # upload in batches of 100
```

### Temperature
Always `temperature=0.0` for generation. This project is grounded Q&A — 
determinism is required. Never change this without a documented reason.

### Logging
Use `structlog.get_logger()` in every module. Log structured key-value pairs,
not f-strings. Example: `log.info("search_complete", results=len(chunks))`.
In production (App Service) this outputs JSON for Azure Monitor.

---

## Testing

### Run tests (no Azure needed)
```bash
pytest -m "not integration" -v
```

### How mocking works
The root `conftest.py` does two things before any test file imports `src.*`:
1. Sets all required env vars with `os.environ.setdefault()` so `Settings()`
   never raises `ValidationError`.
2. Stubs `azure.*`, `openai`, `tiktoken`, `structlog`, `tenacity` in
   `sys.modules` so Azure SDK is not required.

Individual test files use `@patch("src.module.function")` to control return
values for specific calls.

### Adding a new test
- If it needs Azure: add `@pytest.mark.integration`
- All other tests: mock at the boundary, no real Azure calls
- Never import from `azure.*` at test module top-level — import inside the
  function or fixture body to avoid breaking collection when azure is stubbed

### Test file conventions
```python
@patch("src.retrieval.searcher.get_search_client")
@patch("src.retrieval.searcher.embed_text")
def test_something(mock_embed, mock_search_client):
    mock_embed.return_value = [0.1] * 3072
    mock_search_client.return_value.search.return_value = iter([...])
```

---

## Common tasks

### Add a new document format (e.g. HTML)
1. Add a `_load_html()` function in `src/ingestion/loader.py`
2. Add `.html` to the extension check in `load_from_folder()`
3. Add tests in `tests/test_loader.py`

### Change chunking strategy
```bash
python scripts/ingest_docs.py --folder data/raw --strategy paragraph --overwrite
```

### Add a new API field to AskRequest
1. Add the field to `AskRequest` in `api/models.py` with validation
2. Pass it through `api/main.py` to `searcher.search()`
3. Handle it in `src/retrieval/searcher.py`
4. Add a test in `tests/test_api.py` covering the happy path and validation

### Add a new evaluation metric
Add it to `src/evaluation/metrics.py` as a standalone function.
Add tests in `tests/test_metrics.py`.
For Azure AI Evaluation metrics, extend `src/evaluation/evaluator.py`.

---

## Deployment

### Local dev
```bash
make install && make serve    # http://localhost:8000/docs
```

### Docker
```bash
docker build -t doc-qa-app .
docker-compose up
```

### Azure App Service
```bash
make deploy
make assign-identity
# Then grant managed identity these RBAC roles:
# - Cognitive Services OpenAI User (on Azure OpenAI resource)
# - Search Index Data Contributor (on Azure AI Search)
# - Cognitive Services User (on Content Safety)
```

---

## Azure service dependencies

| Service | Used in | Auth |
|---|---|---|
| Azure OpenAI (GPT-4o) | generator.py | DefaultAzureCredential |
| Azure OpenAI (text-embedding-3-large) | embedder.py | DefaultAzureCredential |
| Azure AI Search | indexer.py, searcher.py | DefaultAzureCredential |
| Azure AI Content Safety | content_safety.py | DefaultAzureCredential |
| Azure AI Evaluation | evaluator.py | DefaultAzureCredential |
| Azure Key Vault | (optional) secret management | DefaultAzureCredential |

---

## What NOT to do

- Do not hardcode API keys anywhere — use DefaultAzureCredential
- Do not change `temperature=0.0` in generator.py without documenting why
- Do not import `azure.*` at module top-level in test files
- Do not use `--overwrite` when adding new docs to an existing index
- Do not run evaluation before running ingestion — scores will be ~1.0
- Do not commit `.env` — it is gitignored
- Do not add `data/raw/` to git — documents may be proprietary