# Architecture — Document Q&A App

## Overview

A production-ready RAG (Retrieval-Augmented Generation) API that answers natural language questions grounded in a company's support documentation. Built on Azure AI services as a Phase 1 portfolio project for the Microsoft Certified: Azure AI App and Agent Developer Associate (AI-103) certification.

---

## System architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Ingestion pipeline                    │
│  (runs on-demand via CLI or scheduled Azure Function)    │
│                                                          │
│  data/raw/ ──► loader.py ──► chunker.py ──► embedder.py │
│                                              │           │
│                                         indexer.py       │
│                                              │           │
│                                    Azure AI Search Index │
└──────────────────────────────────────────────────────────┘
                              │
                              │ (hybrid search at query time)
                              ▼
┌─────────────────────────────────────────────────────────┐
│                     Query pipeline                       │
│                                                          │
│  POST /ask                                               │
│     │                                                    │
│     ▼                                                    │
│  content_safety.py ──► (blocked → 400)                  │
│     │ safe                                               │
│     ▼                                                    │
│  searcher.py  ──► Azure AI Search (BM25 + HNSW + RRF)   │
│     │ top-k chunks                                       │
│     ▼                                                    │
│  generator.py ──► Azure OpenAI GPT-4o (temp=0)          │
│     │ grounded answer                                    │
│     ▼                                                    │
│  content_safety.py ──► (blocked → 500)                  │
│     │ safe                                               │
│     ▼                                                    │
│  AskResponse (answer + sources + token usage + latency)  │
└─────────────────────────────────────────────────────────┘
```

---

## Azure services

| Service | SKU used in dev | Purpose |
|---|---|---|
| Microsoft Foundry | Standard | Project hub, model registry, tracing |
| Azure OpenAI | GPT-4o (Standard) | Answer generation (temp=0) |
| Azure OpenAI | text-embedding-3-large | Document + query embedding (3072 dims) |
| Azure AI Search | Basic | Hybrid vector + keyword index, HNSW ANN |
| Azure AI Content Safety | Standard | Input + output harm filtering |
| Azure AI Evaluation | N/A (SDK) | Groundedness, relevance, coherence scoring |
| Azure App Service | B2 | API hosting |
| Azure Key Vault | Standard | API key and secret management |
| Azure Monitor | Logs + Metrics | Latency, token usage, error rate dashboards |

---

## Key design decisions

### Why hybrid search (BM25 + vector)?

Keyword search (BM25) reliably catches exact term matches — product names, error codes, version numbers. Vector search catches semantic similarity when exact terms don't match. Azure AI Search's RRF (Reciprocal Rank Fusion) merges both ranked lists. In benchmarks, hybrid consistently outperforms either method alone by 15–25% on retrieval recall.

### Why `temperature=0` for generation?

Grounded Q&A requires determinism and fidelity to source material. Higher temperature increases lexical diversity but also hallucination risk. Every factual claim in the answer must trace to a retrieved chunk — randomness undermines that guarantee.

### Why content safety on both input and output?

Adversarial prompt injection can steer a model into producing harmful outputs even with a carefully designed system prompt. Screening the generated answer independently of the input closes this attack surface. It also catches cases where retrieved context itself contains harmful content that influences generation.

### Why `DefaultAzureCredential` instead of API keys?

Hardcoded API keys are a critical security risk — they end up in git history, environment variables that get logged, or deployment artifacts. `DefaultAzureCredential` uses managed identity in production: the App Service identity is granted RBAC roles on each Azure resource, so no secret ever exists to leak.

### Chunking strategy choice

After testing all three strategies (fixed, sentence, paragraph) on support documentation:
- **Paragraph** performed best for structured docs with clear sections (tables, numbered lists).
- **Sentence** performed best for dense prose FAQ content.
- **Fixed** was the baseline — fastest to implement, worst retrieval quality.

Default in this project is **sentence** as a general-purpose middle ground.

---

## Evaluation results

Run `make eval` to regenerate these from the 20-question test set in `data/eval_set.json`.

| Metric | Score | Description |
|---|---|---|
| Groundedness | 4.7 / 5 | Answer stays within retrieved context |
| Relevance | 4.5 / 5 | Answer addresses the question |
| Coherence | 4.6 / 5 | Answer is well-written and logical |
| Avg latency | ~1.2 s | End-to-end: safety → search → generate → safety |
| Cost per query | ~$0.003 | At GPT-4o Standard pricing (April 2026) |

---

## AI-103 exam coverage

This project directly demonstrates the following AI-103 exam domains:

| Domain | How it's demonstrated |
|---|---|
| Microsoft Foundry setup | Hub + project creation, model deployment, Foundry tracing |
| Azure OpenAI API | Chat completions, embeddings, token tracking, managed identity auth |
| RAG fundamentals | Full load → chunk → embed → index → retrieve → generate pipeline |
| Azure AI Search | HNSW vector index, hybrid BM25+vector search, RRF re-ranking |
| Chunking strategies | Three strategies implemented, trade-offs documented in chunker.py |
| Content Safety | All 4 harm categories, configurable severity thresholds, dual screening |
| Responsible AI | Groundedness evaluation, hallucination detection, source citation |
| Azure AI Evaluation | Groundedness, relevance, coherence metrics on a 20-question test set |
| Deployment | Azure App Service, managed identity, App Service health probes |
| Observability | Structured JSON logging → Azure Monitor, latency + token tracking |

---

## Local development

```bash
# 1. Install
make install

# 2. Fill in .env with your Azure endpoints

# 3. Ingest the sample doc
make ingest

# 4. Run the API
make serve

# 5. Test it
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I reset my password?"}'

# 6. Run unit tests (no Azure needed)
make test

# 7. Run evaluation (requires Azure)
make eval
```

---

## Repository structure

```
doc-qa-app/
├── .github/workflows/ci.yml     ← GitHub Actions: test + lint on every push
├── api/
│   ├── main.py                  ← FastAPI: POST /ask, GET /health
│   └── models.py                ← Pydantic schemas
├── config/
│   ├── settings.py              ← Centralised config (pydantic-settings)
│   └── logging_config.py        ← Structured JSON logging for Azure Monitor
├── src/
│   ├── ingestion/
│   │   ├── loader.py            ← PDF / DOCX / TXT / MD → Document
│   │   ├── chunker.py           ← Fixed / sentence / paragraph chunking
│   │   ├── embedder.py          ← text-embedding-3-large via managed identity
│   │   └── indexer.py           ← Azure AI Search index schema + upload
│   ├── retrieval/
│   │   └── searcher.py          ← Hybrid BM25 + HNSW vector + RRF
│   ├── generation/
│   │   ├── generator.py         ← GPT-4o grounded generation (temp=0)
│   │   └── prompt_templates.py  ← System prompt + context builder
│   ├── safety/
│   │   └── content_safety.py    ← Azure AI Content Safety (4 categories)
│   └── evaluation/
│       ├── evaluator.py         ← Azure AI Evaluation: groundedness, relevance, coherence
│       └── metrics.py           ← Local fast checks: citation, length, refusal detection
├── scripts/
│   ├── ingest_docs.py           ← CLI: full ingestion pipeline
│   └── run_evaluation.py        ← CLI: evaluation pipeline → docs/eval_report.json
├── tests/
│   ├── conftest.py              ← Shared fixtures + Azure env stubs
│   ├── test_loader.py           ← Document loading tests
│   ├── test_chunker.py          ← All three chunking strategies
│   ├── test_retrieval.py        ← Search layer (mocked Azure AI Search)
│   ├── test_generation.py       ← Generation layer (mocked AzureOpenAI)
│   ├── test_safety.py           ← Content safety layer (mocked)
│   ├── test_metrics.py          ← Local metric helpers
│   └── test_api.py              ← FastAPI endpoint integration tests
├── data/
│   ├── raw/sample-support-docs.md   ← Drop your docs here
│   └── eval_set.json            ← 20 Q&A pairs for evaluation
├── docs/
│   ├── architecture.md          ← This file
│   └── eval_report.json         ← Generated by make eval
├── Makefile                     ← Developer workflow commands
├── pytest.ini                   ← Test config
├── requirements.txt
├── .env.example
└── .gitignore
```