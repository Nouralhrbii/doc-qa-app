"""
main.py
-------
FastAPI application exposing the Document Q&A pipeline as a REST API.
This is what you deploy to Azure App Service.

Endpoints:
  POST /ask     — main Q&A endpoint
  GET  /health  — liveness check for App Service health probes
  GET  /docs    — auto-generated Swagger UI (FastAPI default)

AI-103 concept: Generative Application Lifecycle — deploying a generative
app as a scalable API with auth, safety, and observability wired in.
"""

import time
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from api.models import AskRequest, AskResponse, HealthResponse
from config.logging_config import configure_logging
from config.settings import settings
from src.generation.generator import generate_answer
from src.retrieval.searcher import search
from src.safety.content_safety import BLOCKED_RESPONSE, SafetyDecision, check_text

log = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once at startup before the app begins accepting requests,
    and once at shutdown after the last request completes.

    asynccontextmanager turns a generator into a context manager:
      - everything before `yield` = startup
      - everything after  `yield` = shutdown
    """
    configure_logging()
    log.info("app_starting", version="1.0.0")
    yield
    log.info("app_stopping")


app = FastAPI(
    title="Document Q&A API",
    description="Grounded Q&A over your documents using Azure AI Search + GPT-4o.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten this in production
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health():
    """Liveness check — Azure App Service health probes hit this."""
    return HealthResponse(status="ok")


@app.post("/ask", response_model=AskResponse, tags=["qa"])
async def ask(request: AskRequest, http_request: Request):
    """
    Answer a question using documents in the Azure AI Search index.

    Pipeline:
      1. Safety check on incoming question
      2. Hybrid search (keyword + vector) to retrieve relevant chunks
      3. Generate grounded answer with GPT-4o
      4. Safety check on generated answer
      5. Return answer with sources and metadata
    """
    start = time.perf_counter()

    # Step 1: safety check on the question
    input_safety = check_text(request.question)
    if not input_safety.is_safe:
        log.warning("question_blocked_by_safety", categories=input_safety.flagged_categories)
        raise HTTPException(
            status_code=400,
            detail={
                "error": "content_safety_violation",
                "message": BLOCKED_RESPONSE,
                "flagged_categories": input_safety.flagged_categories,
            },
        )

    # Step 2: retrieve relevant chunks
    chunks = search(query=request.question, top_k=request.top_k)

    if not chunks:
        return AskResponse(
            answer="I couldn't find any relevant documents to answer your question.",
            sources=[],
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            latency_ms=int((time.perf_counter() - start) * 1000),
        )

    # Step 3: generate grounded answer
    result = generate_answer(question=request.question, chunks=chunks)

    # Step 4: safety check on the generated answer
    output_safety = check_text(result.answer)
    if not output_safety.is_safe:
        log.error("generated_answer_blocked_by_safety", categories=output_safety.flagged_categories)
        raise HTTPException(
            status_code=500,
            detail={
                "error": "output_safety_violation",
                "message": "The generated response was blocked by content safety filters.",
            },
        )

    latency_ms = int((time.perf_counter() - start) * 1000)
    log.info("request_complete", latency_ms=latency_ms, sources=result.sources)

    return AskResponse(
        answer=result.answer,
        sources=result.sources,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.total_tokens,
        latency_ms=latency_ms,
    )