"""
generator.py
------------
Generate a grounded answer using Azure OpenAI GPT-4o, given a question
and retrieved context chunks.

AI-103 concept: Generative Application Lifecycle — the generation step
of RAG, including structured output, source attribution, and token tracking.
"""

from dataclasses import dataclass

import structlog
from openai import AzureOpenAI

from config.settings import settings
from src.generation.prompt_templates import build_messages
from src.ingestion.embedder import get_openai_client
from src.retrieval.searcher import RetrievedChunk

log = structlog.get_logger()


@dataclass
class GenerationResult:
    """The output of a single Q&A turn."""
    answer: str
    sources: list[str]          # deduplicated list of source filenames cited
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    @property
    def cost_usd(self) -> float:
        """
        Approximate cost at GPT-4o pricing (April 2026).
        Update these rates as Azure pricing changes.
        Input: $5.00 / 1M tokens | Output: $15.00 / 1M tokens
        """
        return (self.prompt_tokens * 5 + self.completion_tokens * 15) / 1_000_000


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
    client: AzureOpenAI | None = None,
) -> GenerationResult:
    """
    Generate a grounded answer for the given question using retrieved chunks.

    Args:
        question: The user's original question.
        chunks: Retrieved context chunks from searcher.py.
        client: Optional pre-built AzureOpenAI client (useful in tests).

    Returns:
        GenerationResult with the answer, cited sources, and token usage.

    Exam tip: Grounding = injecting retrieved context into the prompt so the
    model answers from documents, not from parametric (training-time) knowledge.
    This is the core responsible AI technique for reducing hallucinations in RAG.
    """
    if not chunks:
        return GenerationResult(
            answer="I could not find relevant information in the documents to answer your question.",
            sources=[],
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
        )

    oai_client = client or get_openai_client()
    messages = build_messages(question, chunks)

    log.info(
        "generating_answer",
        question_preview=question[:80],
        context_chunks=len(chunks),
    )

    response = oai_client.chat.completions.create(
        model=settings.azure_openai_chat_deployment,
        messages=messages,
        max_tokens=settings.max_tokens_response,
        temperature=0.0,   # deterministic — important for grounded Q&A
    )

    answer = response.choices[0].message.content or ""
    usage = response.usage

    # Extract unique source filenames from the chunks used
    sources = list(dict.fromkeys(c.source for c in chunks))

    result = GenerationResult(
        answer=answer,
        sources=sources,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
    )

    log.info(
        "answer_generated",
        total_tokens=result.total_tokens,
        cost_usd=f"${result.cost_usd:.5f}",
        sources=result.sources,
    )

    return result