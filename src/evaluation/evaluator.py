"""
evaluator.py
------------
Evaluate the quality of generated answers using Azure AI Evaluation.
Run this on a test set of 50+ Q&A pairs to produce the metrics you'll
put in your GitHub README.

AI-103 concept: Responsible AI evaluation — groundedness (no hallucinations),
relevance (answers the question), and coherence are the three core metrics.

This is what makes your portfolio project stand out: most tutorial projects
don't include an evaluation pipeline.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import structlog
from azure.ai.evaluation import (
    AzureOpenAIModelConfiguration,
    CoherenceEvaluator,
    GroundednessEvaluator,
    RelevanceEvaluator,
)
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

from config.settings import settings
from src.generation.generator import GenerationResult, generate_answer
from src.retrieval.searcher import search

log = structlog.get_logger()


@dataclass
class EvalSample:
    """A single question/expected-answer pair for evaluation."""
    question: str
    ground_truth: str   # the correct answer (from your test set)


@dataclass
class EvalResult:
    question: str
    generated_answer: str
    context: str            # concatenated chunk content used as context
    groundedness: float     # 1–5: does the answer stay within the context?
    relevance: float        # 1–5: does the answer address the question?
    coherence: float        # 1–5: is the answer well-written and logical?
    sources: list[str]
    total_tokens: int
    cost_usd: float

    @property
    def avg_score(self) -> float:
        return (self.groundedness + self.relevance + self.coherence) / 3


def _get_model_config() -> AzureOpenAIModelConfiguration:
    """Build the evaluator model config using managed identity."""
    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(),
        "https://cognitiveservices.azure.com/.default",
    )
    return AzureOpenAIModelConfiguration(
        azure_endpoint=settings.azure_openai_endpoint,
        azure_deployment=settings.azure_openai_chat_deployment,
        api_version=settings.azure_openai_api_version,
        azure_ad_token_provider=token_provider,
    )


def evaluate_sample(
    sample: EvalSample,
    model_config: AzureOpenAIModelConfiguration | None = None,
) -> EvalResult:
    """
    Run the full RAG pipeline on one sample and evaluate the output.

    Args:
        sample: Question + ground truth answer.
        model_config: Evaluator model config (built once and reused).

    Returns:
        EvalResult with quality scores and token cost.
    """
    cfg = model_config or _get_model_config()

    # Run the pipeline
    chunks = search(sample.question)
    result: GenerationResult = generate_answer(sample.question, chunks)
    context = "\n\n".join(c.content for c in chunks)

    # Evaluate with Azure AI Evaluation
    groundedness_eval = GroundednessEvaluator(model_config=cfg)
    relevance_eval = RelevanceEvaluator(model_config=cfg)
    coherence_eval = CoherenceEvaluator(model_config=cfg)

    g_score = groundedness_eval(
        response=result.answer,
        context=context,
    )
    r_score = relevance_eval(
        query=sample.question,
        response=result.answer,
        context=context,
    )
    c_score = coherence_eval(
        query=sample.question,
        response=result.answer,
    )

    return EvalResult(
        question=sample.question,
        generated_answer=result.answer,
        context=context,
        groundedness=g_score.get("groundedness", 0),
        relevance=r_score.get("relevance", 0),
        coherence=c_score.get("coherence", 0),
        sources=result.sources,
        total_tokens=result.total_tokens,
        cost_usd=result.cost_usd,
    )


def run_evaluation(
    samples: list[EvalSample],
    output_path: str = "docs/eval_report.json",
) -> dict:
    """
    Run evaluation on a full test set and save a JSON report.

    Args:
        samples: List of EvalSample objects (load from a JSON file).
        output_path: Where to save the report.

    Returns:
        Summary dict with aggregate metrics — put these in your README.
    """
    model_config = _get_model_config()
    results: list[EvalResult] = []

    for i, sample in enumerate(samples):
        log.info("evaluating_sample", index=i + 1, total=len(samples))
        try:
            result = evaluate_sample(sample, model_config)
            results.append(result)
        except Exception as exc:
            log.error("eval_sample_failed", question=sample.question[:60], error=str(exc))

    # Aggregate metrics
    summary = {
        "total_samples": len(results),
        "avg_groundedness": round(sum(r.groundedness for r in results) / len(results), 2),
        "avg_relevance": round(sum(r.relevance for r in results) / len(results), 2),
        "avg_coherence": round(sum(r.coherence for r in results) / len(results), 2),
        "avg_score": round(sum(r.avg_score for r in results) / len(results), 2),
        "total_tokens": sum(r.total_tokens for r in results),
        "total_cost_usd": round(sum(r.cost_usd for r in results), 4),
        "cost_per_query_usd": round(sum(r.cost_usd for r in results) / len(results), 5),
        "detailed_results": [
            {
                "question": r.question,
                "groundedness": r.groundedness,
                "relevance": r.relevance,
                "coherence": r.coherence,
                "sources": r.sources,
                "tokens": r.total_tokens,
            }
            for r in results
        ],
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(summary, indent=2))
    log.info("eval_report_saved", path=output_path, avg_score=summary["avg_score"])

    return summary