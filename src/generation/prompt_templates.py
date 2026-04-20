"""
prompt_templates.py
-------------------
Centralised prompt templates for the Q&A pipeline.
Keeping prompts here (not scattered in business logic) makes them easy
to version, A/B test, and audit — a responsible AI best practice.

AI-103 concept: Prompt engineering — system prompt design, grounding
instructions, and citation formatting are all testable exam topics.
"""

SYSTEM_PROMPT = """\
You are a helpful document assistant. Your job is to answer the user's question
using ONLY the context passages provided below. Each passage is labelled with
its source document name.

Rules you MUST follow:
1. Answer only from the provided context. Do not use outside knowledge.
2. If the context does not contain enough information to answer, say:
   "I don't have enough information in the provided documents to answer that."
3. Always cite your sources. After each factual claim, add a parenthetical
   citation: (Source: <filename>).
4. Keep your answer concise and focused. Avoid repeating the question.
5. If multiple sources agree, cite all of them.
6. Never invent facts, statistics, or details not present in the context.

Context:
{context}
"""

USER_PROMPT_TEMPLATE = """\
Question: {question}

Please answer based only on the context provided in the system message.
"""


def build_context_block(chunks) -> str:
    """
    Format retrieved chunks into a numbered context block for the system prompt.

    Each chunk is labelled with its source filename so the model can cite it.

    Args:
        chunks: List of RetrievedChunk objects from searcher.py.

    Returns:
        Formatted string to inject into SYSTEM_PROMPT.
    """
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(f"[{i}] Source: {chunk.source}\n{chunk.content}")
    return "\n\n---\n\n".join(parts)


def build_messages(question: str, chunks) -> list[dict]:
    """
    Build the messages list for the Azure OpenAI chat completion call.

    Returns:
        List of message dicts: [{"role": "system", ...}, {"role": "user", ...}]
    """
    context = build_context_block(chunks)
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(question=question)},
    ]