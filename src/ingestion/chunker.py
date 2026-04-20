"""
chunker.py
----------
Split Document objects into smaller Chunk objects suitable for embedding.
Three strategies are provided so you can experiment in Week 2 and pick
the one that gives best retrieval quality for your doc type.

AI-103 concept: RAG — chunking strategy directly affects retrieval quality.
"""

from dataclasses import dataclass, field
from enum import Enum

import tiktoken

from src.ingestion.loader import Document


class ChunkStrategy(str, Enum):
    FIXED = "fixed"           # Simple fixed token window — fast, baseline
    SENTENCE = "sentence"     # Split on sentence boundaries — better coherence
    PARAGRAPH = "paragraph"   # Split on double newlines — good for structured docs


@dataclass
class Chunk:
    """A single chunk ready for embedding and indexing."""
    id: str                          # unique: "{source}_{chunk_index}"
    content: str
    source: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)


def chunk_documents(
    docs: list[Document],
    strategy: ChunkStrategy = ChunkStrategy.FIXED,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[Chunk]:
    """
    Split a list of Documents into Chunks using the specified strategy.

    Args:
        docs: Source documents from loader.py.
        strategy: Chunking algorithm to use.
        chunk_size: Target chunk size in tokens (FIXED/SENTENCE) or chars (PARAGRAPH).
        overlap: Token overlap between consecutive chunks (FIXED only).

    Returns:
        Flat list of Chunk objects across all documents.

    Exam tip: Know the trade-offs —
      FIXED: predictable size, may cut mid-sentence → good for dense reference docs
      SENTENCE: coherent units → good for FAQ / support tickets
      PARAGRAPH: preserves structure → good for changelogs, documentation
    """
    chunks: list[Chunk] = []

    for doc in docs:
        if strategy == ChunkStrategy.FIXED:
            doc_chunks = _chunk_fixed(doc, chunk_size, overlap)
        elif strategy == ChunkStrategy.SENTENCE:
            doc_chunks = _chunk_sentence(doc, chunk_size)
        else:
            doc_chunks = _chunk_paragraph(doc, chunk_size)

        chunks.extend(doc_chunks)

    return chunks


def _chunk_fixed(doc: Document, chunk_size: int, overlap: int) -> list[Chunk]:
    """Fixed-size token window with overlap."""
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(doc.content)
    chunks: list[Chunk] = []
    start = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        text = enc.decode(chunk_tokens)
        chunks.append(
            Chunk(
                id=f"{doc.source}_{len(chunks)}",
                content=text,
                source=doc.source,
                chunk_index=len(chunks),
                metadata={**doc.metadata, "strategy": "fixed", "token_count": len(chunk_tokens)},
            )
        )
        start += chunk_size - overlap

    return chunks


def _chunk_sentence(doc: Document, max_tokens: int) -> list[Chunk]:
    """
    Accumulate sentences until approaching max_tokens, then start a new chunk.
    Simple sentence boundary: split on '. ', '! ', '? '
    """
    enc = tiktoken.get_encoding("cl100k_base")
    import re
    sentences = re.split(r"(?<=[.!?])\s+", doc.content)

    chunks: list[Chunk] = []
    current: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        sentence_tokens = len(enc.encode(sentence))
        if current_tokens + sentence_tokens > max_tokens and current:
            chunks.append(
                Chunk(
                    id=f"{doc.source}_{len(chunks)}",
                    content=" ".join(current),
                    source=doc.source,
                    chunk_index=len(chunks),
                    metadata={**doc.metadata, "strategy": "sentence"},
                )
            )
            current = []
            current_tokens = 0
        current.append(sentence)
        current_tokens += sentence_tokens

    if current:
        chunks.append(
            Chunk(
                id=f"{doc.source}_{len(chunks)}",
                content=" ".join(current),
                source=doc.source,
                chunk_index=len(chunks),
                metadata={**doc.metadata, "strategy": "sentence"},
            )
        )

    return chunks


def _chunk_paragraph(doc: Document, max_chars: int) -> list[Chunk]:
    """Split on double newlines (paragraph boundaries)."""
    paragraphs = [p.strip() for p in doc.content.split("\n\n") if p.strip()]
    chunks: list[Chunk] = []
    current_parts: list[str] = []
    current_len = 0

    for para in paragraphs:
        if current_len + len(para) > max_chars and current_parts:
            chunks.append(
                Chunk(
                    id=f"{doc.source}_{len(chunks)}",
                    content="\n\n".join(current_parts),
                    source=doc.source,
                    chunk_index=len(chunks),
                    metadata={**doc.metadata, "strategy": "paragraph"},
                )
            )
            current_parts = []
            current_len = 0
        current_parts.append(para)
        current_len += len(para)

    if current_parts:
        chunks.append(
            Chunk(
                id=f"{doc.source}_{len(chunks)}",
                content="\n\n".join(current_parts),
                source=doc.source,
                chunk_index=len(chunks),
                metadata={**doc.metadata, "strategy": "paragraph"},
            )
        )

    return chunks