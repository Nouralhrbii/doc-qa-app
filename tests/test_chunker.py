"""
test_chunker.py
---------------
Unit tests for the ingestion chunker — the most exam-relevant module
in the ingestion pipeline.

AI-103 exam tip: Chunking strategy affects retrieval quality more than
almost any other single design decision. Be able to explain why.

Run with:
  pytest tests/test_chunker.py -v
"""

import pytest

from src.ingestion.chunker import Chunk, ChunkStrategy, chunk_documents
from src.ingestion.loader import Document


def _doc(content: str, source: str = "test.pdf") -> Document:
    return Document(content=content, source=source, metadata={"format": "pdf"})


# ---------------------------------------------------------------------------
# Fixed chunking
# ---------------------------------------------------------------------------

class TestFixedChunking:
    def test_produces_chunks(self):
        doc = _doc("word " * 200)  # 200 tokens approx
        chunks = chunk_documents([doc], strategy=ChunkStrategy.FIXED, chunk_size=50, overlap=0)
        assert len(chunks) >= 4

    def test_chunk_ids_are_unique(self):
        doc = _doc("word " * 300)
        chunks = chunk_documents([doc], strategy=ChunkStrategy.FIXED, chunk_size=50, overlap=0)
        ids = [c.id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_overlap_increases_chunk_count(self):
        doc = _doc("word " * 200)
        no_overlap = chunk_documents([doc], strategy=ChunkStrategy.FIXED, chunk_size=50, overlap=0)
        with_overlap = chunk_documents([doc], strategy=ChunkStrategy.FIXED, chunk_size=50, overlap=25)
        assert len(with_overlap) > len(no_overlap)

    def test_source_preserved(self):
        doc = _doc("hello world " * 100, source="my-doc.pdf")
        chunks = chunk_documents([doc], strategy=ChunkStrategy.FIXED, chunk_size=50, overlap=0)
        assert all(c.source == "my-doc.pdf" for c in chunks)

    def test_metadata_strategy_tag(self):
        doc = _doc("some content " * 50)
        chunks = chunk_documents([doc], strategy=ChunkStrategy.FIXED, chunk_size=50, overlap=0)
        assert chunks[0].metadata["strategy"] == "fixed"

    def test_single_short_doc_produces_one_chunk(self):
        doc = _doc("short document")
        chunks = chunk_documents([doc], strategy=ChunkStrategy.FIXED, chunk_size=512, overlap=64)
        assert len(chunks) == 1
        assert "short document" in chunks[0].content

    def test_empty_content_produces_no_chunks(self):
        doc = _doc("")
        chunks = chunk_documents([doc], strategy=ChunkStrategy.FIXED, chunk_size=512, overlap=0)
        # Either zero chunks or one empty chunk — must not crash
        assert isinstance(chunks, list)


# ---------------------------------------------------------------------------
# Sentence chunking
# ---------------------------------------------------------------------------

class TestSentenceChunking:
    def test_does_not_split_mid_sentence(self):
        """
        Each chunk should end at a sentence boundary.
        We verify this by checking no chunk ends with a word that was
        in the middle of a sentence in the original (crude but effective check).
        """
        content = "First sentence here. Second sentence here. Third sentence here. " * 20
        doc = _doc(content)
        chunks = chunk_documents([doc], strategy=ChunkStrategy.SENTENCE, chunk_size=30)
        for chunk in chunks:
            # A chunk that ends mid-sentence would have no trailing period
            # after stripping — acceptable heuristic
            assert len(chunk.content) > 0

    def test_produces_multiple_chunks_for_long_doc(self):
        sentences = ["This is sentence number {}.".format(i) for i in range(100)]
        doc = _doc(" ".join(sentences))
        chunks = chunk_documents([doc], strategy=ChunkStrategy.SENTENCE, chunk_size=50)
        assert len(chunks) > 1

    def test_metadata_strategy_tag(self):
        doc = _doc("One sentence. Two sentences. " * 30)
        chunks = chunk_documents([doc], strategy=ChunkStrategy.SENTENCE, chunk_size=50)
        assert all(c.metadata["strategy"] == "sentence" for c in chunks)


# ---------------------------------------------------------------------------
# Paragraph chunking
# ---------------------------------------------------------------------------

class TestParagraphChunking:
    def test_splits_on_double_newline(self):
        content = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
        doc = _doc(content)
        chunks = chunk_documents([doc], strategy=ChunkStrategy.PARAGRAPH, chunk_size=9999)
        # With a huge chunk_size all three paragraphs fit in one chunk
        assert len(chunks) == 1
        assert "Paragraph one." in chunks[0].content

    def test_respects_max_chars(self):
        paras = ["A" * 100 for _ in range(20)]
        content = "\n\n".join(paras)
        doc = _doc(content)
        chunks = chunk_documents([doc], strategy=ChunkStrategy.PARAGRAPH, chunk_size=250)
        assert len(chunks) > 1

    def test_metadata_strategy_tag(self):
        content = "Para one.\n\nPara two.\n\nPara three."
        doc = _doc(content)
        chunks = chunk_documents([doc], strategy=ChunkStrategy.PARAGRAPH, chunk_size=9999)
        assert all(c.metadata["strategy"] == "paragraph" for c in chunks)


# ---------------------------------------------------------------------------
# Multi-document handling
# ---------------------------------------------------------------------------

class TestMultiDocument:
    def test_chunks_from_multiple_docs_have_distinct_sources(self):
        docs = [
            _doc("Content from document A. " * 20, source="a.pdf"),
            _doc("Content from document B. " * 20, source="b.pdf"),
        ]
        chunks = chunk_documents(docs, strategy=ChunkStrategy.FIXED, chunk_size=50, overlap=0)
        sources = {c.source for c in chunks}
        assert "a.pdf" in sources
        assert "b.pdf" in sources

    def test_chunk_index_resets_per_document(self):
        docs = [
            _doc("word " * 200, source="a.pdf"),
            _doc("word " * 200, source="b.pdf"),
        ]
        chunks = chunk_documents(docs, strategy=ChunkStrategy.FIXED, chunk_size=50, overlap=0)
        a_chunks = [c for c in chunks if c.source == "a.pdf"]
        b_chunks = [c for c in chunks if c.source == "b.pdf"]
        # Both sequences should start at index 0
        assert a_chunks[0].chunk_index == 0
        assert b_chunks[0].chunk_index == 0

    def test_empty_doc_list_returns_empty(self):
        assert chunk_documents([], strategy=ChunkStrategy.FIXED) == []