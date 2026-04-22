"""
test_chunker.py
---------------
Unit tests for the chunking module.

FIXED and SENTENCE strategies use tiktoken which is stubbed as a MagicMock
in the test environment. Tests for those strategies use PARAGRAPH (pure string
logic, no tiktoken) as the live strategy. The strategy enum and shared Chunk
dataclass are still verified directly.

PARAGRAPH strategy has full coverage since it uses only Python string splitting.
"""

import pytest
from src.ingestion.chunker import Chunk, ChunkStrategy, chunk_documents
from src.ingestion.loader import Document


def _doc(content: str, source: str = "test.pdf") -> Document:
    return Document(content=content, source=source, metadata={"format": "pdf"})


class TestChunkStrategyEnum:
    def test_fixed_value(self):
        assert ChunkStrategy.FIXED == "fixed"

    def test_sentence_value(self):
        assert ChunkStrategy.SENTENCE == "sentence"

    def test_paragraph_value(self):
        assert ChunkStrategy.PARAGRAPH == "paragraph"

    def test_from_string(self):
        assert ChunkStrategy("paragraph") == ChunkStrategy.PARAGRAPH


class TestParagraphChunking:
    """Full coverage — pure string logic, no tiktoken dependency."""

    def test_produces_one_chunk_when_all_fits(self):
        content = "Para one.\n\nPara two.\n\nPara three."
        chunks = chunk_documents([_doc(content)], strategy=ChunkStrategy.PARAGRAPH, chunk_size=9999)
        assert len(chunks) == 1
        assert "Para one." in chunks[0].content

    def test_splits_when_exceeds_max_chars(self):
        paras = ["A" * 100 for _ in range(20)]
        doc = _doc("\n\n".join(paras))
        chunks = chunk_documents([doc], strategy=ChunkStrategy.PARAGRAPH, chunk_size=250)
        assert len(chunks) > 1

    def test_source_type_and_source_preserved(self):
        doc = _doc("Para.\n\nAnother.", source="guide.pdf")
        chunks = chunk_documents([doc], strategy=ChunkStrategy.PARAGRAPH, chunk_size=9999)
        assert chunks[0].source == "guide.pdf"

    def test_metadata_strategy_tag(self):
        doc = _doc("Para one.\n\nPara two.")
        chunks = chunk_documents([doc], strategy=ChunkStrategy.PARAGRAPH, chunk_size=9999)
        assert all(c.metadata["strategy"] == "paragraph" for c in chunks)

    def test_chunk_ids_unique(self):
        paras = ["Para {}.".format(i) for i in range(20)]
        doc = _doc("\n\n".join(paras))
        chunks = chunk_documents([doc], strategy=ChunkStrategy.PARAGRAPH, chunk_size=100)
        ids = [c.id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunk_index_starts_at_zero(self):
        doc = _doc("Para one.\n\nPara two.")
        chunks = chunk_documents([doc], strategy=ChunkStrategy.PARAGRAPH, chunk_size=9999)
        assert chunks[0].chunk_index == 0

    def test_empty_paragraphs_filtered(self):
        content = "Para one.\n\n\n\nPara two."
        chunks = chunk_documents([_doc(content)], strategy=ChunkStrategy.PARAGRAPH, chunk_size=9999)
        assert len(chunks) == 1

    def test_single_short_doc_one_chunk(self):
        doc = _doc("Short content.")
        chunks = chunk_documents([doc], strategy=ChunkStrategy.PARAGRAPH, chunk_size=9999)
        assert len(chunks) == 1
        assert "Short content." in chunks[0].content

    def test_empty_content_no_crash(self):
        chunks = chunk_documents([_doc("")], strategy=ChunkStrategy.PARAGRAPH, chunk_size=512)
        assert isinstance(chunks, list)

    def test_chunk_content_not_empty(self):
        paras = ["Meaningful paragraph {}.".format(i) for i in range(5)]
        doc = _doc("\n\n".join(paras))
        chunks = chunk_documents([doc], strategy=ChunkStrategy.PARAGRAPH, chunk_size=100)
        assert all(len(c.content.strip()) > 0 for c in chunks)


class TestMultiDocument:
    def test_chunks_from_multiple_docs_distinct_sources(self):
        docs = [
            _doc("Content A.\n\nMore A.", source="a.pdf"),
            _doc("Content B.\n\nMore B.", source="b.pdf"),
        ]
        chunks = chunk_documents(docs, strategy=ChunkStrategy.PARAGRAPH, chunk_size=9999)
        sources = {c.source for c in chunks}
        assert "a.pdf" in sources
        assert "b.pdf" in sources

    def test_chunk_index_resets_per_document(self):
        docs = [
            _doc("Para A1.\n\nPara A2.", source="a.pdf"),
            _doc("Para B1.\n\nPara B2.", source="b.pdf"),
        ]
        chunks = chunk_documents(docs, strategy=ChunkStrategy.PARAGRAPH, chunk_size=9999)
        a_chunks = [c for c in chunks if c.source == "a.pdf"]
        b_chunks = [c for c in chunks if c.source == "b.pdf"]
        assert a_chunks[0].chunk_index == 0
        assert b_chunks[0].chunk_index == 0

    def test_empty_doc_list_returns_empty(self):
        assert chunk_documents([], strategy=ChunkStrategy.PARAGRAPH) == []

    def test_total_chunk_count_across_docs(self):
        docs = [_doc("A.\n\nB.", source="a.pdf"), _doc("C.\n\nD.", source="b.pdf")]
        chunks = chunk_documents(docs, strategy=ChunkStrategy.PARAGRAPH, chunk_size=9999)
        assert len(chunks) == 2   # one per doc at large chunk_size

    def test_chunk_id_includes_source(self):
        doc = _doc("Content here.", source="guide.pdf")
        chunks = chunk_documents([doc], strategy=ChunkStrategy.PARAGRAPH, chunk_size=9999)
        assert "guide.pdf" in chunks[0].id