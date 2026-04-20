"""
test_loader.py
--------------
Unit tests for the document loader.
Creates real temporary files (no mocks needed — the loader is pure I/O).

Run with:
  pytest tests/test_loader.py -v
"""

import tempfile
from pathlib import Path

import pytest

from src.ingestion.loader import Document, load_from_folder


class TestLoadFromFolder:
    def test_loads_txt_file(self, tmp_path):
        (tmp_path / "notes.txt").write_text("Hello from a text file.")
        docs = load_from_folder(str(tmp_path))
        assert len(docs) == 1
        assert "Hello from a text file." in docs[0].content
        assert docs[0].source == "notes.txt"

    def test_loads_markdown_file(self, tmp_path):
        (tmp_path / "guide.md").write_text("# Heading\n\nSome content here.")
        docs = load_from_folder(str(tmp_path))
        assert len(docs) == 1
        assert "Some content" in docs[0].content

    def test_skips_unsupported_extensions(self, tmp_path):
        (tmp_path / "data.csv").write_text("col1,col2\n1,2")
        (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n")
        docs = load_from_folder(str(tmp_path))
        assert docs == []

    def test_loads_multiple_files(self, tmp_path):
        (tmp_path / "a.txt").write_text("Document A content.")
        (tmp_path / "b.md").write_text("Document B content.")
        docs = load_from_folder(str(tmp_path))
        assert len(docs) == 2
        sources = {d.source for d in docs}
        assert "a.txt" in sources
        assert "b.md" in sources

    def test_empty_folder_returns_empty_list(self, tmp_path):
        docs = load_from_folder(str(tmp_path))
        assert docs == []

    def test_document_has_metadata(self, tmp_path):
        (tmp_path / "readme.md").write_text("Some markdown content.")
        docs = load_from_folder(str(tmp_path))
        assert "format" in docs[0].metadata
        assert docs[0].metadata["format"] == "md"

    def test_strips_whitespace_from_content(self, tmp_path):
        (tmp_path / "padded.txt").write_text("   \n\nActual content.\n\n   ")
        docs = load_from_folder(str(tmp_path))
        assert docs[0].content == "Actual content."

    def test_handles_utf8_content(self, tmp_path):
        (tmp_path / "unicode.txt").write_text("Héllo wörld — café résumé.", encoding="utf-8")
        docs = load_from_folder(str(tmp_path))
        assert "café" in docs[0].content


class TestDocument:
    def test_document_fields(self):
        doc = Document(content="test content", source="test.pdf")
        assert doc.content == "test content"
        assert doc.source == "test.pdf"
        assert doc.metadata == {}

    def test_document_with_metadata(self):
        doc = Document(content="text", source="doc.pdf", metadata={"pages": 5})
        assert doc.metadata["pages"] == 5