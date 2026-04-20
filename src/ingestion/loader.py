"""
loader.py
---------
Load raw documents (PDF, DOCX, TXT) from a local folder or Azure Blob Storage
and return them as a list of Document objects ready for chunking.

AI-103 concept: Generative Application Lifecycle — data ingestion stage.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

import structlog

log = structlog.get_logger()


@dataclass
class Document:
    """A single source document before chunking."""
    content: str
    source: str                     # filename or blob URL
    metadata: dict = field(default_factory=dict)


def load_from_folder(folder_path: str) -> list[Document]:
    """
    Load all supported documents from a local folder.
    Supported formats: .pdf, .docx, .txt, .md

    Args:
        folder_path: Path to folder containing source documents.

    Returns:
        List of Document objects.

    TODO (Week 2): extend to pull from Azure Blob Storage instead.
    """
    docs: list[Document] = []
    folder = Path(folder_path)

    for file_path in folder.iterdir():
        if file_path.suffix.lower() == ".pdf":
            doc = _load_pdf(file_path)
        elif file_path.suffix.lower() == ".docx":
            doc = _load_docx(file_path)
        elif file_path.suffix.lower() in {".txt", ".md"}:
            doc = _load_text(file_path)
        else:
            log.info("skipping_unsupported_file", file=str(file_path))
            continue

        if doc:
            docs.append(doc)
            log.info("loaded_document", source=doc.source, chars=len(doc.content))

    return docs


def _load_pdf(file_path: Path) -> Document | None:
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(file_path))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return Document(
            content=text.strip(),
            source=file_path.name,
            metadata={"pages": len(reader.pages), "format": "pdf"},
        )
    except Exception as exc:
        log.error("pdf_load_failed", file=str(file_path), error=str(exc))
        return None


def _load_docx(file_path: Path) -> Document | None:
    try:
        from docx import Document as DocxDocument
        doc = DocxDocument(str(file_path))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return Document(
            content=text.strip(),
            source=file_path.name,
            metadata={"format": "docx"},
        )
    except Exception as exc:
        log.error("docx_load_failed", file=str(file_path), error=str(exc))
        return None


def _load_text(file_path: Path) -> Document | None:
    try:
        text = file_path.read_text(encoding="utf-8")
        return Document(
            content=text.strip(),
            source=file_path.name,
            metadata={"format": file_path.suffix.lstrip(".")},
        )
    except Exception as exc:
        log.error("text_load_failed", file=str(file_path), error=str(exc))
        return None