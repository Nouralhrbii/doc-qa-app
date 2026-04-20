"""
ingest_docs.py
--------------
CLI script to run the full ingestion pipeline:
  load → chunk → embed → index

Run with:
  python scripts/ingest_docs.py --folder data/raw --strategy sentence --overwrite

AI-103 exam tip: Know each step of the ingestion pipeline and when you'd
choose each chunking strategy. This is commonly scenario-tested.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import structlog

from src.ingestion.chunker import ChunkStrategy, chunk_documents
from src.ingestion.embedder import embed_chunks
from src.ingestion.indexer import create_index, upload_documents
from src.ingestion.loader import load_from_folder

log = structlog.get_logger()


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into Azure AI Search.")
    parser.add_argument("--folder", required=True, help="Path to folder containing source documents.")
    parser.add_argument(
        "--strategy",
        choices=["fixed", "sentence", "paragraph"],
        default="sentence",
        help="Chunking strategy to use.",
    )
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true", help="Delete and recreate the index.")
    args = parser.parse_args()

    log.info("ingestion_started", folder=args.folder, strategy=args.strategy)

    # Step 1: load
    docs = load_from_folder(args.folder)
    log.info("documents_loaded", count=len(docs))

    # Step 2: chunk
    strategy = ChunkStrategy(args.strategy)
    chunks = chunk_documents(docs, strategy=strategy, chunk_size=args.chunk_size, overlap=args.overlap)
    log.info("documents_chunked", total_chunks=len(chunks))

    # Step 3: create index
    create_index(overwrite=args.overwrite)

    # Step 4: embed + upload
    documents = embed_chunks(chunks)
    upload_documents(documents)

    log.info("ingestion_complete", total_documents=len(documents))


if __name__ == "__main__":
    main()