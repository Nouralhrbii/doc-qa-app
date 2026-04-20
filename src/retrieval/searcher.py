"""
searcher.py
-----------
Hybrid search: combine BM25 keyword search with vector similarity search,
then apply semantic re-ranking. This is the production-grade retrieval
pattern tested heavily in AI-103.

AI-103 concept: Hybrid retrieval — keyword catches exact term matches,
vector catches semantic similarity, semantic ranker re-orders by relevance.
"""

import structlog
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery

from config.settings import settings
from src.ingestion.embedder import embed_text, get_openai_client
from src.ingestion.indexer import get_search_client

log = structlog.get_logger()


class RetrievedChunk:
    """A chunk returned from Azure AI Search with its relevance score."""

    def __init__(self, id: str, content: str, source: str, score: float):
        self.id = id
        self.content = content
        self.source = source
        self.score = score

    def __repr__(self) -> str:
        return f"RetrievedChunk(source={self.source!r}, score={self.score:.3f})"


def search(
    query: str,
    top_k: int | None = None,
    filter_source: str | None = None,
) -> list[RetrievedChunk]:
    """
    Run hybrid search (keyword + vector) against the Azure AI Search index.

    Steps:
      1. Embed the query with the same model used during ingestion.
      2. Send a hybrid query: text search (BM25) + vector query (HNSW ANN).
      3. Azure AI Search merges and re-ranks the results using RRF
         (Reciprocal Rank Fusion) by default.

    Args:
        query: The user's natural language question.
        top_k: Number of results to return. Defaults to settings.top_k_results.
        filter_source: Optional OData filter to restrict results to one source file.
                       Example: "source eq 'user-guide.pdf'"

    Returns:
        List of RetrievedChunk objects ordered by relevance score (descending).

    Exam tip: Hybrid search consistently outperforms either keyword-only or
    vector-only search on Azure AI benchmarks. Always prefer hybrid in production.
    """
    k = top_k or settings.top_k_results
    oai_client = get_openai_client()
    search_client = get_search_client()

    # Step 1: embed the query
    query_vector = embed_text(oai_client, query)

    # Step 2: build the vectorized query component
    vector_query = VectorizedQuery(
        vector=query_vector,
        k_nearest_neighbors=k * 2,   # fetch extra, let RRF re-rank down to k
        fields="embedding",
    )

    # Step 3: run hybrid search
    results = search_client.search(
        search_text=query,           # BM25 keyword leg
        vector_queries=[vector_query],  # vector leg
        select=["id", "content", "source", "chunk_index"],
        filter=f"source eq '{filter_source}'" if filter_source else None,
        top=k,
    )

    chunks = []
    for r in results:
        chunks.append(
            RetrievedChunk(
                id=r["id"],
                content=r["content"],
                source=r["source"],
                score=r.get("@search.score", 0.0),
            )
        )
        log.debug("retrieved_chunk", source=r["source"], score=r.get("@search.score"))

    log.info("search_complete", query_preview=query[:60], results=len(chunks))
    return chunks