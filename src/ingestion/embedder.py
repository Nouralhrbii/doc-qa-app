"""
embedder.py
-----------
Generate vector embeddings for each Chunk using Azure OpenAI
text-embedding-3-large via managed identity auth (no hardcoded keys).

AI-103 concept: Vector search foundation — embeddings turn text into
searchable vectors in Azure AI Search's HNSW index.
"""

import structlog
from azure.identity import DefaultAzureCredential
from openai import AzureOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import settings
from src.ingestion.chunker import Chunk

log = structlog.get_logger()

EMBEDDING_DIMENSIONS = 3072  # text-embedding-3-large output size


def get_openai_client() -> AzureOpenAI:
    """
    Return an AzureOpenAI client authenticated via managed identity.
    Falls back to API key in local dev if AZURE_OPENAI_API_KEY env var is set.

    Exam tip: DefaultAzureCredential tries in order:
      EnvironmentCredential → WorkloadIdentityCredential →
      ManagedIdentityCredential → AzureCliCredential
    In production on App Service: ManagedIdentityCredential kicks in automatically.
    """
    credential = DefaultAzureCredential()
    token = credential.get_token("https://cognitiveservices.azure.com/.default")

    return AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_version=settings.azure_openai_api_version,
        azure_ad_token=token.token,
    )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
def embed_text(client: AzureOpenAI, text: str) -> list[float]:
    """
    Embed a single text string. Retries up to 3x on transient errors.

    Args:
        client: Authenticated AzureOpenAI client.
        text: Text to embed (should be a single chunk's content).

    Returns:
        List of floats (3072 dimensions for text-embedding-3-large).
    """
    response = client.embeddings.create(
        model=settings.azure_openai_embedding_deployment,
        input=text,
    )
    return response.data[0].embedding


def embed_chunks(chunks: list[Chunk]) -> list[dict]:
    """
    Embed all chunks and return a list of dicts ready for Azure AI Search upload.

    Each dict matches the index schema defined in indexer.py.

    Args:
        chunks: List of Chunk objects from chunker.py.

    Returns:
        List of dicts with id, content, source, embedding, and metadata fields.
    """
    client = get_openai_client()
    documents = []

    for i, chunk in enumerate(chunks):
        log.info("embedding_chunk", index=i, total=len(chunks), source=chunk.source)
        vector = embed_text(client, chunk.content)
        documents.append(
            {
                "id": chunk.id,
                "content": chunk.content,
                "source": chunk.source,
                "chunk_index": chunk.chunk_index,
                "embedding": vector,
                "metadata_json": str(chunk.metadata),
            }
        )

    log.info("embedding_complete", total_chunks=len(documents))
    return documents