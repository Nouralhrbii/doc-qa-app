"""
indexer.py
----------
Create an Azure AI Search index with both keyword and vector fields,
then upload embedded chunks to it.

AI-103 concept: Azure AI Search index schema — understanding field types,
searchable vs filterable vs retrievable, and vector configuration
is a heavily tested area.
"""

import structlog
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SimpleField,
    SearchableField,
    VectorSearch,
    VectorSearchProfile,
)

from config.settings import settings

log = structlog.get_logger()

INDEX_SCHEMA = [
    SimpleField(
        name="id",
        type=SearchFieldDataType.String,
        key=True,
        filterable=True,
    ),
    SearchableField(
        name="content",
        type=SearchFieldDataType.String,
        # searchable=True is implicit for SearchableField
        # This field participates in BM25 keyword search
    ),
    SimpleField(
        name="source",
        type=SearchFieldDataType.String,
        filterable=True,
        retrievable=True,
    ),
    SimpleField(
        name="chunk_index",
        type=SearchFieldDataType.Int32,
        filterable=True,
        retrievable=True,
    ),
    SimpleField(
        name="metadata_json",
        type=SearchFieldDataType.String,
        retrievable=True,
    ),
    SearchField(
        name="embedding",
        type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
        searchable=True,
        vector_search_dimensions=3072,         # text-embedding-3-large
        vector_search_profile_name="hnsw-profile",
        # Exam tip: HNSW (Hierarchical Navigable Small World) is the ANN
        # algorithm used for approximate vector search in Azure AI Search.
        # It trades a small accuracy loss for dramatically faster search.
    ),
]

VECTOR_SEARCH_CONFIG = VectorSearch(
    algorithms=[HnswAlgorithmConfiguration(name="hnsw-algo")],
    profiles=[VectorSearchProfile(name="hnsw-profile", algorithm_configuration_name="hnsw-algo")],
)


def get_index_client() -> SearchIndexClient:
    credential = DefaultAzureCredential()
    return SearchIndexClient(
        endpoint=settings.azure_search_endpoint,
        credential=credential,
    )


def get_search_client() -> SearchClient:
    credential = DefaultAzureCredential()
    return SearchClient(
        endpoint=settings.azure_search_endpoint,
        index_name=settings.azure_search_index_name,
        credential=credential,
    )


def create_index(overwrite: bool = False) -> None:
    """
    Create (or recreate) the Azure AI Search index.

    Args:
        overwrite: If True, delete and recreate existing index.

    Exam tip: Deleting and recreating an index also deletes all its documents.
    Use overwrite=True only during development or full re-ingestion.
    """
    client = get_index_client()

    if overwrite:
        try:
            client.delete_index(settings.azure_search_index_name)
            log.info("index_deleted", name=settings.azure_search_index_name)
        except Exception:
            pass

    index = SearchIndex(
        name=settings.azure_search_index_name,
        fields=INDEX_SCHEMA,
        vector_search=VECTOR_SEARCH_CONFIG,
    )
    client.create_or_update_index(index)
    log.info("index_created", name=settings.azure_search_index_name)


def upload_documents(documents: list[dict], batch_size: int = 100) -> None:
    """
    Upload embedded documents to the index in batches.

    Args:
        documents: List of dicts from embedder.embed_chunks().
        batch_size: Azure AI Search supports up to 1000 docs per batch,
                    but 100 is a safe default.
    """
    client = get_search_client()

    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        result = client.upload_documents(documents=batch)
        succeeded = sum(1 for r in result if r.succeeded)
        log.info(
            "batch_uploaded",
            batch=i // batch_size + 1,
            succeeded=succeeded,
            total_in_batch=len(batch),
        )

    log.info("upload_complete", total_documents=len(documents))