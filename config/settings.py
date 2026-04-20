from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Azure OpenAI
    azure_openai_endpoint: str
    azure_openai_api_version: str = "2024-05-01-preview"
    azure_openai_chat_deployment: str = "gpt-4o"
    azure_openai_embedding_deployment: str = "text-embedding-3-large"

    # Azure AI Search
    azure_search_endpoint: str
    azure_search_index_name: str = "doc-qa-index"

    # Azure AI Content Safety
    azure_content_safety_endpoint: str

    # Azure Key Vault
    azure_keyvault_url: str = ""

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Retrieval
    top_k_results: int = 5

    # Generation
    max_tokens_response: int = 800

    # Safety
    content_safety_threshold: int = 2  # 0=safe, 2=low, 4=medium, 6=high

    # Logging
    log_level: str = "INFO"


settings = Settings()