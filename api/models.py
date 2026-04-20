from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, description="The user's question.")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve.")

    model_config = {"json_schema_extra": {"example": {"question": "How do I reset my password?", "top_k": 5}}}


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: int


class HealthResponse(BaseModel):
    status: str