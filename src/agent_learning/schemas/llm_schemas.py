from pydantic import BaseModel


class LLMResult(BaseModel):
    success: bool
    text: str | None = None
    error: str | None = None
    raw_response: dict | None = None


class LLMJsonResult(BaseModel):
    success: bool
    data: dict | None = None
    text: str | None = None
    error: str | None = None
    raw_response: dict | None = None