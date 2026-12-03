from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PIPELINE_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"


class IngestDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1, max_length=512)
    tenant_id: str = Field(default="default", min_length=1, max_length=256)
    text: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    pipeline: str | None = Field(default=None, pattern=PIPELINE_PATTERN)


class IngestResult(BaseModel):
    document_id: str
    tenant_id: str
    chunks_upserted: int
    pipeline: str | None = None


class DocumentLoaderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directory: Path
    tenant_id: str = Field(default="default", min_length=1, max_length=256)
    recursive: bool = True
    include_extensions: list[str] | None = None
    exclude_extensions: list[str] = Field(default_factory=list)
    model: str | None = Field(default=None, min_length=1, max_length=256)
    pipeline: str | None = Field(default=None, pattern=PIPELINE_PATTERN)


class OllamaModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, max_length=256)

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        value = value.strip()
        if not value or any(character in value for character in "\r\n"):
            raise ValueError("Model name must not be blank or contain line breaks")
        return value


class OllamaCopyModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1, max_length=256)
    destination: str = Field(min_length=1, max_length=256)

    @field_validator("source", "destination")
    @classmethod
    def validate_model_names(cls, value: str) -> str:
        value = value.strip()
        if not value or any(character in value for character in "\r\n"):
            raise ValueError("Model names must not be blank or contain line breaks")
        return value


class OllamaContextVariantRequest(OllamaModelRequest):
    context_size: int = Field(gt=0)
    name: str | None = Field(default=None, min_length=1, max_length=256)

    @field_validator("name")
    @classmethod
    def validate_variant_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value or any(character in value for character in "\r\n"):
            raise ValueError("Variant name must not be blank or contain line breaks")
        return value


class RetrievalEvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=8000)
    expected_document_ids: list[str] = Field(min_length=1, max_length=50)
    expected_answer: str | None = Field(default=None, max_length=8000)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query must not be blank")
        return value

    @field_validator("expected_document_ids")
    @classmethod
    def validate_expected_document_ids(cls, values: list[str]) -> list[str]:
        normalized = [value.strip() for value in values]
        if any(not value for value in normalized):
            raise ValueError("Expected document IDs must not be blank")
        return list(dict.fromkeys(normalized))

    @field_validator("expected_answer")
    @classmethod
    def validate_expected_answer(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Expected answer must not be blank")
        return value


class RequestOverrides(BaseModel):
    temperature: float | None = Field(default=None, ge=0.0, le=2.0, strict=True)
    retrieval_num_candidates: int | None = Field(default=None, ge=1, strict=True)
    retrieval_min_score: float | None = Field(default=None, ge=0.0, le=1.0, strict=True)


class RetrievalEvaluationRequest(RequestOverrides):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(default="default", min_length=1, max_length=256)
    cases: list[RetrievalEvaluationCase] = Field(min_length=1, max_length=100)
    top_k: int = Field(default=5, ge=1, le=50)
    rerank_enabled: bool | None = None
    hybrid_enabled: bool | None = None
    answer_quality: bool = False
    pipeline: str | None = Field(default=None, pattern=PIPELINE_PATTERN)

    @model_validator(mode="after")
    def validate_answer_quality(self) -> "RetrievalEvaluationRequest":
        if self.answer_quality and any(case.expected_answer is None for case in self.cases):
            raise ValueError("Each case needs an expected_answer for answer-quality evaluation")
        return self
