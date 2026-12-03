from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

ScoreKind = Literal["cosine01", "cosine", "rrf", "rerank"]


class PipelineError(RuntimeError):
    """Base class for retrieval-pipeline failures surfaced to API callers."""


class PipelineBackendError(PipelineError):
    """The vector store or one of its model services failed."""


class PipelineCapabilityError(PipelineError):
    """A request asked for a retrieval feature the selected pipeline does not support."""


class UnknownPipelineError(PipelineError):
    """The requested pipeline identifier is not configured."""


class Embedder(Protocol):
    async def embed(self, texts: list[str], input_type: str) -> list[list[float]]: ...


class Reranker(Protocol):
    model: str

    async def rerank(self, query: str, texts: list[str]) -> list[float]: ...


@dataclass(frozen=True)
class Capabilities:
    hybrid: bool
    rerank: bool
    score_kind: ScoreKind


@dataclass(frozen=True)
class ComponentInfo:
    provider: str
    model: str = ""
    endpoint: str = ""
    name: str = ""
    dimensions: int | None = None


@dataclass(frozen=True)
class PipelineInfo:
    id: str
    type: str
    label: str
    embedding: ComponentInfo
    vector_store: ComponentInfo
    capabilities: Capabilities
    reranker: ComponentInfo | None = None
    lexical: ComponentInfo | None = None
    default_min_score: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChunkRecord:
    tenant_id: str
    document_id: str
    chunk_index: int
    text: str
    metadata: dict[str, Any]
    source_file_sha256: str | None = None


class RagPipeline(ABC):
    """Indexing and retrieval for one embedding model and vector store combination.

    Every method is tenant-scoped; implementations must never return or modify
    another tenant's chunks.
    """

    id: str
    info: PipelineInfo

    @property
    def capabilities(self) -> Capabilities:
        return self.info.capabilities

    def resolve_options(
        self,
        rerank_enabled: bool | None,
        hybrid_enabled: bool | None,
        default_rerank: bool,
        default_hybrid: bool,
    ) -> tuple[bool, bool]:
        """Apply defaults, ignoring unsupported defaults but rejecting explicit requests."""
        if rerank_enabled and not self.capabilities.rerank:
            raise PipelineCapabilityError(f"Pipeline {self.id!r} does not support reranking")
        if hybrid_enabled and not self.capabilities.hybrid:
            raise PipelineCapabilityError(f"Pipeline {self.id!r} does not support hybrid search")
        rerank = default_rerank if rerank_enabled is None else rerank_enabled
        hybrid = default_hybrid if hybrid_enabled is None else hybrid_enabled
        return rerank and self.capabilities.rerank, hybrid and self.capabilities.hybrid

    @abstractmethod
    async def index_document(
        self,
        tenant_id: str,
        document_id: str,
        chunks: list[str],
        metadata: dict[str, Any],
        source_file_sha256: str | None = None,
    ) -> int: ...

    @abstractmethod
    async def document_is_current(
        self, tenant_id: str, document_id: str, source_file_sha256: str, parser_model: str,
    ) -> bool: ...

    @abstractmethod
    async def retrieve(
        self,
        tenant_id: str,
        query: str,
        top_k: int,
        *,
        rerank_enabled: bool | None = None,
        hybrid_enabled: bool | None = None,
        retrieval_num_candidates: int | None = None,
        retrieval_min_score: float | None = None,
    ) -> list[dict[str, Any]]: ...

    @abstractmethod
    async def delete_document(self, tenant_id: str, document_id: str) -> int: ...

    @abstractmethod
    async def delete_missing_folder_documents(
        self, tenant_id: str, folder_root: str, present_document_ids: Sequence[str],
    ) -> int: ...

    @abstractmethod
    async def delete_tenant(self, tenant_id: str) -> int: ...

    @abstractmethod
    async def list_tenant_statistics(
        self, tenant_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]: ...

    @abstractmethod
    async def list_documents(self, tenant_id: str) -> list[dict[str, Any]]: ...

    @abstractmethod
    def iter_chunks(self, tenant_id: str) -> AsyncIterator[ChunkRecord]: ...

    @abstractmethod
    async def health(self) -> dict[str, Any]:
        """Return ``{"status": "ready"|"degraded"|"unavailable", ...component details}``."""

    async def close(self) -> None:
        return None
