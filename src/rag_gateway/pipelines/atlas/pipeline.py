from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any, TypeVar
from urllib.parse import urlsplit

from pymongo.errors import PyMongoError
from starlette.concurrency import run_in_threadpool

from rag_gateway.config import PipelineDefinition, Settings
from rag_gateway.observability import processing_stage
from rag_gateway.pipelines.base import (
    Capabilities,
    ChunkRecord,
    ComponentInfo,
    Embedder,
    PipelineBackendError,
    PipelineInfo,
    RagPipeline,
)
from rag_gateway.telemetry import usage_tenant

_Result = TypeVar("_Result")


def _host(endpoint: str) -> str:
    return urlsplit(endpoint if "://" in endpoint else f"https://{endpoint}").hostname or ""


class AtlasPipeline(RagPipeline):
    """MongoDB Atlas Vector Search + Atlas Search + native rerank, with Voyage AI embeddings."""

    def __init__(
        self,
        pipeline_id: str,
        definition: PipelineDefinition,
        settings: Settings,
        store: Any,
        embedder: Embedder,
    ) -> None:
        self.id = pipeline_id
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.info = self.describe(pipeline_id, definition, settings)

    @staticmethod
    def describe(pipeline_id: str, definition: PipelineDefinition, settings: Settings) -> PipelineInfo:
        return PipelineInfo(
            id=pipeline_id,
            type="atlas",
            label=definition.label or "MongoDB Atlas + Voyage AI",
            embedding=ComponentInfo(
                provider="voyage",
                model=settings.voyage_embedding_model,
                endpoint=_host(settings.mongodb_api_model_endpoint),
                dimensions=settings.embedding_dimensions,
            ),
            vector_store=ComponentInfo(
                provider="mongodb_atlas",
                name=f"{settings.mongodb_database}.{settings.mongodb_collection}",
            ),
            capabilities=Capabilities(hybrid=True, rerank=True, score_kind="cosine01"),
            reranker=ComponentInfo(provider="atlas_native", model=settings.retrieval_rerank_model),
            lexical=ComponentInfo(provider="atlas_search", name=settings.atlas_search_index),
            default_min_score=settings.retrieval_min_score,
            extra={"vector_index": settings.atlas_vector_index},
        )

    async def _call(self, function: Callable[..., _Result], *args: Any, **kwargs: Any) -> _Result:
        try:
            return await run_in_threadpool(function, *args, **kwargs)
        except PyMongoError as error:
            raise PipelineBackendError(str(error) or type(error).__name__) from error

    async def index_document(
        self,
        tenant_id: str,
        document_id: str,
        chunks: list[str],
        metadata: dict[str, Any],
        source_file_sha256: str | None = None,
    ) -> int:
        with usage_tenant(tenant_id):
            embeddings = await self.embedder.embed(chunks, input_type="document")
        arguments: list[Any] = [tenant_id, document_id, chunks, embeddings, metadata]
        if source_file_sha256 is not None:
            arguments.append(source_file_sha256)
        return await self._call(self.store.replace_document, *arguments)

    async def document_is_current(
        self, tenant_id: str, document_id: str, source_file_sha256: str, parser_model: str,
    ) -> bool:
        current_check = getattr(self.store, "document_is_current", None)
        if not callable(current_check):
            return False
        return await self._call(current_check, tenant_id, document_id, source_file_sha256, parser_model)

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
    ) -> list[dict[str, Any]]:
        with usage_tenant(tenant_id), processing_stage("embedding"):
            query_vector = (await self.embedder.embed([query], input_type="query"))[0]
        options = {
            key: value
            for key, value in (
                ("rerank_enabled", rerank_enabled),
                ("hybrid_enabled", hybrid_enabled),
                ("retrieval_num_candidates", retrieval_num_candidates),
                ("retrieval_min_score", retrieval_min_score),
            )
            if value is not None
        }
        return await self._call(self.store.search, tenant_id, query_vector, top_k, query=query, **options)

    async def delete_document(self, tenant_id: str, document_id: str) -> int:
        return await self._call(self.store.delete_document, tenant_id, document_id)

    async def delete_missing_folder_documents(
        self, tenant_id: str, folder_root: str, present_document_ids: Sequence[str],
    ) -> int:
        return await self._call(
            self.store.delete_missing_folder_documents, tenant_id, folder_root, present_document_ids,
        )

    async def delete_tenant(self, tenant_id: str) -> int:
        return await self._call(self.store.delete_tenant, tenant_id)

    async def list_tenant_statistics(
        self, tenant_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        return await self._call(self.store.list_tenant_statistics, tenant_ids)

    async def list_documents(self, tenant_id: str) -> list[dict[str, Any]]:
        return await self._call(self.store.list_documents, tenant_id)

    async def iter_chunks(self, tenant_id: str) -> AsyncIterator[ChunkRecord]:
        after: tuple[str, int] | None = None
        while True:
            batch = await self._call(self.store.fetch_chunk_batch, tenant_id, after, 256)
            for chunk in batch:
                yield ChunkRecord(
                    tenant_id=tenant_id,
                    document_id=chunk["document_id"],
                    chunk_index=chunk["chunk_index"],
                    text=chunk["text"],
                    metadata=chunk.get("metadata") or {},
                    source_file_sha256=chunk.get("source_file_sha256"),
                )
            if len(batch) < 256:
                return
            after = (batch[-1]["document_id"], batch[-1]["chunk_index"])

    async def health(self) -> dict[str, Any]:
        try:
            await self._call(self.store.ping)
            vector_exists, vector_queryable = await self._call(self.store.vector_index_status)
            search_exists, search_queryable = await self._call(self.store.search_index_status)
        except PipelineBackendError as error:
            return {"status": "unavailable", "error": type(error.__cause__ or error).__name__}
        vector = "ready" if vector_queryable else "building" if vector_exists else "missing"
        search = "ready" if search_queryable else "building" if search_exists else "missing"
        status = "ready" if vector == "ready" else "unavailable" if vector == "missing" else "degraded"
        if status == "ready" and self.settings.retrieval_hybrid_enabled and search != "ready":
            status = "degraded"
        return {"status": status, "vector_index": vector, "search_index": search}
