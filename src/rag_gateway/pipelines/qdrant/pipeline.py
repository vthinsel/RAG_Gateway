import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any, TypeVar

import httpx
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from rag_gateway.chunking import chunk_policy
from rag_gateway.config import PipelineDefinition, Settings
from rag_gateway.observability import current_request_id, processing_stage
from rag_gateway.pipelines.base import (
    Capabilities,
    ChunkRecord,
    ComponentInfo,
    Embedder,
    PipelineBackendError,
    PipelineInfo,
    RagPipeline,
    Reranker,
)
from rag_gateway.pipelines.qdrant.sparse import Bm25SparseEncoder
from rag_gateway.telemetry import annotate_model_span, persist_model_usage, usage_tenant

logger = logging.getLogger("uvicorn.error")

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"
_POINT_NAMESPACE = uuid.UUID("6f0c1d2e-7a4b-5c3d-9e8f-0a1b2c3d4e5f")
_FACET_LIMIT = 1_000_000
_PAGE = 256
_BACKEND_ERRORS = (UnexpectedResponse, ResponseHandlingException, httpx.HTTPError, OSError)

_Result = TypeVar("_Result")


def point_id(tenant_id: str, document_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{tenant_id}\0{document_id}\0{chunk_index}"))


def _match(key: str, value: Any) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _parse_time(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return value
    return value


class QdrantPipeline(RagPipeline):
    """Qdrant dense + BM25 sparse retrieval with Ollama (or any) embeddings.

    One collection per pipeline; tenants share it through an ``is_tenant`` payload
    index and every query is filtered on ``tenant_id``.
    """

    def __init__(
        self,
        pipeline_id: str,
        definition: PipelineDefinition,
        settings: Settings,
        client: AsyncQdrantClient,
        embedder: Embedder,
        *,
        reranker: Reranker | None = None,
    ) -> None:
        self.id = pipeline_id
        self.settings = settings
        self.client = client
        self.embedder = embedder
        self.reranker = reranker
        self.collection = definition.qdrant_collection or settings.qdrant_collection
        self.embedding_model = definition.embedding_model or settings.ollama_embedding_model
        self.dimensions = definition.embedding_dimensions or settings.ollama_embedding_dimensions
        self.min_score = (
            definition.retrieval_min_score
            if definition.retrieval_min_score is not None
            else settings.qdrant_retrieval_min_score
        )
        self.sparse = Bm25SparseEncoder()
        self._ready = False
        self._ready_lock = asyncio.Lock()
        info = self.describe(pipeline_id, definition, settings)
        if (reranker is not None) != info.capabilities.rerank:
            info = replace(
                info,
                capabilities=replace(info.capabilities, rerank=reranker is not None),
                reranker=ComponentInfo(
                    provider="ollama", model=reranker.model,
                    endpoint=httpx.URL(settings.ollama_rerank_api_base_url).host,
                ) if reranker else None,
            )
        self.info = info

    @staticmethod
    def describe(pipeline_id: str, definition: PipelineDefinition, settings: Settings) -> PipelineInfo:
        url = definition.qdrant_url or settings.qdrant_url
        rerank_model = definition.rerank_model or settings.qdrant_rerank_model
        return PipelineInfo(
            id=pipeline_id,
            type="qdrant",
            label=definition.label or "Qdrant + Ollama embeddings",
            embedding=ComponentInfo(
                provider="ollama",
                model=definition.embedding_model or settings.ollama_embedding_model,
                endpoint=httpx.URL(settings.ollama_embedding_api_base_url).host,
                dimensions=definition.embedding_dimensions or settings.ollama_embedding_dimensions,
            ),
            vector_store=ComponentInfo(
                provider="qdrant",
                name=definition.qdrant_collection or settings.qdrant_collection,
                endpoint=httpx.URL(url).host if url and url != ":memory:" else url,
            ),
            capabilities=Capabilities(hybrid=True, rerank=bool(rerank_model), score_kind="cosine"),
            reranker=ComponentInfo(
                provider="ollama", model=rerank_model,
                endpoint=httpx.URL(settings.ollama_rerank_api_base_url).host,
            ) if rerank_model else None,
            lexical=ComponentInfo(provider="qdrant_bm25", name=SPARSE_VECTOR),
            default_min_score=(
                definition.retrieval_min_score
                if definition.retrieval_min_score is not None
                else settings.qdrant_retrieval_min_score
            ),
        )

    async def _call(self, awaitable: Awaitable[_Result]) -> _Result:
        try:
            return await awaitable
        except _BACKEND_ERRORS as error:
            raise PipelineBackendError(str(error) or type(error).__name__) from error

    def _tenant_filter(self, tenant_id: str, *conditions: models.Condition) -> models.Filter:
        return models.Filter(must=[_match("tenant_id", tenant_id), *conditions])

    async def ensure_collection(self) -> None:
        if self._ready:
            return
        async with self._ready_lock:
            if self._ready:
                return
            exists = await self._call(self.client.collection_exists(self.collection))
            if not exists:
                if not self.settings.qdrant_auto_create:
                    raise PipelineBackendError(
                        f"Qdrant collection {self.collection!r} does not exist and QDRANT_AUTO_CREATE is false"
                    )
                await self._create_collection()
            else:
                await self._check_dimensions()
            self._ready = True

    async def _create_collection(self) -> None:
        try:
            await self._call(self.client.create_collection(
                self.collection,
                vectors_config={
                    DENSE_VECTOR: models.VectorParams(size=self.dimensions, distance=models.Distance.COSINE),
                },
                sparse_vectors_config={
                    SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF),
                },
            ))
        except PipelineBackendError:
            # Another worker may have created it concurrently.
            if not await self._call(self.client.collection_exists(self.collection)):
                raise
        indexes: list[tuple[str, Any]] = [
            ("tenant_id", models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True)),
            ("document_id", models.PayloadSchemaType.KEYWORD),
            ("embedding_model", models.PayloadSchemaType.KEYWORD),
            ("chunk_index", models.PayloadSchemaType.INTEGER),
        ]
        for field_name, schema in indexes:
            await self._call(self.client.create_payload_index(
                self.collection, field_name=field_name, field_schema=schema,
            ))

    async def _collection_dimensions(self) -> int | None:
        description = await self._call(self.client.get_collection(self.collection))
        vectors = description.config.params.vectors
        if isinstance(vectors, dict) and DENSE_VECTOR in vectors:
            return vectors[DENSE_VECTOR].size
        return None

    async def _check_dimensions(self) -> None:
        size = await self._collection_dimensions()
        if size != self.dimensions:
            raise PipelineBackendError(
                f"Qdrant collection {self.collection!r} has dense vector size {size}; "
                f"pipeline {self.id!r} expects {self.dimensions}"
            )

    async def index_document(
        self,
        tenant_id: str,
        document_id: str,
        chunks: list[str],
        metadata: dict[str, Any],
        source_file_sha256: str | None = None,
    ) -> int:
        await self.ensure_collection()
        with usage_tenant(tenant_id):
            embeddings = await self.embedder.embed(chunks, input_type="document")
        if len(embeddings) != len(chunks):
            raise ValueError("Each chunk must have exactly one embedding")
        now = datetime.now(UTC).isoformat()
        policy = chunk_policy(self.settings.chunk_size, self.settings.chunk_overlap)
        points = []
        for index, (text, embedding) in enumerate(zip(chunks, embeddings, strict=True)):
            indices, values = self.sparse.encode_document(text)
            points.append(models.PointStruct(
                id=point_id(tenant_id, document_id, index),
                vector={
                    DENSE_VECTOR: embedding,
                    SPARSE_VECTOR: models.SparseVector(indices=indices, values=values),
                },
                payload={
                    "tenant_id": tenant_id,
                    "document_id": document_id,
                    "chunk_index": index,
                    "text": text,
                    "metadata": metadata,
                    "embedding_model": self.embedding_model,
                    "embedding_dim": self.dimensions,
                    "chunk_policy": policy,
                    "content_sha256": sha256(text.encode()).hexdigest(),
                    "source_file_sha256": source_file_sha256,
                    "updated_at": now,
                },
            ))
        for start in range(0, len(points), _PAGE):
            await self._call(self.client.upsert(
                self.collection, points=points[start:start + _PAGE], wait=True,
            ))
        await self._call(self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=self._tenant_filter(
                tenant_id,
                _match("document_id", document_id),
                models.FieldCondition(key="chunk_index", range=models.Range(gte=len(chunks))),
            )),
            wait=True,
        ))
        return len(points)

    async def document_is_current(
        self, tenant_id: str, document_id: str, source_file_sha256: str, parser_model: str,
    ) -> bool:
        await self.ensure_collection()
        points = await self._call(self.client.retrieve(
            self.collection, ids=[point_id(tenant_id, document_id, 0)], with_payload=True,
        ))
        if not points:
            return False
        payload = points[0].payload or {}
        return (
            payload.get("tenant_id") == tenant_id
            and payload.get("source_file_sha256") == source_file_sha256
            and payload.get("embedding_model") == self.embedding_model
            and payload.get("embedding_dim") == self.dimensions
            and payload.get("chunk_policy")
            == chunk_policy(self.settings.chunk_size, self.settings.chunk_overlap)
            and (payload.get("metadata") or {}).get("parser_model") == parser_model
        )

    @staticmethod
    def _result(point: models.ScoredPoint) -> dict[str, Any]:
        payload = point.payload or {}
        return {
            "document_id": payload.get("document_id"),
            "chunk_index": payload.get("chunk_index"),
            "text": payload.get("text", ""),
            "metadata": payload.get("metadata") or {},
            "score": point.score,
        }

    async def _dense(
        self, query_filter: models.Filter, vector: list[float], limit: int, min_score: float,
        num_candidates: int,
    ) -> list[models.ScoredPoint]:
        response = await self._call(self.client.query_points(
            self.collection,
            query=vector,
            using=DENSE_VECTOR,
            query_filter=query_filter,
            limit=limit,
            score_threshold=min_score,
            with_payload=True,
            search_params=models.SearchParams(hnsw_ef=max(num_candidates, limit)),
        ))
        return response.points

    async def _lexical(self, query_filter: models.Filter, query: str, limit: int) -> list[models.ScoredPoint]:
        indices, values = self.sparse.encode_query(query)
        if not indices:
            return []
        response = await self._call(self.client.query_points(
            self.collection,
            query=models.SparseVector(indices=indices, values=values),
            using=SPARSE_VECTOR,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        ))
        return response.points

    async def _rerank(
        self, tenant_id: str, query: str, results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        assert self.reranker is not None
        with processing_stage("rerank"):
            annotate_model_span("ollama", "rerank", self.reranker.model)
            outcome = "error"
            try:
                scores = await self.reranker.rerank(query, [result["text"] for result in results])
                outcome = "success"
            finally:
                await persist_model_usage(
                    "ollama", "rerank", self.reranker.model, None, outcome, tenant_id=tenant_id,
                )
        for result, score in zip(results, scores, strict=True):
            result["rerank_score"] = score
        return sorted(results, key=lambda item: item["rerank_score"], reverse=True)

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
        rerank, hybrid = self.resolve_options(
            rerank_enabled, hybrid_enabled,
            self.settings.retrieval_rerank_enabled, self.settings.retrieval_hybrid_enabled,
        )
        await self.ensure_collection()
        min_score = self.min_score if retrieval_min_score is None else retrieval_min_score
        num_candidates = (
            self.settings.retrieval_num_candidates
            if retrieval_num_candidates is None else retrieval_num_candidates
        )
        rerank_limit = max(self.settings.retrieval_rerank_candidates, top_k)
        hybrid_limit = max(self.settings.retrieval_hybrid_candidates, top_k)
        with usage_tenant(tenant_id), processing_stage("embedding"):
            vector = (await self.embedder.embed([query], input_type="query"))[0]
        query_filter = self._tenant_filter(tenant_id, _match("embedding_model", self.embedding_model))

        if hybrid:
            with processing_stage("qdrant_hybrid"):
                dense, lexical = await asyncio.gather(
                    self._dense(query_filter, vector, hybrid_limit, min_score, num_candidates),
                    self._lexical(query_filter, query, hybrid_limit),
                )
            fused: dict[Any, dict[str, Any]] = {}
            for points, score_field in ((dense, "vector_score"), (lexical, "lexical_score")):
                for rank, point in enumerate(points, start=1):
                    result = fused.get(point.id)
                    if result is None:
                        result = self._result(point)
                        result["score"] = 0.0
                        fused[point.id] = result
                    result[score_field] = point.score
                    result["score"] += 1 / (60 + rank)
            results = sorted(fused.values(), key=lambda item: item["score"], reverse=True)
            if rerank and results:
                results = await self._rerank(tenant_id, query, results[:rerank_limit])
            return results[:top_k]

        with processing_stage("qdrant_vector"):
            points = await self._dense(
                query_filter, vector, rerank_limit if rerank else top_k, min_score, num_candidates,
            )
        results = [self._result(point) for point in points]
        if not results:
            logger.warning(
                "Qdrant retrieval found no candidates above min_score: tenant_id=%s collection=%s "
                "min_score=%.4f request_id=%s",
                tenant_id, self.collection, min_score, current_request_id() or "-",
            )
        if rerank and results:
            results = await self._rerank(tenant_id, query, results)
        return results[:top_k]

    async def _delete(self, query_filter: models.Filter) -> int:
        await self.ensure_collection()
        count = await self._call(self.client.count(self.collection, count_filter=query_filter, exact=True))
        if count.count:
            await self._call(self.client.delete(
                self.collection, points_selector=models.FilterSelector(filter=query_filter), wait=True,
            ))
        return count.count

    async def delete_document(self, tenant_id: str, document_id: str) -> int:
        return await self._delete(self._tenant_filter(tenant_id, _match("document_id", document_id)))

    async def _document_counts(self, tenant_id: str) -> dict[str, int]:
        response = await self._call(self.client.facet(
            self.collection, key="document_id", facet_filter=self._tenant_filter(tenant_id),
            limit=_FACET_LIMIT, exact=True,
        ))
        return {str(hit.value): hit.count for hit in response.hits}

    async def delete_missing_folder_documents(
        self, tenant_id: str, folder_root: str, present_document_ids: Sequence[str],
    ) -> int:
        await self.ensure_collection()
        prefix = f"{folder_root}/"
        present = set(present_document_ids)
        missing = [
            document_id for document_id in await self._document_counts(tenant_id)
            if document_id.startswith(prefix) and document_id not in present
        ]
        if not missing:
            return 0
        return await self._delete(self._tenant_filter(
            tenant_id, models.FieldCondition(key="document_id", match=models.MatchAny(any=missing)),
        ))

    async def delete_tenant(self, tenant_id: str) -> int:
        return await self._delete(self._tenant_filter(tenant_id))

    async def list_tenant_statistics(
        self, tenant_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        await self.ensure_collection()
        facet_filter = None
        if tenant_ids is not None:
            if not tenant_ids:
                return []
            facet_filter = models.Filter(must=[
                models.FieldCondition(key="tenant_id", match=models.MatchAny(any=tenant_ids)),
            ])
        response = await self._call(self.client.facet(
            self.collection, key="tenant_id", facet_filter=facet_filter, limit=_FACET_LIMIT, exact=True,
        ))
        statistics = []
        for hit in sorted(response.hits, key=lambda item: str(item.value)):
            tenant_id = str(hit.value)
            documents = await self._document_counts(tenant_id)
            statistics.append({"tenant_id": tenant_id, "documents": len(documents), "chunks": hit.count})
        return statistics

    async def list_documents(self, tenant_id: str) -> list[dict[str, Any]]:
        await self.ensure_collection()
        counts = await self._document_counts(tenant_id)
        firsts: dict[str, dict[str, Any]] = {}
        offset: Any = None
        while True:
            points, offset = await self._call(self.client.scroll(
                self.collection,
                scroll_filter=self._tenant_filter(tenant_id, _match("chunk_index", 0)),
                limit=_PAGE, offset=offset, with_payload=["document_id", "metadata.source", "updated_at"],
                with_vectors=False,
            ))
            for point in points:
                payload = point.payload or {}
                firsts[str(payload.get("document_id"))] = payload
            if offset is None:
                break
        documents = []
        for document_id in sorted(counts):
            payload = firsts.get(document_id, {})
            documents.append({
                "document_id": document_id,
                "source": (payload.get("metadata") or {}).get("source"),
                "chunks": counts[document_id],
                "updated_at": _parse_time(payload.get("updated_at")),
            })
        return documents

    async def iter_chunks(self, tenant_id: str) -> AsyncIterator[ChunkRecord]:
        await self.ensure_collection()
        offset: Any = None
        while True:
            points, offset = await self._call(self.client.scroll(
                self.collection, scroll_filter=self._tenant_filter(tenant_id),
                limit=_PAGE, offset=offset, with_payload=True, with_vectors=False,
            ))
            for point in sorted(
                points,
                key=lambda item: ((item.payload or {}).get("document_id", ""), (item.payload or {}).get("chunk_index", 0)),
            ):
                payload = point.payload or {}
                yield ChunkRecord(
                    tenant_id=tenant_id,
                    document_id=payload["document_id"],
                    chunk_index=payload["chunk_index"],
                    text=payload.get("text", ""),
                    metadata=payload.get("metadata") or {},
                    source_file_sha256=payload.get("source_file_sha256"),
                )
            if offset is None:
                return

    async def health(self) -> dict[str, Any]:
        try:
            exists = await self._call(self.client.collection_exists(self.collection))
            if not exists:
                if self.settings.qdrant_auto_create:
                    return {"status": "ready", "collection": "created_on_first_write"}
                return {"status": "unavailable", "collection": "missing"}
            size = await self._collection_dimensions()
        except PipelineBackendError as error:
            return {"status": "unavailable", "error": type(error.__cause__ or error).__name__}
        if size != self.dimensions:
            return {
                "status": "unavailable", "collection": "dimension_mismatch",
                "collection_dimensions": size, "expected_dimensions": self.dimensions,
            }
        return {"status": "ready", "collection": "ready"}
