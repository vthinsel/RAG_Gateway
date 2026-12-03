import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any

from pymongo import MongoClient, ReplaceOne

from rag_gateway.chunking import chunk_policy
from rag_gateway.config import Settings
from rag_gateway.observability import current_request_id, processing_stage
from rag_gateway.telemetry import annotate_model_span, record_model_usage

logger = logging.getLogger("uvicorn.error")
logger.setLevel(logging.INFO)


class AtlasStore:
    def __init__(self, settings: Settings) -> None:
        if not settings.mongodb_uri:
            raise RuntimeError("MONGODB_URI is not configured")
        self.settings = settings
        self.client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=10_000)
        try:
            self.collection = self.client[settings.mongodb_database][settings.mongodb_collection]
            self.collection.create_index([("tenant_id", 1), ("document_id", 1)])
        except Exception:
            self.client.close()
            raise

    def ping(self) -> bool:
        self.client.admin.command("ping")
        return True

    def vector_index_status(self) -> tuple[bool, bool]:
        indexes = list(self.collection.list_search_indexes(name=self.settings.atlas_vector_index))
        if not indexes:
            return False, False
        index = indexes[0]
        queryable = index.get("queryable")
        if not isinstance(queryable, bool):
            queryable = index.get("status") == "READY"
        return True, queryable

    def search_index_status(self) -> tuple[bool, bool]:
        indexes = list(self.collection.list_search_indexes(name=self.settings.atlas_search_index))
        if not indexes:
            return False, False
        index = indexes[0]
        queryable = index.get("queryable")
        if not isinstance(queryable, bool):
            queryable = index.get("status") == "READY"
        return True, queryable

    def list_tenant_ids(self) -> list[str]:
        tenant_ids = self.collection.distinct("tenant_id")
        return sorted(tenant_id for tenant_id in tenant_ids if isinstance(tenant_id, str))

    def list_tenant_statistics(self, tenant_ids: list[str] | None = None) -> list[dict[str, Any]]:
        tenant_filter: dict[str, Any] = {"$type": "string"}
        if tenant_ids is not None:
            tenant_filter["$in"] = tenant_ids
        match = {"tenant_id": tenant_filter}
        return list(
            self.collection.aggregate(
                [
                    {"$match": match},
                    {
                        "$group": {
                            "_id": {
                                "tenant_id": "$tenant_id",
                                "document_id": "$document_id",
                            },
                            "chunks": {"$sum": 1},
                        }
                    },
                    {
                        "$group": {
                            "_id": "$_id.tenant_id",
                            "documents": {"$sum": 1},
                            "chunks": {"$sum": "$chunks"},
                        }
                    },
                    {"$sort": {"_id": 1}},
                    {
                        "$project": {
                            "_id": 0,
                            "tenant_id": "$_id",
                            "documents": 1,
                            "chunks": 1,
                        }
                    },
                ]
            )
        )

    def list_documents(self, tenant_id: str) -> list[dict[str, Any]]:
        return list(
            self.collection.aggregate(
                [
                    {"$match": {"tenant_id": tenant_id}},
                    {
                        "$group": {
                            "_id": "$document_id",
                            "chunks": {"$sum": 1},
                            "source": {"$first": "$metadata.source"},
                            "updated_at": {"$max": "$updated_at"},
                        }
                    },
                    {"$sort": {"_id": 1}},
                    {
                        "$project": {
                            "_id": 0,
                            "document_id": "$_id",
                            "source": 1,
                            "chunks": 1,
                            "updated_at": 1,
                        }
                    },
                ]
            )
        )

    def document_is_current(
        self,
        tenant_id: str,
        document_id: str,
        source_file_sha256: str,
        parser_model: str,
    ) -> bool:
        document = self.collection.find_one(
            {
                "tenant_id": tenant_id,
                "document_id": document_id,
                "chunk_index": 0,
            },
            {
                "_id": 0,
                "source_file_sha256": 1,
                "embedding_model": 1,
                "embedding_dim": 1,
                "chunk_policy": 1,
                "metadata.parser_model": 1,
            },
        )
        if document is None:
            return False
        return (
            document.get("source_file_sha256") == source_file_sha256
            and document.get("embedding_model") == self.settings.voyage_embedding_model
            and document.get("embedding_dim") == self.settings.embedding_dimensions
            and document.get("chunk_policy")
            == chunk_policy(self.settings.chunk_size, self.settings.chunk_overlap)
            and document.get("metadata", {}).get("parser_model") == parser_model
        )

    def delete_missing_folder_documents(
        self,
        tenant_id: str,
        folder_root: str,
        present_document_ids: Sequence[str],
    ) -> int:
        prefix = f"{folder_root}/"
        present = set(present_document_ids)
        existing = self.collection.distinct("document_id", {"tenant_id": tenant_id})
        missing = [
            document_id
            for document_id in existing
            if isinstance(document_id, str)
            and document_id.startswith(prefix)
            and document_id not in present
        ]
        if not missing:
            return 0
        return self.collection.delete_many(
            {"tenant_id": tenant_id, "document_id": {"$in": missing}}
        ).deleted_count

    def delete_tenant(self, tenant_id: str) -> int:
        return self.collection.delete_many({"tenant_id": tenant_id}).deleted_count

    def close(self) -> None:
        self.client.close()

    @staticmethod
    def _chunk_id(tenant_id: str, document_id: str, chunk_index: int) -> str:
        key = f"{tenant_id}\0{document_id}\0{chunk_index}".encode()
        return sha256(key).hexdigest()

    def replace_document(
        self,
        tenant_id: str,
        document_id: str,
        chunks: list[str],
        embeddings: list[list[float]],
        metadata: dict[str, Any],
        source_file_sha256: str | None = None,
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding")
        now = datetime.now(UTC)
        operations = []
        for index, (text, embedding) in enumerate(zip(chunks, embeddings, strict=True)):
            chunk_id = self._chunk_id(tenant_id, document_id, index)
            document = {
                "_id": chunk_id,
                "tenant_id": tenant_id,
                "document_id": document_id,
                "chunk_index": index,
                "text": text,
                "metadata": metadata,
                "embedding": embedding,
                "embedding_model": self.settings.voyage_embedding_model,
                "embedding_dim": self.settings.embedding_dimensions,
                "chunk_policy": chunk_policy(self.settings.chunk_size, self.settings.chunk_overlap),
                "content_sha256": sha256(text.encode()).hexdigest(),
                "source_file_sha256": source_file_sha256,
                "updated_at": now,
            }
            operations.append(ReplaceOne({"_id": chunk_id}, document, upsert=True))
        if operations:
            self.collection.bulk_write(operations, ordered=True)
        self.collection.delete_many(
            {"tenant_id": tenant_id, "document_id": document_id, "chunk_index": {"$gte": len(chunks)}}
        )
        return len(operations)

    def delete_document(self, tenant_id: str, document_id: str) -> int:
        return self.collection.delete_many(
            {"tenant_id": tenant_id, "document_id": document_id}
        ).deleted_count

    def fetch_chunk_batch(
        self, tenant_id: str, after: tuple[str, int] | None, limit: int,
    ) -> list[dict[str, Any]]:
        query: dict[str, Any] = {"tenant_id": tenant_id}
        if after is not None:
            document_id, chunk_index = after
            query["$or"] = [
                {"document_id": {"$gt": document_id}},
                {"document_id": document_id, "chunk_index": {"$gt": chunk_index}},
            ]
        return list(
            self.collection.find(
                query,
                {
                    "_id": 0, "document_id": 1, "chunk_index": 1, "text": 1,
                    "metadata": 1, "source_file_sha256": 1,
                },
            ).sort([("document_id", 1), ("chunk_index", 1)]).limit(limit)
        )

    def search(
        self,
        tenant_id: str,
        query_vector: list[float],
        limit: int,
        query: str | None = None,
        rerank_enabled: bool | None = None,
        hybrid_enabled: bool | None = None,
        retrieval_num_candidates: int | None = None,
        retrieval_min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        if rerank_enabled is None:
            rerank_enabled = self.settings.retrieval_rerank_enabled
        if hybrid_enabled is None:
            hybrid_enabled = getattr(self.settings, "retrieval_hybrid_enabled", False)
        rerank_limit = max(self.settings.retrieval_rerank_candidates, limit)
        hybrid_limit = max(getattr(self.settings, "retrieval_hybrid_candidates", limit), limit)
        if (rerank_enabled or hybrid_enabled) and query is None:
            raise ValueError("A text query is required when reranking or hybrid search is enabled")
        num_candidates = (
            self.settings.retrieval_num_candidates
            if retrieval_num_candidates is None else retrieval_num_candidates
        )
        min_score = (
            self.settings.retrieval_min_score
            if retrieval_min_score is None else retrieval_min_score
        )
        vector_rerank_enabled = rerank_enabled and not hybrid_enabled
        if hybrid_enabled:
            vector_limit = hybrid_limit
        elif rerank_enabled:
            vector_limit = rerank_limit
        else:
            vector_limit = limit

        pipeline = [
            {
                "$vectorSearch": {
                    "index": self.settings.atlas_vector_index,
                    "path": "embedding",
                    "queryVector": query_vector,
                    "numCandidates": max(
                        num_candidates,
                        vector_limit,
                    ),
                    "limit": vector_limit,
                    "filter": {
                        "$and": [
                            {"tenant_id": {"$eq": tenant_id}},
                            {"embedding_model": {"$eq": self.settings.voyage_embedding_model}},
                        ]
                    },
                }
            },
            {
                "$project": {
                    "_id": 1,
                    "document_id": 1,
                    "chunk_index": 1,
                    "text": 1,
                    "metadata": 1,
                    "score": {"$meta": "vectorSearchScore"},
                }
            },
        ]
        if vector_rerank_enabled:
            pipeline.extend(
                [
                    {
                        "$rerank": {
                            "model": self.settings.retrieval_rerank_model,
                            "query": {"text": query},
                            "path": "text",
                            "numDocsToRerank": vector_limit,
                        }
                    },
                    {"$addFields": {"rerank_score": {"$meta": "score"}}},
                ]
            )
        with processing_stage("atlas_vector_rerank" if vector_rerank_enabled else "atlas_vector"):
            if vector_rerank_enabled:
                annotate_model_span("atlas", "rerank", self.settings.retrieval_rerank_model)
            rerank_outcome = "error"
            try:
                vector_candidates = list(self.collection.aggregate(pipeline))
                rerank_outcome = "success"
            finally:
                if vector_rerank_enabled:
                    record_model_usage(
                        "atlas", "rerank", self.settings.retrieval_rerank_model,
                        None, rerank_outcome, tenant_id=tenant_id,
                    )
        if hybrid_enabled:
            vector_candidates = [
                candidate for candidate in vector_candidates if candidate["score"] >= min_score
            ]
            lexical_pipeline = [
                {
                    "$search": {
                        "index": self.settings.atlas_search_index,
                        "compound": {
                            "must": [{"text": {"query": query, "path": "text"}}],
                            "filter": [
                                {"equals": {"path": "tenant_id", "value": tenant_id}}
                            ],
                        },
                    }
                },
                {"$limit": hybrid_limit},
                {
                    "$project": {
                        "_id": 1,
                        "document_id": 1,
                        "chunk_index": 1,
                        "text": 1,
                        "metadata": 1,
                        "score": {"$meta": "searchScore"},
                    }
                },
            ]
            with processing_stage("atlas_lexical"):
                lexical_candidates = list(self.collection.aggregate(lexical_pipeline))
            fused: dict[Any, dict[str, Any]] = {}
            for candidates, score_field in (
                (vector_candidates, "vector_score"),
                (lexical_candidates, "lexical_score"),
            ):
                for rank, candidate in enumerate(candidates, start=1):
                    candidate_id = candidate.get("_id")
                    if candidate_id is None:
                        candidate_id = (candidate.get("document_id"), candidate.get("chunk_index"))
                    result = fused.get(candidate_id)
                    if result is None:
                        result = {key: value for key, value in candidate.items() if key != "score"}
                        result["score"] = 0.0
                        fused[candidate_id] = result
                    result[score_field] = candidate.get("score")
                    result["score"] += 1 / (60 + rank)
            results = sorted(fused.values(), key=lambda item: item["score"], reverse=True)
            if rerank_enabled and results:
                # Rerank the fused pool, including lexical-only candidates, before top K.
                # $literal preserves evidence/metadata containing MongoDB expression syntax.
                rerank_pipeline = [
                    {"$documents": {"$literal": results[:rerank_limit]}},
                    {
                        "$rerank": {
                            "model": self.settings.retrieval_rerank_model,
                            "query": {"text": query},
                            "path": "text",
                            "numDocsToRerank": rerank_limit,
                        }
                    },
                    {"$addFields": {"rerank_score": {"$meta": "score"}}},
                    {"$limit": limit},
                ]
                with processing_stage("atlas_hybrid_rerank"):
                    annotate_model_span("atlas", "rerank", self.settings.retrieval_rerank_model)
                    rerank_outcome = "error"
                    try:
                        results = list(self.collection.database.aggregate(rerank_pipeline))
                        rerank_outcome = "success"
                    finally:
                        record_model_usage(
                            "atlas", "rerank", self.settings.retrieval_rerank_model,
                            None, rerank_outcome, tenant_id=tenant_id,
                        )
            for result in results:
                result.pop("_id", None)
            return results[:limit]

        candidates = vector_candidates
        matches = [
            candidate
            for candidate in candidates
            if candidate["score"] >= min_score
        ]
        if not matches:
            if candidates:
                logger.warning(
                    "Atlas retrieval found vector candidates but filtered them all: "
                    "tenant_id=%s index=%s candidates=%d best_score=%.4f min_score=%.4f "
                    "request_id=%s",
                    tenant_id,
                    self.settings.atlas_vector_index,
                    len(candidates),
                    max(candidate["score"] for candidate in candidates),
                    min_score,
                    current_request_id() or "-",
                )
            else:
                logger.warning(
                    "Atlas retrieval found no vector candidates: tenant_id=%s index=%s; "
                    "check that documents exist for this tenant and the vector index is ready "
                    "request_id=%s",
                    tenant_id,
                    self.settings.atlas_vector_index,
                    current_request_id() or "-",
                )
        for match in matches:
            match.pop("_id", None)
        return matches[:limit]
