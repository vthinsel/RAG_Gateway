from collections.abc import Callable
from typing import Any

import httpx

from rag_gateway.config import PipelineDefinition, Settings
from rag_gateway.pipelines.base import PipelineInfo, RagPipeline, Reranker, UnknownPipelineError

PipelineBuilder = Callable[[str, PipelineDefinition], RagPipeline]

_rerankers: dict[str, Reranker] = {}


def describe_pipeline(pipeline_id: str, definition: PipelineDefinition, settings: Settings) -> PipelineInfo:
    """Static description of a pipeline, available without connecting to its backend."""
    if definition.type == "atlas":
        from rag_gateway.pipelines.atlas.pipeline import AtlasPipeline

        return AtlasPipeline.describe(pipeline_id, definition, settings)
    from rag_gateway.pipelines.qdrant.pipeline import QdrantPipeline

    return QdrantPipeline.describe(pipeline_id, definition, settings)


def _reranker(model: str) -> Reranker:
    reranker = _rerankers.get(model)
    if reranker is None:
        from rag_gateway.pipelines.rerankers.fastembed import FastEmbedReranker

        reranker = _rerankers[model] = FastEmbedReranker(model)
    return reranker


def qdrant_client_key(definition: PipelineDefinition, settings: Settings) -> tuple[str, str]:
    return definition.qdrant_url or settings.qdrant_url, settings.qdrant_api_key


def create_qdrant_client(url: str, api_key: str, timeout: float) -> Any:
    try:
        from qdrant_client import AsyncQdrantClient
    except ImportError as error:
        raise RuntimeError(
            "Qdrant pipelines require the optional dependency: pip install 'rag-gateway[qdrant]'"
        ) from error
    if url == ":memory:":
        return AsyncQdrantClient(location=":memory:")
    return AsyncQdrantClient(url=url, api_key=api_key or None, timeout=int(timeout))


def build_qdrant_pipeline(
    pipeline_id: str,
    definition: PipelineDefinition,
    settings: Settings,
    http_client: httpx.AsyncClient,
    clients: dict[tuple[str, str], Any],
) -> RagPipeline:
    from rag_gateway.pipelines.embedders.ollama import OllamaEmbedder
    from rag_gateway.pipelines.qdrant.pipeline import QdrantPipeline

    key = qdrant_client_key(definition, settings)
    client = clients.get(key)
    if client is None:
        client = clients[key] = create_qdrant_client(*key, timeout=settings.upstream_timeout_seconds)
    embedder = OllamaEmbedder(
        http_client,
        settings.ollama_embedding_api_base_url,
        definition.embedding_model or settings.ollama_embedding_model,
        definition.embedding_dimensions or settings.ollama_embedding_dimensions,
        batch_size=settings.embedding_batch_size,
        query_prefix=(
            definition.embedding_query_prefix
            if definition.embedding_query_prefix is not None
            else settings.ollama_embedding_query_prefix
        ),
        document_prefix=(
            definition.embedding_document_prefix
            if definition.embedding_document_prefix is not None
            else settings.ollama_embedding_document_prefix
        ),
    )
    rerank_model = definition.rerank_model or settings.qdrant_rerank_model
    return QdrantPipeline(
        pipeline_id, definition, settings, client, embedder,
        reranker=_reranker(rerank_model) if rerank_model else None,
    )


class PipelineRouter:
    """Selects the pipeline for a request: explicit override, tenant binding, then default.

    Pipelines are built lazily so that, for example, a Qdrant-only request never
    needs a MongoDB connection.
    """

    def __init__(self, settings: Settings, builder: PipelineBuilder) -> None:
        self.settings = settings
        self.definitions = settings.effective_rag_pipelines
        self.default_id = settings.effective_default_rag_pipeline
        self._builder = builder
        self._pipelines: dict[str, RagPipeline] = {}

    @property
    def ids(self) -> list[str]:
        return list(self.definitions)

    def pipeline_id_for(self, tenant_id: str | None, requested: str | None = None) -> str:
        if requested:
            if requested not in self.definitions:
                raise UnknownPipelineError(
                    f"Unknown RAG pipeline {requested!r}; configured pipelines: {', '.join(self.definitions)}"
                )
            return requested
        if tenant_id is not None and tenant_id in self.settings.tenant_pipelines:
            return self.settings.tenant_pipelines[tenant_id]
        return self.default_id

    def get(self, pipeline_id: str) -> RagPipeline:
        pipeline = self._pipelines.get(pipeline_id)
        if pipeline is None:
            definition = self.definitions.get(pipeline_id)
            if definition is None:
                raise UnknownPipelineError(f"Unknown RAG pipeline {pipeline_id!r}")
            pipeline = self._pipelines[pipeline_id] = self._builder(pipeline_id, definition)
        return pipeline

    def resolve(self, tenant_id: str | None, requested: str | None = None) -> RagPipeline:
        return self.get(self.pipeline_id_for(tenant_id, requested))

    def describe(self, pipeline_id: str) -> PipelineInfo:
        built = self._pipelines.get(pipeline_id)
        if built is not None:
            return built.info
        definition = self.definitions.get(pipeline_id)
        if definition is None:
            raise UnknownPipelineError(f"Unknown RAG pipeline {pipeline_id!r}")
        return describe_pipeline(pipeline_id, definition, self.settings)

    def describe_all(self) -> list[dict[str, Any]]:
        return [
            {**self.describe(pipeline_id).as_dict(), "default": pipeline_id == self.default_id}
            for pipeline_id in self.definitions
        ]
