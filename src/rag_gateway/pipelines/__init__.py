"""Pluggable RAG pipelines: one embedding model + vector store combination each."""

from rag_gateway.pipelines.base import (
    Capabilities,
    ChunkRecord,
    ComponentInfo,
    PipelineBackendError,
    PipelineCapabilityError,
    PipelineError,
    PipelineInfo,
    RagPipeline,
    UnknownPipelineError,
)
from rag_gateway.pipelines.registry import PipelineRouter, describe_pipeline

__all__ = [
    "Capabilities",
    "ChunkRecord",
    "ComponentInfo",
    "PipelineBackendError",
    "PipelineCapabilityError",
    "PipelineError",
    "PipelineInfo",
    "PipelineRouter",
    "RagPipeline",
    "UnknownPipelineError",
    "describe_pipeline",
]
