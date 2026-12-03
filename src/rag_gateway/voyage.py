"""Backward-compatible import path; the Voyage embedder now lives in the pipeline plugins."""

from rag_gateway.pipelines.embedders.voyage import VoyageEmbedder, _token_batches

__all__ = ["VoyageEmbedder", "_token_batches"]
