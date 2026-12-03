"""Backward-compatible import path; the Atlas store now lives in the Atlas pipeline plugin."""

from rag_gateway.pipelines.atlas.store import AtlasStore, MongoClient, ReplaceOne

__all__ = ["AtlasStore", "MongoClient", "ReplaceOne"]
