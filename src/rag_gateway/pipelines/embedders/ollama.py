import asyncio
import random
from typing import Any

import httpx

from rag_gateway.pipelines.base import PipelineBackendError
from rag_gateway.pipelines.embedders.voyage import _token_batches
from rag_gateway.telemetry import persist_model_usage, telemetry_span, trace_headers

_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class OllamaEmbedder:
    """Embeddings from a local Ollama model through ``POST /api/embed``.

    Ollama has no query/document input type, so asymmetric models (nomic, e5,
    qwen3-embedding, ...) are supported through configurable text prefixes.
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        model: str,
        dimensions: int,
        *,
        batch_size: int = 64,
        query_prefix: str = "",
        document_prefix: str = "",
        attempts: int = 4,
    ) -> None:
        self.client = client
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.attempts = attempts

    async def embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        if not texts:
            return []
        prefix = self.query_prefix if input_type == "query" else self.document_prefix
        inputs = [prefix + text for text in texts] if prefix else list(texts)
        vectors: list[list[float]] = []
        for batch in _token_batches(inputs, max_items=self.batch_size):
            batch_vectors = await self._embed_batch(batch, input_type)
            if len(batch_vectors) != len(batch):
                raise PipelineBackendError(
                    "Ollama returned a different number of embeddings than inputs"
                )
            if any(len(vector) != self.dimensions for vector in batch_vectors):
                raise PipelineBackendError(
                    f"Ollama model {self.model!r} returned {len(batch_vectors[0])} dimensions; "
                    f"the pipeline expects {self.dimensions} (OLLAMA_EMBEDDING_DIMENSIONS)"
                )
            vectors.extend(batch_vectors)
        return vectors

    async def _embed_batch(self, batch: list[str], input_type: str) -> list[list[float]]:
        with telemetry_span("embedding.batch") as span:
            span.set_attributes({
                "gen_ai.system": "ollama",
                "gen_ai.request.model": self.model,
                "rag.embedding.input_type": input_type,
                "rag.embedding.batch_size": len(batch),
            })
            payload = {"model": self.model, "input": batch, "truncate": True}
            for attempt in range(self.attempts):
                usage: Any = None
                outcome = "error"
                try:
                    try:
                        response = await self.client.post(
                            f"{self.base_url}/api/embed", json=payload, headers=trace_headers(),
                        )
                    except httpx.TransportError:
                        if attempt == self.attempts - 1:
                            raise
                        await asyncio.sleep(min(2**attempt, 10) + random.uniform(0, 0.25))
                        continue
                    if response.is_success:
                        result = response.json()
                        embeddings = result.get("embeddings") if isinstance(result, dict) else None
                        if not isinstance(embeddings, list):
                            raise PipelineBackendError("Ollama returned an unexpected embedding response")
                        tokens = result.get("prompt_eval_count")
                        if type(tokens) is int:
                            usage = {"total_tokens": tokens}
                        outcome = "success"
                        return embeddings
                finally:
                    await persist_model_usage("ollama", "embedding", self.model, usage, outcome)
                if response.status_code not in _RETRYABLE_STATUS_CODES or attempt == self.attempts - 1:
                    response.raise_for_status()
                await asyncio.sleep(min(2**attempt, 10) + random.uniform(0, 0.25))
        raise PipelineBackendError("Ollama embedding retry loop ended unexpectedly")
