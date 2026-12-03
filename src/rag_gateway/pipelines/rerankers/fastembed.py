import asyncio
import threading
from typing import Any


class FastEmbedReranker:
    """Local cross-encoder reranker (ONNX, CPU) from the optional ``fastembed`` package.

    The model is downloaded and loaded on first use, then reused by the process.
    """

    def __init__(self, model: str) -> None:
        self.model = model
        self._encoder: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._encoder is None:
                try:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder
                except ImportError as error:
                    raise RuntimeError(
                        "QDRANT_RERANK_MODEL requires the optional reranker dependency: "
                        "pip install 'rag-gateway[rerank]'"
                    ) from error
                self._encoder = TextCrossEncoder(model_name=self.model)
            return self._encoder

    def _score(self, query: str, texts: list[str]) -> list[float]:
        return [float(score) for score in self._load().rerank(query, texts)]

    async def rerank(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return await asyncio.to_thread(self._score, query, texts)
