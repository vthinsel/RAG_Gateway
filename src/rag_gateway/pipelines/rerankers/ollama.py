import asyncio
import math
import random
from typing import Any

import httpx

from rag_gateway.pipelines.base import PipelineBackendError
from rag_gateway.telemetry import trace_headers

_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class OllamaReranker:
    """Reranks with an Ollama-hosted reranker model such as Qwen3-Reranker.

    Ollama has no rerank endpoint, so each (query, document) pair is scored through
    ``POST /api/generate`` with one generated token: the relevance score is
    P("yes") / (P("yes") + P("no")) taken from the returned token logprobs.
    Requires an Ollama release with logprobs support (0.12.11 or later).
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        model: str,
        *,
        concurrency: int = 4,
        instruction: str = _DEFAULT_INSTRUCTION,
        attempts: int = 3,
    ) -> None:
        self.client = client
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.model = model
        self.concurrency = concurrency
        self.instruction = instruction
        self.attempts = attempts

    def _prompt(self, query: str, text: str) -> str:
        return f"{_PREFIX}<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {text}{_SUFFIX}"

    async def rerank(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        semaphore = asyncio.Semaphore(self.concurrency)

        async def score(text: str) -> float:
            async with semaphore:
                return await self._score(query, text)

        return list(await asyncio.gather(*(score(text) for text in texts)))

    async def _score(self, query: str, text: str) -> float:
        payload = {
            "model": self.model,
            "prompt": self._prompt(query, text),
            "raw": True,
            "stream": False,
            "logprobs": True,
            "top_logprobs": 20,
            "options": {"temperature": 0, "num_predict": 1},
        }
        for attempt in range(self.attempts):
            try:
                response = await self.client.post(
                    f"{self.base_url}/api/generate", json=payload, headers=trace_headers(),
                )
            except httpx.TransportError as error:
                if attempt == self.attempts - 1:
                    raise PipelineBackendError(f"Ollama reranker unreachable: {error}") from error
            else:
                if response.is_success:
                    return self._relevance(response.json())
                if response.status_code not in _RETRYABLE_STATUS_CODES or attempt == self.attempts - 1:
                    raise PipelineBackendError(
                        f"Ollama reranker {self.model!r} returned HTTP {response.status_code}: "
                        f"{response.text[:200]}"
                    )
            await asyncio.sleep(min(2**attempt, 10) + random.uniform(0, 0.25))
        raise PipelineBackendError("Ollama rerank retry loop ended unexpectedly")

    def _relevance(self, result: Any) -> float:
        logprobs = result.get("logprobs") if isinstance(result, dict) else None
        if not isinstance(logprobs, list) or not logprobs or not isinstance(logprobs[0], dict):
            raise PipelineBackendError(
                "Ollama returned no token logprobs; reranking requires Ollama 0.12.11 or later"
            )
        first = logprobs[0]
        candidates = [first, *(first.get("top_logprobs") or [])]
        best: dict[str, float] = {}
        for candidate in candidates:
            token = str(candidate.get("token", "")).strip().lower()
            logprob = candidate.get("logprob")
            if token in {"yes", "no"} and isinstance(logprob, int | float) and math.isfinite(logprob):
                best[token] = max(best.get(token, -math.inf), float(logprob))
        if not best:
            raise PipelineBackendError(
                f"Ollama reranker {self.model!r} returned no usable yes/no token logprobs. "
                "Check the model, raw prompt format and /api/generate response."
            )
        peak = max(best.values())
        yes = math.exp(best.get("yes", -math.inf) - peak)
        no = math.exp(best.get("no", -math.inf) - peak)
        return yes / (yes + no)
