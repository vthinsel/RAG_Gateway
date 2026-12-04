import json
import math
import re
import sqlite3
from hashlib import sha256
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from rag_gateway.config import PipelineDefinition, Settings, get_settings
from rag_gateway.main import _qdrant_pipeline_health, app
from rag_gateway.operations import OperationsStore
from rag_gateway.pipelines.base import (
    PipelineBackendError,
    PipelineCapabilityError,
    UnknownPipelineError,
)
from rag_gateway.pipelines.embedders.ollama import OllamaEmbedder
from rag_gateway.pipelines.qdrant.pipeline import QdrantPipeline
from rag_gateway.pipelines.registry import PipelineRouter, create_qdrant_client
from rag_gateway.pipelines.rerankers.ollama import OllamaReranker

DIMENSIONS = 16


def _hash_vector(text: str) -> list[float]:
    """Deterministic bag-of-words embedding so related texts score higher."""
    vector = [0.0] * DIMENSIONS
    for word in re.findall(r"\w+", text.lower()):
        vector[int(sha256(word.encode()).hexdigest(), 16) % DIMENSIONS] += 1.0
    return vector if any(vector) else [1.0] + [0.0] * (DIMENSIONS - 1)


class HashEmbedder:
    def __init__(self) -> None:
        self.calls: list[tuple[int, str]] = []

    async def embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        self.calls.append((len(texts), input_type))
        return [_hash_vector(text) for text in texts]


def _qdrant_settings(**overrides: Any) -> Settings:
    return Settings(
        _env_file=None,
        ollama_embedding_dimensions=DIMENSIONS,
        qdrant_url=":memory:",
        retrieval_rerank_enabled=False,
        retrieval_hybrid_enabled=False,
        **overrides,
    )


@pytest.fixture
async def qdrant_pipeline() -> Any:
    settings = _qdrant_settings()
    client = create_qdrant_client(":memory:", "", timeout=5)
    pipeline = QdrantPipeline(
        "local", PipelineDefinition(type="qdrant"), settings, client, HashEmbedder(),
    )
    yield pipeline
    await client.close()


def test_settings_default_to_a_single_atlas_pipeline() -> None:
    settings = Settings(_env_file=None)

    assert list(settings.effective_rag_pipelines) == ["atlas"]
    assert settings.effective_default_rag_pipeline == "atlas"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"rag_pipelines": {"a": {"type": "atlas"}, "b": {"type": "atlas"}}}, "at most one Atlas"),
        ({"rag_pipelines": {"Bad ID": {"type": "qdrant"}}}, "identifiers"),
        ({"rag_pipelines": {"local": {"type": "qdrant"}}, "default_rag_pipeline": "atlas"}, "DEFAULT_RAG_PIPELINE"),
        ({"tenant_pipelines": {"team-a": "missing"}}, "undefined pipelines"),
        ({"rag_pipelines": {"atlas": {"type": "atlas", "qdrant_collection": "x"}}}, "remove qdrant_collection"),
    ],
)
def test_settings_reject_invalid_pipeline_configuration(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None, **overrides)


def test_router_prefers_request_then_tenant_binding_then_default_and_builds_lazily() -> None:
    settings = Settings(
        _env_file=None,
        rag_pipelines={"atlas": {"type": "atlas"}, "local": {"type": "qdrant"}},
        default_rag_pipeline="atlas",
        tenant_pipelines={"team-local": "local"},
    )
    built: list[str] = []

    def builder(pipeline_id: str, definition: PipelineDefinition) -> Any:
        built.append(pipeline_id)
        return type("Built", (), {"id": pipeline_id})()

    router = PipelineRouter(settings, builder)

    assert router.pipeline_id_for("other") == "atlas"
    assert router.pipeline_id_for("team-local") == "local"
    assert router.pipeline_id_for("team-local", "atlas") == "atlas"
    with pytest.raises(UnknownPipelineError):
        router.pipeline_id_for("other", "missing")
    assert built == []
    assert {item["id"]: item["default"] for item in router.describe_all()} == {"atlas": True, "local": False}
    assert router.resolve("team-local").id == "local"
    assert router.resolve("team-local").id == "local"
    assert built == ["local"]


async def test_ollama_embedder_applies_prefixes_batches_and_validates_dimensions() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append({"url": str(request.url), **payload})
        width = 2 if payload["input"][0].endswith("bad") else 3
        return httpx.Response(200, json={"embeddings": [[0.1] * width for _ in payload["input"]]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = OllamaEmbedder(
            client, "http://ollama:11434/v1/", "nomic-embed-text", 3,
            batch_size=2, query_prefix="search_query: ", document_prefix="search_document: ",
        )
        documents = await embedder.embed(["a", "b", "c"], input_type="document")
        query = await embedder.embed(["q"], input_type="query")
        with pytest.raises(PipelineBackendError, match="OLLAMA_EMBEDDING_DIMENSIONS"):
            await embedder.embed(["bad"], input_type="document")

    assert len(documents) == 3 and len(query) == 1
    assert {request["url"] for request in requests} == {"http://ollama:11434/api/embed"}
    assert [request["input"] for request in requests[:3]] == [
        ["search_document: a", "search_document: b"],
        ["search_document: c"],
        ["search_query: q"],
    ]


async def test_reranker_token_handling() -> None:
    async with httpx.AsyncClient() as client:
        ranker = OllamaReranker(client, "http://ollama", "test")
        token = {"token": "other", "logprob": -1.0}
        with pytest.raises(PipelineBackendError, match="no usable"):
            ranker._relevance({"logprobs": [token]})
        for label, expected in [("yes", 1.0), ("no", 0.0)]:
            first = {"token": label, "logprob": -0.1, "top_logprobs": [token]}
            assert ranker._relevance({"logprobs": [first]}) == expected
        first = {"token": "YES", "logprob": -1000, "top_logprobs": [{"token": "no", "logprob": -1000}]}
        assert ranker._relevance({"logprobs": [first]}) == 0.5


async def test_ollama_reranker_scores_from_yes_no_logprobs_and_reorders_qdrant_results() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append({"url": str(request.url), **payload})
        relevant = "noon" in payload["prompt"]
        yes, no = (-0.1, -2.5) if relevant else (-3.0, -0.05)
        return httpx.Response(200, json={"response": "yes", "logprobs": [{
            "token": "yes" if relevant else "no", "logprob": max(yes, no),
            "top_logprobs": [{"token": "yes", "logprob": yes}, {"token": " no", "logprob": no}],
        }]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        reranker = OllamaReranker(http_client, "http://ollama:11434/v1", "qwen3-reranker", concurrency=2)
        settings = _qdrant_settings()
        client = create_qdrant_client(":memory:", "", timeout=5)
        pipeline = QdrantPipeline(
            "local", PipelineDefinition(type="qdrant"), settings, client, HashEmbedder(), reranker=reranker,
        )
        try:
            await pipeline.index_document(
                "tenant-a", "doc", ["Watering schedule", "Watering happens at noon"], {},
            )
            results = await pipeline.retrieve(
                "tenant-a", "watering schedule", 2, rerank_enabled=True, retrieval_min_score=-1.0,
            )
        finally:
            await client.close()

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"response": "yes"}))
    ) as old_client:
        with pytest.raises(PipelineBackendError, match="logprobs"):
            await OllamaReranker(old_client, "http://ollama:11434", "old-ollama").rerank("q", ["t"])

    assert pipeline.info.reranker is not None and pipeline.info.reranker.provider == "ollama"
    assert [result["text"] for result in results] == ["Watering happens at noon", "Watering schedule"]
    assert results[0]["rerank_score"] == pytest.approx(1 / (1 + math.exp(-2.4)))
    assert results[1]["rerank_score"] < 0.1
    assert {request["url"] for request in requests} == {"http://ollama:11434/api/generate"}
    assert all(
        request["raw"] and request["logprobs"] and request["options"]["num_predict"] == 1
        and "<Query>: watering schedule" in request["prompt"]
        for request in requests
    )


async def test_qdrant_pipeline_isolates_tenants_and_manages_documents(qdrant_pipeline: QdrantPipeline) -> None:
    pipeline = qdrant_pipeline
    await pipeline.index_document(
        "tenant-a", "folder/greenhouse.md",
        ["The greenhouse opens at eight", "Watering happens at noon", "Closing time is six"],
        {"source": "greenhouse.md", "parser_model": "parser"},
        source_file_sha256="abc",
    )
    await pipeline.index_document("tenant-a", "folder/other.md", ["Unrelated bicycle repair notes"], {})
    await pipeline.index_document("tenant-b", "secret.md", ["The greenhouse opens at eight"], {})

    results = await pipeline.retrieve("tenant-a", "greenhouse opens", 5, retrieval_min_score=-1.0)
    assert results[0]["document_id"] == "folder/greenhouse.md"
    assert {result["document_id"] for result in results} <= {"folder/greenhouse.md", "folder/other.md"}

    hybrid = await pipeline.retrieve("tenant-a", "watering", 2, hybrid_enabled=True, retrieval_min_score=-1.0)
    assert hybrid[0]["text"] == "Watering happens at noon"
    assert "lexical_score" in hybrid[0]

    with pytest.raises(PipelineCapabilityError):
        await pipeline.retrieve("tenant-a", "greenhouse", 2, rerank_enabled=True)

    assert await pipeline.document_is_current("tenant-a", "folder/greenhouse.md", "abc", "parser")
    assert not await pipeline.document_is_current("tenant-a", "folder/greenhouse.md", "changed", "parser")

    # Re-indexing with fewer chunks removes the stale tail.
    assert await pipeline.index_document("tenant-a", "folder/greenhouse.md", ["Opens at nine"], {}) == 1
    chunks = [chunk async for chunk in pipeline.iter_chunks("tenant-a")]
    assert sorted((chunk.document_id, chunk.chunk_index) for chunk in chunks) == [
        ("folder/greenhouse.md", 0), ("folder/other.md", 0),
    ]

    statistics = {item["tenant_id"]: item for item in await pipeline.list_tenant_statistics()}
    assert statistics["tenant-a"] == {"tenant_id": "tenant-a", "documents": 2, "chunks": 2}
    assert await pipeline.list_tenant_statistics(["tenant-b"]) == [
        {"tenant_id": "tenant-b", "documents": 1, "chunks": 1}
    ]
    assert {document["document_id"] for document in await pipeline.list_documents("tenant-a")} == {
        "folder/greenhouse.md", "folder/other.md",
    }

    assert await pipeline.delete_missing_folder_documents("tenant-a", "folder", ["folder/greenhouse.md"]) == 1
    assert await pipeline.delete_document("tenant-a", "folder/greenhouse.md") == 1
    assert await pipeline.delete_tenant("tenant-b") == 1
    assert await pipeline.list_tenant_statistics() == []
    assert (await pipeline.health())["status"] == "ready"


async def test_qdrant_health_reports_dimension_mismatch(qdrant_pipeline: QdrantPipeline) -> None:
    await qdrant_pipeline.index_document("tenant-a", "doc", ["text"], {})
    other = QdrantPipeline(
        "other", PipelineDefinition(type="qdrant", embedding_dimensions=DIMENSIONS * 2),
        qdrant_pipeline.settings, qdrant_pipeline.client, HashEmbedder(),
    )

    health = await other.health()

    assert health["status"] == "unavailable"
    assert health["collection"] == "dimension_mismatch"


def test_operations_store_adds_pipeline_column_to_existing_evaluations(tmp_path: Path) -> None:
    database = tmp_path / "operations.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE retrieval_evaluations (run_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, "
            "top_k INTEGER NOT NULL, result_json TEXT NOT NULL, created_at TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO retrieval_evaluations VALUES (?, ?, ?, ?, ?)",
            ("old", "tenant-a", 5, json.dumps({"tenant_id": "tenant-a", "top_k": 5, "cases": []}),
             "2024-01-01T00:00:00+00:00"),
        )

    store = OperationsStore(database)

    assert store.list_evaluations()[0]["pipeline"] == "atlas"
    assert store.get_evaluation("old")["pipeline"] == "atlas"


@pytest.fixture
def qdrant_gateway(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    settings = _qdrant_settings(
        gateway_api_key="test-key",
        operations_db_path=tmp_path / "operations.sqlite3",
        rag_pipelines={"atlas": {"type": "atlas"}, "local": {"type": "qdrant"}},
        default_rag_pipeline="local",
        tenant_pipelines={"atlas-team": "atlas"},
    )

    async def fake_embed(self: OllamaEmbedder, texts: list[str], input_type: str) -> list[list[float]]:
        return [_hash_vector(text) for text in texts]

    monkeypatch.setattr(OllamaEmbedder, "embed", fake_embed)
    monkeypatch.setattr("rag_gateway.main.get_settings", lambda: settings)
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    with TestClient(app) as client:
        client.headers["Authorization"] = "Bearer test-key"
        yield client


def test_gateway_ingests_and_retrieves_through_the_default_qdrant_pipeline(qdrant_gateway: TestClient) -> None:
    client = qdrant_gateway

    catalog = client.get("/v1/pipelines").json()
    ingested = client.post("/v1/ingest", json={
        "document_id": "guide.md", "tenant_id": "default", "text": "The greenhouse opens at eight.",
    })
    retrieved = client.post(
        "/v1/retrieve", json={"query": "When does the greenhouse open?", "retrieval_min_score": 0},
    )
    unknown = client.post("/v1/retrieve", json={"query": "greenhouse", "pipeline": "missing"})
    unsupported = client.post("/v1/retrieve", json={"query": "greenhouse", "rerank_enabled": True})
    documents = client.get("/v1/chunks/documents", params={"tenant_id": "default"})

    assert catalog["default"] == "local"
    assert catalog["tenant_bindings"] == {"atlas-team": "atlas"}
    local = next(item for item in catalog["pipelines"] if item["id"] == "local")
    assert local["vector_store"]["provider"] == "qdrant"
    assert local["capabilities"]["rerank"] is False
    assert ingested.status_code == 200
    assert ingested.json()["pipeline"] == "local"
    assert retrieved.status_code == 200
    assert retrieved.json()["pipeline"] == "local"
    assert retrieved.json()["data"][0]["document_id"] == "guide.md"
    assert unknown.status_code == 422
    assert unsupported.status_code == 422
    assert documents.json()["pipeline"] == "local"
    assert [item["document_id"] for item in documents.json()["documents"]] == ["guide.md"]


def test_status_reports_pipelines_and_compare_warns_on_pipeline_mismatch(qdrant_gateway: TestClient) -> None:
    client = qdrant_gateway
    client.post("/v1/ingest", json={"document_id": "guide.md", "text": "The greenhouse opens at eight."})

    status = client.get("/v1/status").json()
    evaluation = client.post("/v1/evaluations/retrieval", json={
        "tenant_id": "default", "top_k": 2, "retrieval_min_score": 0,
        "cases": [{"query": "greenhouse opening", "expected_document_ids": ["guide.md"]}],
    }).json()
    baseline_id = app.state.operations.save_evaluation({**evaluation, "pipeline": "atlas"})
    comparison = client.get(
        f"/v1/evaluations/retrieval/{evaluation['run_id']}/compare/{baseline_id}"
    ).json()

    assert status["pipelines"]["default"] == "local"
    items = {item["id"]: item for item in status["pipelines"]["items"]}
    assert items["local"]["default"] is True
    assert "health" in items["local"] and "health" in items["atlas"]
    assert set(items["local"]["search_defaults"]) == {"hybrid", "rerank"}
    assert evaluation["pipeline"] == "local"
    assert evaluation["pipeline_info"]["type"] == "qdrant"
    assert evaluation["metrics"]["hit_rate_at_k"] == 1.0
    assert comparison["pipeline"] == "local"
    assert comparison["baseline_pipeline"] == "atlas"
    assert [warning["code"] for warning in comparison["warnings"]] == ["pipeline_mismatch"]


@pytest.mark.parametrize(
    ("models", "rerank_state", "status"),
    [(["bge-m3:latest", "qwen3-reranker:latest"], "installed", "ready"),
     (["bge-m3"], "missing", "degraded"),
     (None, "unknown", "ready")],
)
async def test_qdrant_status_reports_ollama_reranker_model(
    models: list[str] | None, rerank_state: str, status: str,
) -> None:
    class Pipeline:
        async def health(self) -> dict[str, Any]:
            return {"status": "ready", "collection": "ready"}

    router = type("Router", (), {"get": lambda self, _: Pipeline()})()
    entry = {"id": "local", "embedding": {"model": "bge-m3"}, "reranker": {"model": "qwen3-reranker"}}

    health = await _qdrant_pipeline_health(router, entry, models)

    assert health["rerank_model"] == rerank_state
    assert health["status"] == status
