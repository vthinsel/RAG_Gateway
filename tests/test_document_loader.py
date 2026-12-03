import asyncio
import base64
import json
import logging
import time
from hashlib import sha256
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pymongo.errors import PyMongoError

from rag_gateway import main
from rag_gateway.config import Settings, get_settings
from rag_gateway.document_loader import (
    OLLAMA_OCR_PROMPT,
    IngestDocument,
    LoaderOptions,
    OllamaDocumentParser,
    load_directory,
    scan_directory,
)
from rag_gateway.main import _resolve_loader_directory


def test_startup_logger_emits_info_with_uvicorn_default_root_level() -> None:
    assert logging.getLogger().level >= logging.WARNING
    assert main.logger.getEffectiveLevel() == logging.INFO
    assert main.logger.name == "uvicorn.error"


def test_scan_directory_applies_recursive_include_and_exclude(tmp_path: Path) -> None:
    (tmp_path / "root.txt").write_text("root", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "guide.MD").write_text("guide", encoding="utf-8")
    (nested / "scan.pdf").write_bytes(b"pdf")
    (tmp_path / "ignored.csv").write_text("a,b", encoding="utf-8")

    scan = scan_directory(
        LoaderOptions(
            directory=tmp_path,
            include_extensions=("txt", ".md", ".pdf"),
            exclude_extensions=("md", ".exe"),
        )
    )

    assert [path.relative_to(tmp_path).as_posix() for path in scan.files] == [
        "nested/scan.pdf",
        "root.txt",
    ]
    assert scan.discovered == 4
    assert scan.skipped == 2


def test_scan_directory_can_disable_recursion(tmp_path: Path) -> None:
    (tmp_path / "root.txt").write_text("root", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "child.txt").write_text("child", encoding="utf-8")

    scan = scan_directory(LoaderOptions(directory=tmp_path, recursive=False))

    assert [path.name for path in scan.files] == ["root.txt"]
    assert scan.discovered == 1


def test_web_loader_directory_must_be_inside_allowed_root(tmp_path: Path) -> None:
    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    child = allowed_root / "child"
    child.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    assert _resolve_loader_directory(child, [allowed_root]) == child.resolve()
    with pytest.raises(HTTPException) as error:
        _resolve_loader_directory(outside, [allowed_root])
    assert error.value.status_code == 403


def test_document_loader_ui_requires_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None)
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setitem(main.app.dependency_overrides, get_settings, lambda: settings)

    with TestClient(main.app) as client:
        assert client.get("/tools/document-loader").status_code == 404
        settings.document_loader_enabled = True
        response = client.get("/tools/document-loader")

    assert response.status_code == 200
    assert "Document loader" in response.text
    assert "/v1/document-loader/jobs" in response.text


def test_document_preview_extracts_without_ingestion(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        _env_file=None,
        gateway_api_key="test-key",
        document_loader_enabled=True,
    )
    model_checks = 0

    class FakeParser:
        def __init__(self, _url: str, model: str, *_args: Any) -> None:
            self.model = model

        def list_models(self) -> list[str]:
            nonlocal model_checks
            model_checks += 1
            return ["glm-ocr:latest"]

        def extract(self, path: Path) -> str:
            return path.read_text(encoding="utf-8")

        def close(self) -> None:
            pass

    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "OllamaDocumentParser", FakeParser)
    monkeypatch.setitem(main.app.dependency_overrides, get_settings, lambda: settings)
    try:
        with TestClient(main.app) as client:
            page = client.get("/tools/document-loader")
            denied = client.post(
                "/v1/document-loader/preview",
                files={"file": ("notes.txt", b"Preview this text")},
            )
            preview = client.post(
                "/v1/document-loader/preview",
                headers={"Authorization": "Bearer test-key"},
                files={"file": ("notes.txt", b"Preview this text")},
            )
            unsupported = client.post(
                "/v1/document-loader/preview",
                headers={"Authorization": "Bearer test-key"},
                files={"file": ("notes.exe", b"not supported")},
            )

        assert page.status_code == 200
        assert "Preview extracted text before upload" in page.text
        assert denied.status_code == 401
        assert preview.status_code == 200
        assert preview.json() == {
            "filename": "notes.txt",
            "extension": ".txt",
            "characters": len("Preview this text"),
            "text": "Preview this text",
        }
        assert unsupported.status_code == 415
        assert model_checks == 1
    finally:
        main.app.dependency_overrides.pop(get_settings, None)


def test_gateway_admin_key_and_registered_keys_can_access_loader_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin_key = "gateway-admin-key"
    tenant_key = "tenant-loader-key"
    settings = Settings(
        _env_file=None,
        gateway_api_key=admin_key,
        api_key_registry={sha256(tenant_key.encode()).hexdigest(): ["tenant-a"]},
        document_loader_enabled=True,
    )

    class FakeParser:
        def __init__(self, *_args: Any) -> None:
            pass

        def list_models(self) -> list[str]:
            return ["glm-ocr:latest"]

        def close(self) -> None:
            pass

    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "OllamaDocumentParser", FakeParser)
    monkeypatch.setitem(main.app.dependency_overrides, get_settings, lambda: settings)
    try:
        with TestClient(main.app) as client:
            admin_response = client.get(
                "/v1/document-loader/models",
                headers={"Authorization": f"Bearer {admin_key}"},
            )
            tenant_response = client.get(
                "/v1/document-loader/models",
                headers={"Authorization": f"Bearer {tenant_key}"},
            )
            denied_response = client.get(
                "/v1/document-loader/models",
                headers={"Authorization": "Bearer invalid-key"},
            )

        assert admin_response.status_code == 200
        assert tenant_response.status_code == 200
        assert denied_response.status_code == 401
    finally:
        main.app.dependency_overrides.pop(get_settings, None)


def test_document_loader_accepts_browser_uploads_and_ingests_relative_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        gateway_api_key="test-key",
        document_loader_enabled=True,
    )
    ingested_documents: list[tuple[str, str, str, str | None]] = []
    embedded_batches: list[list[str]] = []

    class FakeStore:
        def replace_document(
            self,
            tenant_id: str,
            document_id: str,
            chunks: list[str],
            _embeddings: list[list[float]],
            _metadata: dict[str, Any],
            source_file_sha256: str | None = None,
        ) -> int:
            ingested_documents.append(
                (tenant_id, document_id, "\n".join(chunks), source_file_sha256)
            )
            return len(chunks)

    class FakeEmbedder:
        async def embed(self, texts: list[str], input_type: str) -> list[list[float]]:
            assert input_type == "document"
            embedded_batches.append(texts)
            return [[0.1, 0.2] for _ in texts]

    class FakeParser:
        model = "glm-ocr:latest"

        def __init__(self, *_args: Any) -> None:
            pass

        def list_models(self) -> list[str]:
            return [self.model]

        def extract(self, path: Path) -> str:
            return path.read_text(encoding="utf-8")

        def close(self) -> None:
            pass

    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "OllamaDocumentParser", FakeParser)
    monkeypatch.setitem(main.app.dependency_overrides, get_settings, lambda: settings)
    monkeypatch.setitem(main.app.dependency_overrides, main.get_store, lambda: FakeStore())
    monkeypatch.setitem(main.app.dependency_overrides, main.get_embedder, lambda: FakeEmbedder())
    try:
        with TestClient(main.app) as client:
            response = client.post(
                "/v1/document-loader/uploads",
                headers={"Authorization": "Bearer test-key"},
                data={
                    "relative_paths": json.dumps(
                        ["lab/architecture.md", "diagram.mmd", "ignored.exe"]
                    ),
                    "tenant_id": "default",
                },
                files=[
                    (
                        "files",
                        ("architecture.md", b"# Architecture\n## Inventory\n" + b"server " * 400,
                         "text/markdown"),
                    ),
                    ("files", ("diagram.mmd", b"flowchart TD\n  A --> B", "text/plain")),
                    ("files", ("ignored.exe", b"binary", "application/octet-stream")),
                ],
            )
            assert response.status_code == 202, response.text
            job_id = response.json()["job_id"]
            for _ in range(50):
                job_response = client.get(
                    f"/v1/document-loader/jobs/{job_id}",
                    headers={"Authorization": "Bearer test-key"},
                )
                job = job_response.json()
                if job["status"] in {"completed", "completed_with_errors", "failed"}:
                    break
                time.sleep(0.01)
            job_history = client.get(
                "/v1/document-loader/jobs?limit=25",
                headers={"Authorization": "Bearer test-key"},
            )
            cleared_history = client.delete(
                "/v1/document-loader/jobs",
                headers={"Authorization": "Bearer test-key"},
            )

            traversal_response = client.post(
                "/v1/document-loader/uploads",
                headers={"Authorization": "Bearer test-key"},
                data={"relative_paths": json.dumps(["../outside.md"]), "tenant_id": "default"},
                files=[("files", ("outside.md", b"must not escape the temporary directory"))],
            )

        assert job["status"] == "completed"
        assert {file["file"] for file in job["files"]} == {
            "lab/architecture.md",
            "diagram.mmd",
        }
        assert all(file["status"] == "succeeded" for file in job["files"])
        assert job_history.status_code == 200, job_history.text
        assert any(item["job_id"] == job_id for item in job_history.json()["jobs"])
        assert cleared_history.status_code == 200
        assert cleared_history.json()["deleted_jobs"] >= 1
        remaining_jobs = client.get(
            "/v1/document-loader/jobs?limit=100",
            headers={"Authorization": "Bearer test-key"},
        )
        assert all(item["job_id"] != job_id for item in remaining_jobs.json()["jobs"])
        assert job["succeeded"] == 2
        assert job["skipped"] == 1
        assert traversal_response.status_code == 422
        assert {document_id for _, document_id, _, _ in ingested_documents} == {
            "lab/architecture.md",
            "diagram.mmd",
        }
        assert all(tenant_id == "default" for tenant_id, _, _, _ in ingested_documents)
        architecture = next(batch for batch in embedded_batches if any("server" in c for c in batch))
        assert len(architecture) > 1
        assert all("# Architecture ## Inventory" in chunk for chunk in architecture)
        assert any(
            document_id == "lab/architecture.md" and text == "\n".join(architecture)
            for _, document_id, text, _ in ingested_documents
        )
    finally:
        main.app.dependency_overrides.pop(get_settings, None)
        main.app.dependency_overrides.pop(main.get_store, None)
        main.app.dependency_overrides.pop(main.get_embedder, None)


def test_folder_upload_skips_unchanged_and_deletes_missing_only_after_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        gateway_api_key="test-key",
        document_loader_enabled=True,
    )
    unchanged_bytes = b"unchanged content"
    document_hashes = {
        ("tenant-a", "Policies/unchanged.md"): sha256(unchanged_bytes).hexdigest(),
        ("tenant-a", "Policies/missing.md"): "old-hash",
        ("tenant-a", "Other/keep.md"): "other-hash",
    }
    current_documents = set(document_hashes)
    embed_batches: list[list[str]] = []
    prune_calls: list[tuple[str, str, tuple[str, ...]]] = []

    class FakeStore:
        def document_is_current(
            self,
            tenant_id: str,
            document_id: str,
            source_file_sha256: str,
            parser_model: str,
        ) -> bool:
            assert parser_model == "glm-ocr:latest"
            return document_hashes.get((tenant_id, document_id)) == source_file_sha256

        def replace_document(
            self,
            tenant_id: str,
            document_id: str,
            chunks: list[str],
            _embeddings: list[list[float]],
            _metadata: dict[str, Any],
            source_file_sha256: str | None = None,
        ) -> int:
            current_documents.add((tenant_id, document_id))
            document_hashes[(tenant_id, document_id)] = source_file_sha256 or ""
            return len(chunks)

        def delete_missing_folder_documents(
            self,
            tenant_id: str,
            folder_root: str,
            present_document_ids: tuple[str, ...],
        ) -> int:
            prune_calls.append((tenant_id, folder_root, present_document_ids))
            prefix = f"{folder_root}/"
            missing = {
                document
                for owner, document in current_documents
                if owner == tenant_id and document.startswith(prefix)
                and document not in present_document_ids
            }
            current_documents.difference_update((tenant_id, document) for document in missing)
            return len(missing)

    class FakeEmbedder:
        async def embed(self, texts: list[str], input_type: str) -> list[list[float]]:
            assert input_type == "document"
            embed_batches.append(texts)
            return [[0.1, 0.2] for _ in texts]

    class FakeParser:
        model = "glm-ocr:latest"

        def __init__(self, *_args: Any) -> None:
            pass

        def list_models(self) -> list[str]:
            return [self.model]

        def extract(self, path: Path) -> str:
            if path.name == "bad.md":
                raise ValueError("simulated parser failure")
            return path.read_text(encoding="utf-8")

        def close(self) -> None:
            pass

    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "OllamaDocumentParser", FakeParser)
    monkeypatch.setitem(main.app.dependency_overrides, get_settings, lambda: settings)
    monkeypatch.setitem(main.app.dependency_overrides, main.get_store, lambda: FakeStore())
    monkeypatch.setitem(main.app.dependency_overrides, main.get_embedder, lambda: FakeEmbedder())
    try:
        with TestClient(main.app) as client:
            headers = {"Authorization": "Bearer test-key"}

            def upload(paths: list[str], contents: list[bytes]) -> dict[str, Any]:
                response = client.post(
                    "/v1/document-loader/uploads",
                    headers=headers,
                    data={
                        "relative_paths": json.dumps(paths),
                        "tenant_id": "tenant-a",
                        "sync_folder": "true",
                    },
                    files=[
                        ("files", (path, content, "text/markdown"))
                        for path, content in zip(paths, contents, strict=True)
                    ],
                )
                assert response.status_code == 202, response.text
                job_id = response.json()["job_id"]
                for _ in range(100):
                    job = client.get(f"/v1/document-loader/jobs/{job_id}", headers=headers).json()
                    if job["status"] in {"completed", "completed_with_errors", "failed"}:
                        return job
                    time.sleep(0.01)
                raise AssertionError("Loader job did not finish")

            successful = upload(
                ["Policies/unchanged.md", "Policies/new.md"],
                [unchanged_bytes, b"new content"],
            )
            failed = upload(
                ["Policies/new.md", "Policies/bad.md"],
                [b"new content", b"bad content"],
            )

        assert successful["status"] == "completed"
        assert successful["unchanged"] == 1
        assert successful["succeeded"] == 1
        assert successful["deleted_missing_documents"] == 1
        assert ("tenant-a", "Policies") == prune_calls[0][:2]
        assert prune_calls[0][2] == ("Policies/new.md", "Policies/unchanged.md")
        assert embed_batches == [["new content"]]
        assert ("tenant-a", "Policies/missing.md") not in current_documents
        assert ("tenant-a", "Other/keep.md") in current_documents
        assert failed["status"] == "completed_with_errors"
        assert failed["deleted_missing_documents"] == 0
        assert len(prune_calls) == 1
    finally:
        main.app.dependency_overrides.pop(get_settings, None)
        main.app.dependency_overrides.pop(main.get_store, None)
        main.app.dependency_overrides.pop(main.get_embedder, None)


def test_document_loader_retries_failed_files_from_allowed_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        gateway_api_key="test-key",
        document_loader_enabled=True,
        document_loader_roots=[tmp_path],
    )
    source_directory = tmp_path / "source"
    source_directory.mkdir()
    (source_directory / "retry.txt").write_text("retry this file", encoding="utf-8")
    parse_attempts = 0

    class FakeStore:
        def replace_document(self, *_args: Any) -> int:
            return 1

    class FakeEmbedder:
        async def embed(self, texts: list[str], input_type: str) -> list[list[float]]:
            assert input_type == "document"
            return [[0.1] for _ in texts]

    class FakeParser:
        def __init__(self, _url: str, model: str, *_args: Any) -> None:
            self.model = model

        def list_models(self) -> list[str]:
            return [self.model]

        def extract(self, path: Path) -> str:
            nonlocal parse_attempts
            if path.name == "slow.txt":
                time.sleep(0.2)
                return path.read_text(encoding="utf-8")
            parse_attempts += 1
            if parse_attempts == 1:
                raise ValueError("temporary parse failure")
            return path.read_text(encoding="utf-8")

        def close(self) -> None:
            pass

    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "OllamaDocumentParser", FakeParser)
    monkeypatch.setitem(main.app.dependency_overrides, get_settings, lambda: settings)
    monkeypatch.setitem(main.app.dependency_overrides, main.get_store, lambda: FakeStore())
    monkeypatch.setitem(main.app.dependency_overrides, main.get_embedder, lambda: FakeEmbedder())
    try:
        with TestClient(main.app) as client:
            headers = {"Authorization": "Bearer test-key"}
            started = client.post(
                "/v1/document-loader/jobs",
                headers=headers,
                json={
                    "directory": str(source_directory),
                    "tenant_id": "default",
                    "include_extensions": ["txt"],
                },
            )
            assert started.status_code == 202, started.text
            original_id = started.json()["job_id"]
            original = None
            for _ in range(100):
                original = client.get(
                    f"/v1/document-loader/jobs/{original_id}", headers=headers
                ).json()
                if original["status"] in {"completed_with_errors", "failed"}:
                    break
                time.sleep(0.01)
            assert original is not None
            assert original["status"] == "completed_with_errors"

            retry = client.post(
                f"/v1/document-loader/jobs/{original_id}/retry",
                headers=headers,
                json={},
            )
            assert retry.status_code == 202, retry.text
            retry_id = retry.json()["job_id"]
            retried = None
            for _ in range(100):
                retried = client.get(
                    f"/v1/document-loader/jobs/{retry_id}", headers=headers
                ).json()
                if retried["status"] in {"completed", "completed_with_errors", "failed"}:
                    break
                time.sleep(0.01)

            slow_directory = tmp_path / "slow-source"
            slow_directory.mkdir()
            (slow_directory / "slow.txt").write_text("cancel this file", encoding="utf-8")
            slow_job = client.post(
                "/v1/document-loader/jobs",
                headers=headers,
                json={
                    "directory": str(slow_directory),
                    "tenant_id": "default",
                    "include_extensions": ["txt"],
                },
            )
            slow_job_id = slow_job.json()["job_id"]
            cancelled = client.post(
                f"/v1/document-loader/jobs/{slow_job_id}/cancel",
                headers=headers,
                json={},
            )
            cancelled_job = client.get(
                f"/v1/document-loader/jobs/{slow_job_id}", headers=headers
            ).json()

        assert retried is not None
        assert retried["status"] == "completed"
        assert retried["files"] == [
            {"file": "retry.txt", "status": "succeeded", "chunks_upserted": 1}
        ]
        assert cancelled.status_code == 200
        assert cancelled_job["status"] == "cancelled"
    finally:
        main.app.dependency_overrides.pop(get_settings, None)
        main.app.dependency_overrides.pop(main.get_store, None)
        main.app.dependency_overrides.pop(main.get_embedder, None)


async def test_lifespan_logs_ollama_models_and_atlas_connection(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured_requests: list[httpx.Request] = []
    settings = Settings(
        _env_file=None,
        mongodb_uri="mongodb://atlas.test",
        mongodb_api_key="startup-test-key",
        document_loader_enabled=True,
        document_parser_model="glm-ocr:latest",
    )
    original_async_client = httpx.AsyncClient

    def respond(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={"data": [{"embedding": [0.0] * settings.embedding_dimensions}]},
        )

    def mock_async_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(respond)
        return original_async_client(*args, **kwargs)

    class FakeStore:
        def __init__(self, _settings: Settings) -> None:
            pass

        def ping(self) -> bool:
            return True

        def vector_index_status(self) -> tuple[bool, bool]:
            return True, True

        def list_tenant_ids(self) -> list[str]:
            return ["default", "lab"]

        def close(self) -> None:
            pass

    class FakeParser:
        model = "glm-ocr:latest"

        def __init__(self, *_args: Any) -> None:
            pass

        def list_models(self) -> list[str]:
            return ["glm-ocr:latest", "llama3.2-vision:latest", settings.ollama_model]

        def close(self) -> None:
            pass

    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "AtlasStore", FakeStore)
    monkeypatch.setattr(main, "OllamaDocumentParser", FakeParser)
    monkeypatch.setattr(main.httpx, "AsyncClient", mock_async_client)

    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        async with main.lifespan(main.app):
            await main.app.state.integration_task

    assert "Ollama connection check succeeded; discovered models:" in caplog.text
    assert "Configured Ollama document parser model 'glm-ocr:latest' is installed" in caplog.text
    assert (
        "MongoDB Atlas connection check succeeded: host=atlas.test "
        "database=rag_gateway collection=chunks"
    ) in caplog.text
    assert "Atlas Vector Search index is ready: name=rag_chunks_vector" in caplog.text
    assert "Atlas collection tenants: default, lab" in caplog.text
    assert f"Configured Ollama chat model '{settings.ollama_model}' is installed" in caplog.text
    assert "MongoDB AI API model check succeeded: model=voyage-4 dimensions=1024" in caplog.text
    assert len(captured_requests) == 1
    assert captured_requests[0].url == "https://ai.mongodb.com/v1/embeddings"
    assert captured_requests[0].headers["Authorization"] == "Bearer " + settings.mongodb_api_key
    assert "startup-test-key" not in caplog.text


async def test_lifespan_starts_when_optional_integrations_are_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings(
        _env_file=None,
        mongodb_uri="mongodb://atlas.test",
        mongodb_api_key="startup-test-key",
        operations_db_path=tmp_path / "operations.sqlite3",
    )
    original_async_client = httpx.AsyncClient

    def mock_async_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(
            lambda _request: httpx.Response(503)
        )
        return original_async_client(*args, **kwargs)

    class UnavailableStore:
        def __init__(self, _settings: Settings) -> None:
            pass

        def ping(self) -> bool:
            raise PyMongoError("Atlas is unavailable")

        def close(self) -> None:
            pass

    class UnavailableParser:
        def __init__(self, *_args: Any) -> None:
            pass

        def list_models(self) -> list[str]:
            raise httpx.ConnectError("Ollama is unavailable")

        def close(self) -> None:
            pass

    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "AtlasStore", UnavailableStore)
    monkeypatch.setattr(main, "OllamaDocumentParser", UnavailableParser)
    monkeypatch.setattr(main.httpx, "AsyncClient", mock_async_client)

    with caplog.at_level(logging.WARNING, logger="uvicorn.error"):
        async with main.lifespan(main.app):
            assert await main.health() == {"status": "ok"}
            await main.app.state.integration_task
            assert isinstance(main.app.state.store, UnavailableStore)
            assert main.app.state.atlas_status == "unavailable"

    assert "Atlas store initialization failed" in caplog.text
    assert "MongoDB AI API model check failed" in caplog.text
    assert "Ollama model discovery failed" in caplog.text


@pytest.mark.parametrize("fail_constructor", [True, False])
@pytest.mark.parametrize("refresh_endpoint", ["/v1/status", "/readyz"])
async def test_mongodb_recovers_after_startup_without_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_constructor: bool,
    refresh_endpoint: str,
) -> None:
    settings = Settings(
        _env_file=None,
        mongodb_uri="mongodb://atlas.test",
        mongodb_api_key="test-embedding-key",
        gateway_api_key="test-gateway-key",
        operations_db_path=tmp_path / "operations.sqlite3",
    )
    online = False
    stores = []

    class RecoveringStore:
        def __init__(self, _settings: Settings) -> None:
            if fail_constructor and not online:
                raise PyMongoError("Cluster is offline during index creation")
            self.closed = False
            stores.append(self)

        def ping(self) -> bool:
            if not online:
                raise PyMongoError("Cluster is offline")
            return True

        def vector_index_status(self) -> tuple[bool, bool]:
            return True, True

        def search_index_status(self) -> tuple[bool, bool]:
            return True, True

        def list_tenant_ids(self) -> list[str]:
            return ["default"]

        def close(self) -> None:
            self.closed = True

    class FakeParser:
        def __init__(self, *_args: Any) -> None:
            pass

        def list_models(self) -> list[str]:
            return [settings.ollama_model]

        def close(self) -> None:
            pass

    async def skip_embedding_check(*_args: Any) -> None:
        pass

    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setitem(main.app.dependency_overrides, get_settings, lambda: settings)
    monkeypatch.setattr(main, "AtlasStore", RecoveringStore)
    monkeypatch.setattr(main, "OllamaDocumentParser", FakeParser)
    monkeypatch.setattr(main, "_check_mongodb_ai_model_api", skip_embedding_check)

    async with main.lifespan(main.app):
        await main.app.state.integration_task
        assert main.app.state.atlas_status == "unavailable"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://test"
        ) as client:
            unavailable = await client.get(refresh_endpoint)
            assert unavailable.json()["status"] == "not_ready"
            online = True
            recovered, concurrent_refresh, concurrent_readiness = await asyncio.gather(
                client.get(refresh_endpoint),
                client.get(refresh_endpoint),
                client.get("/readyz"),
            )
            assert recovered.status_code == 200
            assert recovered.json()["status"] == "ready"
            assert concurrent_refresh.json()["status"] == "ready"
            assert concurrent_readiness.status_code == 200
            assert main.app.state.atlas_status == "connected"
            assert len(stores) == 1
            assert main.app.state.store is stores[0]
            assert not stores[0].closed
            request = main.Request({"type": "http", "app": main.app})
            assert main.get_store(request) is stores[0]
            online = False
            failed_again = await client.get(refresh_endpoint)
            assert failed_again.json()["status"] == "not_ready"
            online = True
            recovered_again = await client.get(refresh_endpoint)
            assert recovered_again.json()["status"] == "ready"
            assert len(stores) == 1
            assert not stores[0].closed
    assert stores[0].closed


def test_atlas_constructor_closes_client_when_index_creation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailedClient:
        closed = False

        def __getitem__(self, _name: str) -> "FailedClient":
            return self

        def create_index(self, _keys: list[tuple[str, int]]) -> None:
            raise PyMongoError("Cluster is offline")

        def close(self) -> None:
            self.closed = True

    client = FailedClient()
    monkeypatch.setattr("rag_gateway.pipelines.atlas.store.MongoClient", lambda *_args, **_kwargs: client)
    with pytest.raises(PyMongoError, match="Cluster is offline"):
        main.AtlasStore(Settings(_env_file=None, mongodb_uri="mongodb://atlas.test"))
    assert client.closed


def test_ollama_parser_sends_image_and_ocr_prompt() -> None:
    captured: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "parse:latest"}]})
        return httpx.Response(200, json={"message": {"content": "## Page title\nExtracted text"}})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        parser = OllamaDocumentParser("http://ollama.test/v1", "glm-ocr:latest", client=client)
        assert parser.list_models() == ["parse:latest"]
        result = parser.parse_image(b"test image bytes")

    assert result == "## Page title\nExtracted text"
    chat_body = captured[1]
    body = json.loads(chat_body.content)
    assert chat_body.url.path == "/api/chat"
    assert body["model"] == "glm-ocr:latest"
    assert body["messages"][0]["content"] == OLLAMA_OCR_PROMPT
    assert base64.b64decode(body["messages"][0]["images"][0]) == b"test image bytes"


@pytest.mark.parametrize("extension", [".png", ".jpg", ".jpeg"])
def test_extracts_ollama_supported_images_without_pillow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extension: str,
) -> None:
    image = tmp_path / f"diagram{extension}"
    image.write_bytes(b"encoded image bytes")
    parser = OllamaDocumentParser("http://ollama.test", "glm-ocr:latest")
    parsed_images: list[bytes] = []
    monkeypatch.setattr(parser, "parse_image", lambda value: parsed_images.append(value) or "OCR text")

    assert parser.extract(image) == "OCR text"
    assert parsed_images == [b"encoded image bytes"]


def test_extracts_supported_text_formats_without_ollama(tmp_path: Path) -> None:
    text = tmp_path / "notes.md"
    text.write_text("# Notes\n\nLocal content", encoding="utf-8")
    mermaid = tmp_path / "diagram.mmd"
    mermaid.write_text("flowchart TD\n  A --> B", encoding="utf-8")
    html = tmp_path / "page.html"
    html.write_text("<main>Visible <b>text</b></main><script>hidden()</script>", encoding="utf-8")
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("name,value\nAlpha,42\n", encoding="utf-8")
    parser = OllamaDocumentParser("http://ollama.test", "glm-ocr:latest")
    try:
        assert parser.extract(text) == "# Notes\n\nLocal content"
        assert parser.extract(mermaid) == "flowchart TD\n  A --> B"
        assert parser.extract(html) == "Visible\ntext"
        assert parser.extract(csv_file) == "name | value\nAlpha | 42"
    finally:
        parser.close()


def test_extracts_html_title_and_nested_headings(tmp_path: Path) -> None:
    path = tmp_path / "guide.html"
    path.write_text(
        "<title>Manual</title><h1>Getting <em>started</em></h1>"
        "<p>Introduction</p><h2>De<strong>tails</strong></h2><p>More</p>",
        encoding="utf-8",
    )
    parser = OllamaDocumentParser("http://ollama.test", "glm-ocr:latest")
    try:
        assert parser.extract(path) == (
            "# Manual\n## Getting started\nIntroduction\n### Details\nMore"
        )
    finally:
        parser.close()


def test_extracts_docx_title_and_headings(tmp_path: Path) -> None:
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("Manual", style="Title")
    document.add_heading("Getting started", level=1)
    document.add_paragraph("Introduction")
    document.add_heading("Details", level=2)
    document.add_paragraph("More")
    path = tmp_path / "guide.docx"
    document.save(path)
    parser = OllamaDocumentParser("http://ollama.test", "glm-ocr:latest")
    try:
        assert parser.extract(path) == (
            "# Manual\n\n## Getting started\n\nIntroduction\n\n### Details\n\nMore"
        )
    finally:
        parser.close()


def test_extracts_presentation_slide_title_as_heading(tmp_path: Path) -> None:
    pptx = pytest.importorskip("pptx")
    presentation = pptx.Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "Harvest"
    slide.placeholders[1].text = "Tomatoes"
    path = tmp_path / "guide.pptx"
    presentation.save(path)
    parser = OllamaDocumentParser("http://ollama.test", "glm-ocr:latest")
    try:
        assert parser.extract(path) == "## Slide 1\n### Harvest\nTomatoes"
    finally:
        parser.close()


async def test_load_directory_reports_per_file_and_overall_status(tmp_path: Path) -> None:
    (tmp_path / "good.txt").write_text("good source", encoding="utf-8")
    (tmp_path / "bad.txt").write_text("bad source", encoding="utf-8")
    (tmp_path / "skip.csv").write_text("a,b", encoding="utf-8")

    class FakeParser:
        model = "parse:latest"

        def extract(self, path: Path) -> str:
            if path.name == "bad.txt":
                raise ValueError("simulated parser failure")
            return path.read_text(encoding="utf-8")

    ingested: list[IngestDocument] = []
    events: list[dict[str, Any]] = []

    async def ingest(document: IngestDocument) -> dict[str, int]:
        ingested.append(document)
        return {"chunks_upserted": 1}

    summary = await load_directory(
        LoaderOptions(directory=tmp_path, tenant_id="tenant-a", include_extensions=("txt",)),
        FakeParser(),
        ingest,
        progress=events.append,
    )

    assert summary.status == "completed_with_errors"
    assert (summary.discovered, summary.eligible, summary.skipped) == (3, 2, 1)
    assert (summary.processed, summary.succeeded, summary.failed) == (2, 1, 1)
    assert ingested[0].document_id == "good.txt"
    assert ingested[0].tenant_id == "tenant-a"
    assert events[-1]["stage"] == "completed_with_errors"
    assert any(event["stage"] == "file_failed" for event in events)

    retry_summary = await load_directory(
        LoaderOptions(
            directory=tmp_path,
            tenant_id="tenant-a",
            include_extensions=("txt",),
            file_paths=("bad.txt",),
        ),
        FakeParser(),
        ingest,
    )

    assert retry_summary.eligible == 1
    assert retry_summary.skipped == 2
    assert retry_summary.processed == 1
    assert retry_summary.failed == 1
    assert len(ingested) == 1


async def test_load_directory_skips_unchanged_files_before_parsing(tmp_path: Path) -> None:
    (tmp_path / "guide.md").write_text("same source", encoding="utf-8")
    parser_calls = 0
    ingested: list[IngestDocument] = []
    stored_hashes: dict[str, str] = {}

    class FakeParser:
        model = "parse:latest"

        def extract(self, path: Path) -> str:
            nonlocal parser_calls
            parser_calls += 1
            return path.read_text(encoding="utf-8")

    async def ingest(document: IngestDocument) -> dict[str, int]:
        ingested.append(document)
        stored_hashes[document.document_id] = document.source_file_sha256 or ""
        return {"chunks_upserted": 1}

    async def is_unchanged(document_id: str, source_hash: str) -> bool:
        return stored_hashes.get(document_id) == source_hash

    options = LoaderOptions(directory=tmp_path, include_extensions=("md",))
    first = await load_directory(options, FakeParser(), ingest, should_skip_unchanged=is_unchanged)
    second_events: list[dict[str, Any]] = []
    second = await load_directory(
        options,
        FakeParser(),
        ingest,
        progress=second_events.append,
        should_skip_unchanged=is_unchanged,
    )

    assert first.succeeded == 1
    assert first.unchanged == 0
    assert second.succeeded == 0
    assert second.unchanged == 1
    assert second.skipped == 1
    assert second_events[-1]["stage"] == "completed"
    assert any(event["stage"] == "unchanged" for event in second_events)
    assert parser_calls == 1
    assert len(ingested) == 1
