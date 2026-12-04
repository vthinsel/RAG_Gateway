import asyncio
import json
import logging
import os
import secrets
import shutil
import tempfile
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from hmac import compare_digest
from pathlib import Path, PurePosixPath
from typing import Any, TypeVar
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.exception_handlers import http_exception_handler
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import ValidationError
from pymongo.errors import PyMongoError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.types import Scope

from rag_gateway.answer_evaluation import AnswerJudgment, citation_statistics, judge_messages
from rag_gateway.chunking import chunk_text
from rag_gateway.config import DEFAULT_PIPELINE_ID, PipelineDefinition, Settings, get_settings
from rag_gateway.document_loader import (
    MAX_SOURCE_FILE_BYTES,
    SUPPORTED_EXTENSIONS,
    LoaderOptions,
    OllamaDocumentParser,
    load_directory,
    normalize_extensions,
)
from rag_gateway.document_loader import (
    IngestDocument as ParsedDocument,
)
from rag_gateway.environment import SECRET_FIELDS, save_settings, settings_response
from rag_gateway.models import (
    DocumentLoaderRequest,
    IngestDocument,
    IngestResult,
    OllamaContextVariantRequest,
    OllamaCopyModelRequest,
    OllamaModelRequest,
    RequestOverrides,
    RetrievalEvaluationRequest,
)
from rag_gateway.observability import (
    ObservabilityMiddleware,
    record_request_error,
    request_metrics,
    request_stage,
)
from rag_gateway.operations import OperationsStore
from rag_gateway.pipelines import (
    PipelineBackendError,
    PipelineCapabilityError,
    PipelineError,
    PipelineRouter,
    RagPipeline,
    UnknownPipelineError,
)
from rag_gateway.pipelines.atlas.pipeline import AtlasPipeline
from rag_gateway.pipelines.registry import build_qdrant_pipeline
from rag_gateway.rag import add_rag_system_message, extract_user_query, retrieve_sources
from rag_gateway.store import AtlasStore
from rag_gateway.telemetry import (
    Telemetry,
    annotate_model_span,
    persist_model_usage,
    trace_headers,
    usage_prometheus,
    usage_tenant,
)
from rag_gateway.voyage import VoyageEmbedder

bearer_scheme = HTTPBearer(auto_error=False)
logger = logging.getLogger("uvicorn.error")
logger.setLevel(logging.INFO)
MAX_UPLOAD_FILES = 500
MAX_UPLOAD_TOTAL_BYTES = 200 * 1024 * 1024
_CompletionResult = TypeVar("_CompletionResult")


def _host_label(url: str) -> str:
    parsed = urlsplit(url if "://" in url else f"https://{url}")
    return parsed.hostname or "unknown host"


def _mongodb_host_label(uri: str) -> str:
    return urlsplit(uri).hostname or "configured MongoDB URI"


async def _check_mongodb_ai_model_api(settings: Settings, client: httpx.AsyncClient) -> None:
    api_base = settings.mongodb_api_model_base_url
    model = settings.voyage_embedding_model
    host = _host_label(settings.mongodb_api_model_endpoint)
    if not settings.mongodb_api_key:
        logger.info(
            "MongoDB AI API model check skipped: endpoint=%s model=%s; "
            "MONGODB_API_KEY is not configured",
            host,
            model,
        )
        return

    logger.info("Checking MongoDB AI API model: endpoint=%s model=%s", host, model)
    try:
        response = await client.post(
            f"{api_base}/embeddings",
            headers={"Authorization": "Bearer " + settings.mongodb_api_key},
            json={"model": model, "input": ["MongoDB AI API startup connectivity check"]},
        )
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data")
        if not isinstance(data, list) or len(data) != 1:
            raise ValueError("unexpected embeddings response shape")
        embedding = data[0].get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise ValueError("response did not contain a non-empty embedding")
    except httpx.HTTPStatusError as error:
        logger.warning(
            "MongoDB AI API model check failed: endpoint=%s model=%s status=%s",
            host,
            model,
            error.response.status_code,
        )
    except (httpx.HTTPError, ValueError, TypeError, AttributeError) as error:
        logger.warning(
            "MongoDB AI API model check failed: endpoint=%s model=%s error=%s",
            host,
            model,
            type(error).__name__,
        )
    else:
        actual_dimensions = len(embedding)
        if actual_dimensions != settings.embedding_dimensions:
            logger.warning(
                "MongoDB AI API model responded but returned %s dimensions; "
                "EMBEDDING_DIMENSIONS is configured as %s",
                actual_dimensions,
                settings.embedding_dimensions,
            )
        logger.info(
            "MongoDB AI API model check succeeded: model=%s dimensions=%s",
            model,
            actual_dimensions,
        )


async def _ensure_atlas_store(app: FastAPI, settings: Settings) -> AtlasStore:
    async with app.state.atlas_lock:
        try:
            if app.state.store is None:
                app.state.atlas_status = "connecting"
                app.state.store = await run_in_threadpool(AtlasStore, settings)
            await run_in_threadpool(app.state.store.ping)
        except PyMongoError:
            app.state.atlas_status = "unavailable"
            raise
        app.state.atlas_status = "connected"
        return app.state.store


async def _initialize_integrations(app: FastAPI, settings: Settings) -> None:
    uses_atlas = _uses_atlas_pipeline(settings)
    if not uses_atlas:
        logger.info("MongoDB Atlas connection check skipped: no Atlas RAG pipeline is configured")
    elif settings.mongodb_uri:
        logger.info(
            "Starting MongoDB Atlas connection check: host=%s database=%s collection=%s",
            _mongodb_host_label(settings.mongodb_uri),
            settings.mongodb_database,
            settings.mongodb_collection,
        )
        try:
            await _ensure_atlas_store(app, settings)
            logger.info(
                "MongoDB Atlas connection check succeeded: host=%s database=%s collection=%s",
                _mongodb_host_label(settings.mongodb_uri),
                settings.mongodb_database,
                settings.mongodb_collection,
            )
            app.state.atlas_status = "connected"
            try:
                index_exists, index_queryable = await run_in_threadpool(
                    app.state.store.vector_index_status
                )
                if index_exists and index_queryable:
                    logger.info(
                        "Atlas Vector Search index is ready: name=%s",
                        settings.atlas_vector_index,
                    )
                elif index_exists:
                    logger.warning(
                        "Atlas Vector Search index exists but is not queryable yet: name=%s",
                        settings.atlas_vector_index,
                    )
                else:
                    logger.warning(
                        "Atlas Vector Search index was not found: name=%s",
                        settings.atlas_vector_index,
                    )
            except PyMongoError as error:
                logger.warning(
                    "Atlas Vector Search index check failed: name=%s error=%s",
                    settings.atlas_vector_index,
                    type(error).__name__,
                )
            try:
                tenant_ids = await run_in_threadpool(app.state.store.list_tenant_ids)
                if tenant_ids:
                    logger.info(
                        "Atlas collection tenants: %s",
                        ", ".join(tenant_ids),
                    )
                else:
                    logger.warning("Atlas collection has no tenant_id values")
            except PyMongoError as error:
                logger.warning(
                    "Atlas tenant listing failed: collection=%s error=%s",
                    settings.mongodb_collection,
                    type(error).__name__,
                )
        except PyMongoError as error:
            logger.error("Atlas store initialization failed (%s): %s", type(error).__name__, error)
            logger.debug("Atlas store initialization details", exc_info=error)
            app.state.atlas_status = "unavailable"
    else:
        logger.warning("MongoDB Atlas connection check skipped: MONGODB_URI is not configured")

    if uses_atlas:
        await _check_mongodb_ai_model_api(settings, app.state.http)
    await _check_qdrant_pipelines(app, settings)

    parser = OllamaDocumentParser(
        settings.ollama_base_url,
        settings.ollama_model,
        settings.document_parser_timeout_seconds,
    )
    logger.info(
        "Checking Ollama model service: endpoint=%s chat_model=%s document_loader=%s",
        _host_label(settings.ollama_base_url),
        settings.ollama_model,
        "enabled" if settings.document_loader_enabled else "disabled",
    )
    try:
        models = await asyncio.to_thread(parser.list_models)
        logger.info(
            "Ollama connection check succeeded; discovered models: %s",
            ", ".join(models) if models else "(none)",
        )
        if not models:
            logger.warning("Ollama responded successfully but has no models installed")
        if not any(model.casefold() == settings.ollama_model.casefold() for model in models):
                logger.warning("Configured Ollama chat model %r is not installed", settings.ollama_model)
        else:
            logger.info("Configured Ollama chat model %r is installed", settings.ollama_model)
        if settings.document_loader_enabled and not any(
            model.casefold() == settings.document_parser_model.casefold() for model in models
        ):
            logger.warning(
                "Configured document parser model %r is not installed in Ollama",
                settings.document_parser_model,
            )
        elif settings.document_loader_enabled:
            logger.info("Configured Ollama document parser model %r is installed", settings.document_parser_model)
        for model in _ollama_embedding_models(settings):
            if _model_installed(model, models):
                logger.info("Configured Ollama embedding model %r is installed", model)
            else:
                logger.warning("Configured Ollama embedding model %r is not installed", model)
        for model in _ollama_rerank_models(settings):
            if _model_installed(model, models):
                logger.info("Configured Ollama reranker model %r is installed", model)
            else:
                logger.warning("Configured Ollama reranker model %r is not installed", model)
    except (httpx.HTTPError, ValueError) as error:
        logger.warning(
            "Ollama model discovery failed: endpoint=%s error=%s",
            _host_label(settings.ollama_base_url),
            type(error).__name__,
        )
    finally:
        parser.close()


def _uses_atlas_pipeline(settings: Settings) -> bool:
    return any(definition.type == "atlas" for definition in settings.effective_rag_pipelines.values())


def _ollama_embedding_models(settings: Settings) -> list[str]:
    models = {
        definition.embedding_model or settings.ollama_embedding_model
        for definition in settings.effective_rag_pipelines.values()
        if definition.type == "qdrant"
    }
    return sorted(models)


def _ollama_rerank_models(settings: Settings) -> list[str]:
    models = {
        definition.rerank_model or settings.qdrant_rerank_model
        for definition in settings.effective_rag_pipelines.values()
        if definition.type == "qdrant"
    }
    return sorted(model for model in models if model)


def _model_installed(model: str, models: list[str]) -> bool:
    def normalized(name: str) -> str:
        name = name.casefold()
        return name if ":" in name else f"{name}:latest"

    return normalized(model) in {normalized(name) for name in models}


async def _check_qdrant_pipelines(app: FastAPI, settings: Settings) -> None:
    router = get_pipelines(Request({"type": "http", "app": app}), settings)
    for pipeline_id, definition in router.definitions.items():
        if definition.type != "qdrant":
            continue
        try:
            pipeline = router.get(pipeline_id)
        except HTTPException as error:
            logger.warning("Qdrant pipeline %r cannot start: %s", pipeline_id, error.detail)
            continue
        health = await pipeline.health()
        log = logger.info if health["status"] == "ready" else logger.warning
        log(
            "Qdrant pipeline check: pipeline=%s endpoint=%s collection=%s status=%s details=%s",
            pipeline_id,
            pipeline.info.vector_store.endpoint,
            pipeline.info.vector_store.name,
            health["status"],
            {key: value for key, value in health.items() if key != "status"},
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.operations = await run_in_threadpool(OperationsStore, settings.operations_db_path)
    app.state.telemetry = Telemetry(settings, app.state.operations)
    logger.info(
        "Gateway authentication configuration: cwd=%s dotenv=%s dotenv_exists=%s "
        "gateway_key_configured=%s process_env_override=%s registry_entries=%s",
        Path.cwd(),
        Path.cwd() / ".env",
        (Path.cwd() / ".env").is_file(),
        bool(settings.gateway_api_key),
        "GATEWAY_API_KEY" in os.environ,
        len(settings.api_key_registry),
    )
    app.state.http = httpx.AsyncClient(timeout=settings.upstream_timeout_seconds)
    app.state.store = None
    app.state.atlas_lock = asyncio.Lock()
    app.state.atlas_status = (
        "connecting" if settings.mongodb_uri and _uses_atlas_pipeline(settings) else "not_configured"
    )
    app.state.qdrant_clients = {}
    app.state.document_loader_tasks = set()
    app.state.document_loader_job_tasks = {}
    app.state.integration_task = asyncio.create_task(_initialize_integrations(app, settings))

    def log_integration_failure(task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            if app.state.atlas_status == "connecting":
                app.state.atlas_status = "unavailable"
            logger.error(
                "Optional integration initialization failed: %s",
                error,
                exc_info=(type(error), error, error.__traceback__),
            )

    app.state.integration_task.add_done_callback(log_integration_failure)
    try:
        yield
    finally:
        active_tasks = tuple(app.state.document_loader_tasks)
        for task in active_tasks:
            task.cancel()
        if active_tasks:
            await asyncio.gather(*active_tasks, return_exceptions=True)
        app.state.integration_task.cancel()
        await asyncio.gather(app.state.integration_task, return_exceptions=True)
        try:
            if app.state.store is not None:
                await run_in_threadpool(app.state.store.close)
            for client in app.state.qdrant_clients.values():
                try:
                    await client.close()
                except Exception as error:  # noqa: BLE001 - shutdown must continue
                    logger.warning("Qdrant client close failed (%s)", type(error).__name__)
            app.state.qdrant_clients = {}
            await app.state.http.aclose()
        finally:
            await run_in_threadpool(app.state.telemetry.close)


app = FastAPI(title="Atlas RAG Gateway", version="0.1.0", lifespan=lifespan)
app.add_middleware(ObservabilityMiddleware)


@app.exception_handler(StarletteHTTPException)
async def observed_http_exception(request: Request, error: StarletteHTTPException) -> Response:
    record_request_error(request.scope, error, error.status_code)
    return await http_exception_handler(request, error)


def _require_document_loader(settings: Settings) -> None:
    if not settings.document_loader_enabled:
        raise HTTPException(status_code=404, detail="Document loader is disabled")


async def _ollama_admin_request(
    request: Request,
    settings: Settings,
    method: str,
    endpoint: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_url = settings.ollama_base_url.rstrip("/").removesuffix("/v1")
    diagnostics = request.scope.setdefault("state", {}).setdefault("diagnostics", {})
    timeout = settings.ollama_admin_timeout_seconds
    diagnostics.update({"upstream_host": _host_label(base_url), "upstream_timeout_seconds": timeout})
    try:
        async with request_stage(request.scope, "ollama_admin"):
            response = await request.app.state.http.request(
                method,
                f"{base_url}/api/{endpoint}",
                json=payload,
                timeout=timeout,
            )
            diagnostics["upstream_status"] = response.status_code
    except httpx.HTTPError as error:
        raise HTTPException(status_code=502, detail=f"Could not connect to Ollama: {error}") from error
    if not response.is_success:
        detail = response.text[:1000]
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise HTTPException(
                status_code=502,
                detail=f"Ollama returned HTTP {response.status_code}: {detail}",
            ) from error
    try:
        result = response.json()
    except ValueError as error:
        raise HTTPException(status_code=502, detail="Ollama returned invalid JSON") from error
    if not isinstance(result, dict):
        raise HTTPException(status_code=502, detail="Ollama returned an unexpected response")
    return result


def _resolve_loader_directory(directory: Path, roots: list[Path]) -> Path:
    resolved = directory.expanduser().resolve()
    if not resolved.is_dir():
        raise HTTPException(status_code=400, detail="Directory does not exist or is not accessible")
    allowed_roots = [root.expanduser().resolve() for root in roots if root.expanduser().exists()]
    if not allowed_roots:
        raise HTTPException(status_code=503, detail="Configure DOCUMENT_LOADER_ROOTS before enabling the loader")
    if not any(resolved == root or root in resolved.parents for root in allowed_roots):
        raise HTTPException(status_code=403, detail="Directory is outside DOCUMENT_LOADER_ROOTS")
    return resolved


def require_api_key(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> list[str] | None:
    if not settings.gateway_api_key and not settings.api_key_registry:
        raise HTTPException(status_code=503, detail="Gateway API key is not configured")
    if credentials is None:
        raise HTTPException(status_code=401, detail="Invalid or missing bearer token")
    if settings.api_key_registry:
        credential_hash = sha256(credentials.credentials.encode()).hexdigest()
        for configured_hash, tenant_ids in settings.api_key_registry.items():
            if compare_digest(credential_hash, configured_hash):
                return tenant_ids
        raise HTTPException(status_code=401, detail="Invalid or missing bearer token")
    if credentials is None or not compare_digest(
        sha256(credentials.credentials.encode()).digest(),
        sha256(settings.gateway_api_key.encode()).digest(),
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing bearer token")
    return None


def require_tool_api_key(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> list[str] | None:
    if (
        credentials is not None
        and settings.gateway_api_key
        and compare_digest(
            sha256(credentials.credentials.encode()).digest(),
            sha256(settings.gateway_api_key.encode()).digest(),
        )
    ):
        return None
    return require_api_key(credentials, settings)


def require_environment_admin(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> None:
    if not settings.gateway_api_key:
        raise HTTPException(
            status_code=503,
            detail="GATEWAY_API_KEY must be configured to administer environment settings",
        )
    if credentials is None or not compare_digest(
        sha256(credentials.credentials.encode()).digest(),
        sha256(settings.gateway_api_key.encode()).digest(),
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing admin bearer token")


def get_store(request: Request) -> AtlasStore:
    store = getattr(request.app.state, "store", None)
    if store is None:
        status = getattr(request.app.state, "atlas_status", "not_configured")
        detail = (
            "MongoDB Atlas is not configured"
            if status == "not_configured"
            else "MongoDB Atlas is unavailable"
        )
        raise HTTPException(status_code=503, detail=detail)
    return store


def get_embedder(request: Request, settings: Settings = Depends(get_settings)) -> VoyageEmbedder:
    return VoyageEmbedder(settings, request.app.state.http)


def _lazy_dependency(request: Request, dependency: Callable[..., Any], *args: Any) -> Any:
    # Plugin dependencies are resolved only when a pipeline is used, but must still
    # honor FastAPI dependency overrides.
    override = request.app.dependency_overrides.get(dependency)
    return override() if override is not None else dependency(request, *args)


def get_pipelines(request: Request, settings: Settings = Depends(get_settings)) -> PipelineRouter:
    def build(pipeline_id: str, definition: PipelineDefinition) -> RagPipeline:
        if definition.type == "atlas":
            return AtlasPipeline(
                pipeline_id, definition, settings,
                _lazy_dependency(request, get_store),
                _lazy_dependency(request, get_embedder, settings),
            )
        clients = getattr(request.app.state, "qdrant_clients", None)
        if clients is None:
            clients = request.app.state.qdrant_clients = {}
        try:
            return build_qdrant_pipeline(pipeline_id, definition, settings, request.app.state.http, clients)
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    return PipelineRouter(settings, build)


def _resolve_pipeline(
    pipelines: PipelineRouter, tenant_id: str | None, requested: str | None = None,
) -> RagPipeline:
    try:
        return pipelines.resolve(tenant_id, requested)
    except UnknownPipelineError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def _pipeline_http_error(error: PipelineError) -> HTTPException:
    if isinstance(error, PipelineBackendError):
        return HTTPException(status_code=502, detail=f"RAG pipeline backend failed: {error}")
    return HTTPException(status_code=422, detail=str(error))


def get_tenant_id(
    x_tenant_id: str | None,
    settings: Settings,
    allowed_tenants: list[str] | None = None,
) -> str:
    tenant_id = x_tenant_id or settings.default_tenant_id
    if not tenant_id or len(tenant_id) > 256:
        raise HTTPException(status_code=400, detail="Invalid tenant ID")
    if allowed_tenants is not None and tenant_id not in allowed_tenants:
        raise HTTPException(status_code=403, detail="API key is not authorized for this tenant")
    return tenant_id


def _requested_top_k(value: Any, default: int) -> int:
    top_k = default if value is None else value
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 50:
        raise HTTPException(status_code=422, detail="top_k must be an integer between 1 and 50")
    return top_k


def _requested_overrides(body: dict[str, Any]) -> RequestOverrides:
    try:
        return RequestOverrides.model_validate(body)
    except ValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def _retrieval_diagnostics(
    body: dict[str, Any], settings: Settings, pipeline: RagPipeline | None = None,
) -> dict[str, Any]:
    defaults = {
        "top_k": settings.retrieval_top_k,
        "rerank_enabled": settings.retrieval_rerank_enabled,
        "hybrid_enabled": settings.retrieval_hybrid_enabled,
        "retrieval_num_candidates": settings.retrieval_num_candidates,
        "retrieval_min_score": (
            pipeline.info.default_min_score if pipeline is not None else settings.retrieval_min_score
        ),
    }
    if pipeline is not None:
        defaults["rerank_enabled"] = defaults["rerank_enabled"] and pipeline.capabilities.rerank
        defaults["hybrid_enabled"] = defaults["hybrid_enabled"] and pipeline.capabilities.hybrid
    return {key: defaults[key] if body.get(key) is None else body[key] for key in defaults}


def _completion_diagnostics(details: dict[str, Any], result: dict[str, Any]) -> None:
    usage = result.get("usage")
    if isinstance(usage, dict):
        details["tokens"] = {
            key: value for key, value in usage.items()
            if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
            and type(value) is int and value >= 0
        }
    choices = result.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        reason = choices[0].get("finish_reason")
        if reason in ("stop", "length", "tool_calls", "content_filter", "function_call"):
            details["finish_reason"] = reason


def _requested_rerank_enabled(value: Any) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise HTTPException(status_code=422, detail="rerank_enabled must be a boolean")
    return value


def _requested_hybrid_enabled(value: Any) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise HTTPException(status_code=422, detail="hybrid_enabled must be a boolean")
    return value


@app.get("/healthz")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics", include_in_schema=False)
async def metrics(
    request: Request, _: None = Depends(require_environment_admin),
) -> Response:
    usage = await run_in_threadpool(request.app.state.operations.model_usage_summary)
    return Response(
        content=request_metrics.prometheus() + usage_prometheus(usage),
        media_type="text/plain; version=0.0.4; charset=utf-8",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/v1/admin/usage")
async def model_usage_summary(
    request: Request, tenant_id: str | None = None,
    _: None = Depends(require_environment_admin),
) -> JSONResponse:
    usage = await run_in_threadpool(request.app.state.operations.model_usage_summary, tenant_id)
    return JSONResponse(
        content={"currency": "USD", "groups": usage},
        headers={"Cache-Control": "no-store"},
    )


@app.get("/v1/admin/monitoring", include_in_schema=False)
async def monitoring_snapshot(_: None = Depends(require_environment_admin)) -> JSONResponse:
    return JSONResponse(
        content=request_metrics.snapshot(),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/", include_in_schema=False)
async def welcome_page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "welcome.html")


@app.get("/favicon.svg", include_in_schema=False)
async def favicon() -> FileResponse:
    return FileResponse(
        Path(__file__).parent / "static" / "favicon.svg",
        media_type="image/svg+xml",
    )


@app.get("/static/pipelines.js", include_in_schema=False)
async def pipelines_script() -> FileResponse:
    return FileResponse(
        Path(__file__).parent / "static" / "pipelines.js",
        media_type="text/javascript",
    )


@app.get("/v1/status", include_in_schema=False)
async def gateway_status(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    status: dict[str, Any] = {
        "status": "ready",
        "application": {"status": "ok", "version": app.version},
        "atlas": {"status": "not_configured"},
        "vector_index": {"status": "unknown", "name": settings.atlas_vector_index},
        "ollama": {
            "status": "unknown",
            "endpoint": _host_label(settings.ollama_base_url),
            "model": settings.ollama_model,
        },
        "mongodb_ai_api": {
            "status": "configured" if settings.mongodb_api_key else "not_configured",
            "endpoint": _host_label(settings.mongodb_api_model_endpoint),
            "model": settings.voyage_embedding_model,
        },
        "authentication": {
            "status": "configured"
            if settings.gateway_api_key or settings.api_key_registry
            else "not_configured"
        },
    }
    # Hybrid retrieval can be enabled per request even when it is not the default,
    # so the Atlas Search index is always reported.
    status["search_index"] = {
        "status": "unknown",
        "name": settings.atlas_search_index,
        "default_enabled": settings.retrieval_hybrid_enabled,
    }

    uses_atlas = _uses_atlas_pipeline(settings)
    store = getattr(request.app.state, "store", None)
    if not uses_atlas:
        status["atlas"] = {"status": "not_used"}
        status["vector_index"]["status"] = "not_used"
        status["search_index"]["status"] = "not_used"
        status["mongodb_ai_api"]["status"] = "not_used"
    elif store is not None or settings.mongodb_uri:
        try:
            store = await _ensure_atlas_store(request.app, settings)
            status["atlas"] = {"status": "connected"}
            index_exists, index_queryable = await run_in_threadpool(store.vector_index_status)
            status["vector_index"]["status"] = (
                "ready" if index_exists and index_queryable else
                "building" if index_exists else "missing"
            )
        except PyMongoError as error:
            status["atlas"] = {"status": "error", "error": type(error).__name__}
            status["vector_index"]["status"] = "unavailable"
            status["search_index"]["status"] = "unavailable"
            logger.warning("Gateway status Atlas check failed (%s)", type(error).__name__)
        else:
            try:
                search_exists, search_queryable = await run_in_threadpool(
                    store.search_index_status
                )
                status["search_index"]["status"] = (
                    "ready" if search_exists and search_queryable else
                    "building" if search_exists else "missing"
                )
            except PyMongoError as error:
                status["search_index"]["status"] = "unavailable"
                logger.warning(
                    "Gateway status Atlas Search check failed (%s)", type(error).__name__
                )
    else:
        status["atlas"] = {"status": request.app.state.atlas_status}
        status["vector_index"]["status"] = "unavailable"
        status["search_index"]["status"] = "unavailable"

    parser = OllamaDocumentParser(
        settings.ollama_base_url,
        settings.ollama_model,
        min(settings.document_parser_timeout_seconds, settings.upstream_timeout_seconds),
    )
    models: list[str] | None = None
    try:
        models = await asyncio.to_thread(parser.list_models)
        matching_model = any(
            model.casefold() == settings.ollama_model.casefold() for model in models
        )
        status["ollama"]["status"] = "connected" if matching_model else "model_missing"
        status["ollama"]["models_discovered"] = len(models)
    except (httpx.HTTPError, ValueError) as error:
        status["ollama"].update({"status": "error", "error": type(error).__name__})
        logger.warning("Gateway status Ollama check failed (%s)", type(error).__name__)
    finally:
        parser.close()

    router = get_pipelines(request, settings)
    items = []
    for entry in router.describe_all():
        if router.definitions[entry["id"]].type == "atlas":
            health = _atlas_pipeline_health(status, settings)
        else:
            health = await _qdrant_pipeline_health(router, entry, models)
        capabilities = entry["capabilities"]
        search_defaults = {
            "hybrid": settings.retrieval_hybrid_enabled and capabilities["hybrid"],
            "rerank": settings.retrieval_rerank_enabled and capabilities["rerank"],
        }
        items.append({**entry, "health": health, "search_defaults": search_defaults})
    status["pipelines"] = {"default": router.default_id, "items": items}

    components = [
        status["ollama"]["status"] == "connected",
        bool(settings.gateway_api_key or settings.api_key_registry),
        *(item["health"]["status"] == "ready" for item in items),
    ]
    if uses_atlas:
        components.append(status["mongodb_ai_api"]["status"] == "configured")
    if not all(components):
        default_health = next(item["health"] for item in items if item["default"])
        status["status"] = "not_ready" if default_health["status"] == "unavailable" else "degraded"
    return status


def _atlas_pipeline_health(status: dict[str, Any], settings: Settings) -> dict[str, Any]:
    vector = status["vector_index"]["status"]
    search = status["search_index"]["status"]
    health = {"atlas": status["atlas"]["status"], "vector_index": vector, "search_index": search}
    if (
        status["atlas"]["status"] != "connected"
        or vector in {"missing", "unavailable"}
        or settings.retrieval_hybrid_enabled and search in {"missing", "unavailable"}
    ):
        return {"status": "unavailable", **health}
    if vector != "ready" or settings.retrieval_hybrid_enabled and search != "ready":
        return {"status": "degraded", **health}
    return {"status": "ready", **health}


async def _qdrant_pipeline_health(
    router: PipelineRouter, entry: dict[str, Any], models: list[str] | None,
) -> dict[str, Any]:
    try:
        health = await router.get(entry["id"]).health()
    except HTTPException as error:
        health = {"status": "unavailable", "error": str(error.detail)}
    if models is None:
        health["embedding_model"] = "unknown"
    elif _model_installed(entry["embedding"]["model"], models):
        health["embedding_model"] = "installed"
    else:
        health["embedding_model"] = "missing"
        health["status"] = "unavailable"
    reranker = entry.get("reranker")
    if reranker:
        if models is None:
            health["rerank_model"] = "unknown"
        elif _model_installed(reranker["model"], models):
            health["rerank_model"] = "installed"
        else:
            health["rerank_model"] = "missing"
            if health["status"] == "ready":
                health["status"] = "degraded"
    return health


@app.get("/readyz")
async def readiness(request: Request) -> JSONResponse:
    settings = get_settings()
    router = get_pipelines(request, settings)
    default_is_atlas = router.definitions[router.default_id].type == "atlas"
    missing_configuration = []
    if default_is_atlas and not settings.mongodb_uri:
        missing_configuration.append("MONGODB_URI")
    if not (settings.gateway_api_key or settings.api_key_registry):
        missing_configuration.append("GATEWAY_API_KEY or API_KEY_REGISTRY")
    if default_is_atlas and not settings.mongodb_api_key:
        missing_configuration.append("MONGODB_API_KEY")
    if missing_configuration:
        logger.warning("Readiness check missing configuration: %s", ", ".join(missing_configuration))
        return JSONResponse(status_code=503, content={"status": "not_ready"})
    if not default_is_atlas:
        try:
            health = await router.get(router.default_id).health()
        except HTTPException as error:
            health = {"status": "unavailable", "error": error.detail}
        if health["status"] != "ready":
            logger.warning("Default RAG pipeline is not ready: %s", health)
            return JSONResponse(status_code=503, content={"status": "not_ready"})
        return JSONResponse(content={"status": "ready"})
    try:
        store = await _ensure_atlas_store(request.app, settings)
        if settings.retrieval_hybrid_enabled:
            index_exists, index_queryable = await run_in_threadpool(store.search_index_status)
            if not index_exists or not index_queryable:
                return JSONResponse(status_code=503, content={"status": "not_ready"})
    except PyMongoError as error:
        logger.warning("Atlas readiness ping failed (%s): %s", type(error).__name__, error)
        logger.debug("Atlas readiness ping details", exc_info=error)
        return JSONResponse(status_code=503, content={"status": "not_ready"})
    return JSONResponse(content={"status": "ready"})


@app.get("/tools/document-loader", include_in_schema=False)
async def document_loader_ui(settings: Settings = Depends(get_settings)) -> FileResponse:
    _require_document_loader(settings)
    return FileResponse(Path(__file__).parent / "static" / "document_loader.html")


@app.get("/tools/evaluation", include_in_schema=False)
async def evaluation_ui() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "evaluation.html")


@app.get("/tools/playground", include_in_schema=False)
async def playground_ui() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "playground.html")


@app.get("/tools/monitoring", include_in_schema=False)
async def monitoring_ui() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "monitoring.html")


@app.get("/tools/environment", include_in_schema=False)
async def environment_ui() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "environment.html")


@app.get("/tools/chunks", include_in_schema=False)
async def chunks_ui() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "chunks.html")


@app.get("/tools/ollama", include_in_schema=False)
async def ollama_ui() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "ollama.html")


@app.get("/v1/admin/environment")
async def read_environment(
    _admin: None = Depends(require_environment_admin),
) -> dict[str, Any]:
    try:
        return settings_response(Settings())
    except (OSError, ValueError) as error:
        logger.exception("Could not read environment configuration")
        raise HTTPException(status_code=500, detail="Could not read environment configuration") from error


@app.post("/v1/admin/environment/gateway-api-key")
async def generate_gateway_api_key(
    _admin: None = Depends(require_environment_admin),
) -> dict[str, str]:
    return {"gateway_api_key": secrets.token_urlsafe(48)}


@app.put("/v1/admin/environment")
async def update_environment(
    body: dict[str, Any],
    _admin: None = Depends(require_environment_admin),
) -> dict[str, Any]:
    settings_updates = body.get("settings", {})
    secrets = body.get("secrets", {})
    clear_secrets = body.get("clear_secrets", [])
    if not isinstance(settings_updates, dict) or not isinstance(secrets, dict):
        raise HTTPException(status_code=422, detail="'settings' and 'secrets' must be objects")
    if not isinstance(clear_secrets, list) or not all(
        isinstance(field, str) for field in clear_secrets
    ):
        raise HTTPException(status_code=422, detail="'clear_secrets' must be an array of names")

    allowed_settings = set(Settings.model_fields) - SECRET_FIELDS
    unknown_settings = set(settings_updates) - allowed_settings
    unknown_secrets = set(secrets) - SECRET_FIELDS
    invalid_clear_secrets = set(clear_secrets) - SECRET_FIELDS
    if unknown_settings or unknown_secrets or invalid_clear_secrets:
        raise HTTPException(
            status_code=422,
            detail={
                "unknown_settings": sorted(unknown_settings),
                "unknown_secrets": sorted(unknown_secrets),
                "invalid_clear_secrets": sorted(invalid_clear_secrets),
            },
        )
    if any(not isinstance(value, str) for value in secrets.values()):
        raise HTTPException(status_code=422, detail="Secret values must be strings")

    candidate_values = Settings().model_dump()
    candidate_values.update(settings_updates)
    for field, value in secrets.items():
        if value:
            candidate_values[field] = value
    for field in clear_secrets:
        candidate_values[field] = ""

    try:
        updated_settings = Settings.model_validate(candidate_values)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if not updated_settings.gateway_api_key:
        raise HTTPException(
            status_code=422,
            detail="GATEWAY_API_KEY cannot be cleared while environment administration is enabled",
        )

    try:
        saved_path = save_settings(updated_settings)
    except OSError as error:
        logger.exception("Could not persist environment configuration")
        raise HTTPException(status_code=500, detail="Could not persist environment configuration") from error
    logger.info("Environment configuration saved to %s; restart required to apply changes", saved_path)
    return {"saved": True, "restart_required": True, **settings_response(updated_settings)}


@app.get("/v1/admin/ollama/models")
async def admin_ollama_models(
    request: Request,
    settings: Settings = Depends(get_settings),
    _admin: None = Depends(require_environment_admin),
) -> dict[str, Any]:
    return await _ollama_admin_request(request, settings, "GET", "tags")


@app.get("/v1/admin/ollama/running")
async def admin_ollama_running(
    request: Request,
    settings: Settings = Depends(get_settings),
    _admin: None = Depends(require_environment_admin),
) -> dict[str, Any]:
    return await _ollama_admin_request(request, settings, "GET", "ps")


@app.get("/v1/admin/ollama/version")
async def admin_ollama_version(
    request: Request,
    settings: Settings = Depends(get_settings),
    _admin: None = Depends(require_environment_admin),
) -> dict[str, Any]:
    return await _ollama_admin_request(request, settings, "GET", "version")


@app.post("/v1/admin/ollama/pull")
async def admin_ollama_pull(
    body: OllamaModelRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
    _admin: None = Depends(require_environment_admin),
) -> dict[str, Any]:
    return await _ollama_admin_request(
        request, settings, "POST", "pull", {"name": body.model, "stream": False}
    )


@app.post("/v1/admin/ollama/delete")
async def admin_ollama_delete(
    body: OllamaModelRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
    _admin: None = Depends(require_environment_admin),
) -> dict[str, Any]:
    return await _ollama_admin_request(request, settings, "DELETE", "delete", {"name": body.model})


@app.post("/v1/admin/ollama/copy")
async def admin_ollama_copy(
    body: OllamaCopyModelRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
    _admin: None = Depends(require_environment_admin),
) -> dict[str, Any]:
    return await _ollama_admin_request(
        request,
        settings,
        "POST",
        "copy",
        {"source": body.source, "destination": body.destination},
    )


@app.post("/v1/admin/ollama/context")
async def admin_ollama_context_variant(
    body: OllamaContextVariantRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
    _admin: None = Depends(require_environment_admin),
) -> dict[str, Any]:
    name = body.name or f"{body.model}-ctx{body.context_size}"
    modelfile = f"FROM {body.model}\nPARAMETER num_ctx {body.context_size}\n"
    return await _ollama_admin_request(
        request,
        settings,
        "POST",
        "create",
        {"name": name, "modelfile": modelfile, "stream": False},
    )


@app.post("/v1/admin/ollama/show")
async def admin_ollama_show(
    body: OllamaModelRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
    _admin: None = Depends(require_environment_admin),
) -> dict[str, Any]:
    return await _ollama_admin_request(
        request, settings, "POST", "show", {"model": body.model}
    )


@app.post("/v1/admin/ollama/stop")
async def admin_ollama_stop(
    body: OllamaModelRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
    _admin: None = Depends(require_environment_admin),
) -> dict[str, Any]:
    return await _ollama_admin_request(
        request,
        settings,
        "POST",
        "generate",
        {"model": body.model, "keep_alive": 0},
    )


@app.get("/v1/document-loader/models")
async def list_document_parser_models(
    settings: Settings = Depends(get_settings),
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> dict[str, Any]:
    require_tool_api_key(credentials, settings)
    _require_document_loader(settings)
    parser = OllamaDocumentParser(
        settings.ollama_base_url,
        settings.document_parser_model,
        settings.document_parser_timeout_seconds,
    )
    try:
        models = await asyncio.to_thread(parser.list_models)
    except httpx.HTTPError as error:
        raise HTTPException(status_code=502, detail=f"Could not query Ollama: {error}") from error
    finally:
        parser.close()
    return {"configured_model": settings.document_parser_model, "models": models}


@app.post("/v1/document-loader/preview")
async def preview_document(
    file: UploadFile = File(...),
    model: str | None = Form(default=None),
    _allowed_tenants: list[str] | None = Depends(require_tool_api_key),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    _require_document_loader(settings)
    filename = Path(file.filename or "").name
    extension = Path(filename).suffix.casefold()
    if extension not in SUPPORTED_EXTENSIONS:
        await file.close()
        raise HTTPException(status_code=415, detail="Unsupported document type")

    content = await file.read(MAX_SOURCE_FILE_BYTES + 1)
    await file.close()
    if len(content) > MAX_SOURCE_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Document exceeds the 50 MiB upload limit")

    parser = OllamaDocumentParser(
        settings.ollama_base_url,
        model or settings.document_parser_model,
        settings.document_parser_timeout_seconds,
    )
    try:
        if extension in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
            available_models = await asyncio.to_thread(parser.list_models)
            matching_model = next(
                (available for available in available_models if available.casefold() == parser.model.casefold()),
                None,
            )
            if matching_model is None:
                raise HTTPException(
                    status_code=422,
                    detail=f"Parser model {parser.model!r} is not available in Ollama",
                )
            parser.model = matching_model
        with tempfile.TemporaryDirectory(prefix="rag-gateway-preview-") as directory:
            path = Path(directory) / f"preview{extension}"
            await asyncio.to_thread(path.write_bytes, content)
            try:
                extracted_text = await asyncio.to_thread(parser.extract, path)
            except httpx.HTTPError as error:
                logger.warning(
                    "Document preview OCR service failed: extension=%s error=%s",
                    extension,
                    type(error).__name__,
                )
                raise HTTPException(
                    status_code=502,
                    detail="The configured Ollama OCR service could not parse this document",
                ) from error
            except Exception as error:
                logger.exception("Document preview parsing failed: extension=%s", extension)
                raise HTTPException(
                    status_code=422,
                    detail=f"Could not extract text from {filename!r}: {type(error).__name__}",
                ) from error
    except HTTPException:
        raise
    except (httpx.HTTPError, ValueError, KeyError) as error:
        raise HTTPException(status_code=502, detail="Could not query Ollama for parser models") from error
    finally:
        parser.close()

    if not extracted_text.strip():
        raise HTTPException(status_code=422, detail="No text could be extracted from this document")
    if len(extracted_text) > settings.max_document_chars:
        raise HTTPException(
            status_code=413,
            detail="Extracted text exceeds MAX_DOCUMENT_CHARS",
        )
    return {
        "filename": filename,
        "extension": extension,
        "characters": len(extracted_text),
        "text": extracted_text,
    }


async def _queue_document_loader_job(
    *,
    directory: Path,
    tenant_id: str,
    recursive: bool,
    include_extensions: frozenset[str] | None,
    exclude_extensions: frozenset[str],
    model: str | None,
    request: Request,
    settings: Settings,
    pipeline: RagPipeline,
    cleanup_directory: bool = False,
    file_paths: tuple[str, ...] | None = None,
    folder_sync_root: str | None = None,
    folder_manifest: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    tasks: set[asyncio.Task[Any]] = request.app.state.document_loader_tasks
    if sum(not task.done() for task in tasks) >= settings.document_loader_max_active_jobs:
        raise HTTPException(status_code=429, detail="Maximum active document-loader jobs reached")

    parser = OllamaDocumentParser(
        settings.ollama_base_url,
        model or settings.document_parser_model,
        settings.document_parser_timeout_seconds,
    )
    try:
        available_models = await asyncio.to_thread(parser.list_models)
    except httpx.HTTPError as error:
        parser.close()
        raise HTTPException(status_code=502, detail=f"Could not query Ollama: {error}") from error
    matching_model = next(
        (available for available in available_models if available.casefold() == parser.model.casefold()),
        None,
    )
    if matching_model is None:
        parser.close()
        raise HTTPException(
            status_code=422,
            detail=f"Parser model {parser.model!r} is not available in Ollama",
        )
    parser.model = matching_model

    job_id = uuid4().hex
    job: dict[str, Any] = {
        "job_id": job_id,
        "status": "queued",
        "created_at": datetime.now(UTC).isoformat(),
        "directory": "browser upload" if cleanup_directory else str(directory),
        "tenant_id": tenant_id,
        "pipeline": pipeline.id,
        "model": parser.model,
        "recursive": recursive,
        "include_extensions": sorted(include_extensions) if include_extensions else None,
        "exclude_extensions": sorted(exclude_extensions),
        "discovered": 0,
        "eligible": 0,
        "skipped": 0,
        "unchanged": 0,
        "processed": 0,
        "succeeded": 0,
        "failed": 0,
        "deleted_missing_documents": 0,
        "folder_sync_root": folder_sync_root,
        "current_file": None,
        "files": [],
        "errors": [],
        "events": [{"stage": "queued", "message": "Job queued"}],
    }
    operations: OperationsStore = request.app.state.operations
    operations.save_job(job)

    async def ingest_parsed_document(document: ParsedDocument) -> dict[str, Any]:
        chunks = chunk_text(document.text, settings.chunk_size, settings.chunk_overlap)
        count = await pipeline.index_document(
            document.tenant_id,
            document.document_id,
            chunks,
            document.metadata,
            document.source_file_sha256,
        )
        return {"chunks_upserted": count}

    async def should_skip_unchanged(document_id: str, source_hash: str) -> bool:
        return await pipeline.document_is_current(tenant_id, document_id, source_hash, parser.model)

    def update_progress(event: dict[str, Any]) -> None:
        job.update({key: value for key, value in event.items() if key != "message"})
        job["status"] = event["stage"]
        job["events"].append(event)
        if event["stage"] in {"succeeded", "file_failed", "unchanged"}:
            outcome: dict[str, Any] = {
                "file": event.get("current_file", ""),
                "status": {
                    "succeeded": "succeeded",
                    "file_failed": "failed",
                    "unchanged": "unchanged",
                }[event["stage"]],
            }
            if "chunks_upserted" in event:
                outcome["chunks_upserted"] = event["chunks_upserted"]
            if "error" in event:
                outcome["error"] = event["error"]
            job["files"].append(outcome)
        if len(job["events"]) > 250:
            del job["events"][:-250]
        operations.save_job(job)

    async def run_job() -> None:
        job["status"] = "running"
        operations.save_job(job)
        try:
            summary = await load_directory(
                LoaderOptions(
                    directory=directory,
                    tenant_id=tenant_id,
                    recursive=recursive,
                    include_extensions=include_extensions,
                    exclude_extensions=exclude_extensions,
                    file_paths=file_paths,
                ),
                parser,
                ingest_parsed_document,
                update_progress,
                settings.max_document_chars,
                should_skip_unchanged=should_skip_unchanged,
            )
            job.update(asdict(summary))
            job["directory"] = "browser upload" if cleanup_directory else str(directory)
            job["tenant_id"] = tenant_id
            job["pipeline"] = pipeline.id
            job["model"] = parser.model
            if folder_sync_root is not None:
                if summary.status == "completed" and summary.failed == 0:
                    deleted = await pipeline.delete_missing_folder_documents(
                        tenant_id,
                        folder_sync_root,
                        folder_manifest or (),
                    )
                    job["deleted_missing_documents"] = deleted
                    job["events"].append(
                        {
                            "stage": "folder_sync",
                            "message": f"Removed {deleted} missing document(s) from folder {folder_sync_root}",
                        }
                    )
                else:
                    job["events"].append(
                        {
                            "stage": "folder_sync_skipped",
                            "message": "Folder removals were not applied because ingestion did not complete successfully",
                        }
                    )
            job["events"] = job["events"][-250:]
        except asyncio.CancelledError:
            persisted_job = operations.get_job(job_id)
            if persisted_job is not None and persisted_job["status"] == "cancelled":
                job.update(persisted_job)
            else:
                job["status"] = "interrupted"
                job["events"].append(
                    {"stage": "interrupted", "message": "Gateway stopped before this job completed"}
                )
            raise
        except Exception as error:  # noqa: BLE001
            job["status"] = "failed"
            job["failed"] += 1
            job["errors"].append({"file": "", "error": str(error)})
            job["events"].append({"stage": "failed", "message": str(error)})
        finally:
            try:
                operations.save_job(job)
            finally:
                parser.close()
                if cleanup_directory:
                    await asyncio.to_thread(shutil.rmtree, directory, True)

    with usage_tenant(tenant_id):
        task = asyncio.create_task(run_job())
    tasks.add(task)
    job_tasks: dict[str, asyncio.Task[Any]] = request.app.state.document_loader_job_tasks
    job_tasks[job_id] = task

    def remove_task(completed_task: asyncio.Task[Any]) -> None:
        tasks.discard(completed_task)
        if job_tasks.get(job_id) is completed_task:
            job_tasks.pop(job_id, None)

    task.add_done_callback(remove_task)
    return {"job_id": job_id, "status": job["status"], "status_url": f"/v1/document-loader/jobs/{job_id}"}


@app.post("/v1/document-loader/jobs", status_code=202)
async def start_document_loader_job(
    body: DocumentLoaderRequest,
    request: Request,
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
    settings: Settings = Depends(get_settings),
    pipelines: PipelineRouter = Depends(get_pipelines),
) -> dict[str, Any]:
    _require_document_loader(settings)
    if allowed_tenants is not None and body.tenant_id not in allowed_tenants:
        raise HTTPException(status_code=403, detail="API key is not authorized for this tenant")
    directory = _resolve_loader_directory(body.directory, settings.document_loader_roots)
    try:
        include_extensions = normalize_extensions(body.include_extensions)
        exclude_extensions = (
            normalize_extensions(body.exclude_extensions, validate_supported=False)
            if body.exclude_extensions
            else ()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return await _queue_document_loader_job(
        directory=directory,
        tenant_id=body.tenant_id,
        recursive=body.recursive,
        include_extensions=include_extensions,
        exclude_extensions=exclude_extensions,
        model=body.model,
        request=request,
        settings=settings,
        pipeline=_resolve_pipeline(pipelines, body.tenant_id, body.pipeline),
    )


@app.post("/v1/document-loader/uploads", status_code=202)
async def upload_document_loader_files(
    request: Request,
    files: list[UploadFile] = File(...),
    relative_paths: str = Form(default="[]"),
    tenant_id: str = Form(default="default", min_length=1, max_length=256),
    model: str = Form(default=""),
    include_extensions: str = Form(default=""),
    exclude_extensions: str = Form(default=""),
    sync_folder: bool = Form(default=False),
    pipeline: str = Form(default="", max_length=64),
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
    settings: Settings = Depends(get_settings),
    pipelines: PipelineRouter = Depends(get_pipelines),
) -> dict[str, Any]:
    _require_document_loader(settings)
    if allowed_tenants is not None and tenant_id not in allowed_tenants:
        raise HTTPException(status_code=403, detail="API key is not authorized for this tenant")
    selected_pipeline = _resolve_pipeline(pipelines, tenant_id, pipeline or None)
    tasks: set[asyncio.Task[Any]] = request.app.state.document_loader_tasks
    if sum(not task.done() for task in tasks) >= settings.document_loader_max_active_jobs:
        raise HTTPException(status_code=429, detail="Maximum active document-loader jobs reached")
    if not files:
        raise HTTPException(status_code=422, detail="Select at least one file")
    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(status_code=413, detail=f"Upload is limited to {MAX_UPLOAD_FILES} files")
    try:
        submitted_paths = json.loads(relative_paths)
    except json.JSONDecodeError as error:
        raise HTTPException(status_code=422, detail="relative_paths must be a JSON array") from error
    if (
        not isinstance(submitted_paths, list)
        or len(submitted_paths) != len(files)
        or not all(isinstance(path, str) for path in submitted_paths)
    ):
        raise HTTPException(
            status_code=422,
            detail="relative_paths must contain one path for each uploaded file",
        )
    try:
        include_filter = normalize_extensions(
            [extension for extension in include_extensions.split(",") if extension.strip()]
            if include_extensions.strip()
            else None
        )
        exclude_filter = (
            normalize_extensions(
                [extension for extension in exclude_extensions.split(",") if extension.strip()],
                validate_supported=False,
            )
            if exclude_extensions.strip()
            else frozenset()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    temporary_directory = Path(tempfile.mkdtemp(prefix="rag-gateway-upload-"))
    total_bytes = 0
    seen_paths: set[str] = set()
    try:
        for upload, submitted_path in zip(files, submitted_paths, strict=True):
            normalized_path = submitted_path.replace("\\", "/")
            relative_path = PurePosixPath(normalized_path)
            if (
                not normalized_path
                or relative_path.is_absolute()
                or any(part in {"", ".", ".."} for part in normalized_path.split("/"))
                or "\x00" in normalized_path
                or len(normalized_path) > 512
            ):
                raise HTTPException(status_code=422, detail="Upload contains an invalid relative path")
            normalized_key = relative_path.as_posix()
            if normalized_key in seen_paths:
                raise HTTPException(status_code=422, detail="Upload contains duplicate relative paths")
            seen_paths.add(normalized_key)
            destination = temporary_directory.joinpath(*relative_path.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            file_bytes = 0
            with destination.open("wb") as destination_file:
                while chunk := await upload.read(1024 * 1024):
                    file_bytes += len(chunk)
                    total_bytes += len(chunk)
                    if file_bytes > MAX_SOURCE_FILE_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"{normalized_key} exceeds the 50 MiB per-file limit",
                        )
                    if total_bytes > MAX_UPLOAD_TOTAL_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail="Upload exceeds the 200 MiB total limit",
                        )
                    await asyncio.to_thread(destination_file.write, chunk)
            await upload.close()
    except BaseException:
        await asyncio.to_thread(shutil.rmtree, temporary_directory, True)
        raise

    folder_sync_root: str | None = None
    if sync_folder:
        path_parts = [PurePosixPath(path).parts for path in seen_paths]
        roots = {parts[0] for parts in path_parts if len(parts) >= 2}
        if any(len(parts) < 2 for parts in path_parts) or len(roots) != 1:
            await asyncio.to_thread(shutil.rmtree, temporary_directory, True)
            raise HTTPException(
                status_code=422,
                detail="Folder synchronization requires every file to share one uploaded folder root",
            )
        folder_sync_root = next(iter(roots))

    try:
        return await _queue_document_loader_job(
            directory=temporary_directory,
            tenant_id=tenant_id,
            recursive=True,
            include_extensions=include_filter,
            exclude_extensions=exclude_filter,
            model=model or None,
            request=request,
            settings=settings,
            pipeline=selected_pipeline,
            cleanup_directory=True,
            folder_sync_root=folder_sync_root,
            folder_manifest=tuple(sorted(seen_paths)) if folder_sync_root is not None else None,
        )
    except BaseException:
        await asyncio.to_thread(shutil.rmtree, temporary_directory, True)
        raise


@app.get("/v1/document-loader/jobs/{job_id}")
async def get_document_loader_job(
    job_id: str,
    request: Request,
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
) -> dict[str, Any]:
    operations: OperationsStore = request.app.state.operations
    job = operations.get_job(job_id, allowed_tenants)
    if job is None:
        raise HTTPException(status_code=404, detail="Loader job not found")
    return job


@app.get("/v1/document-loader/jobs")
async def list_document_loader_jobs(
    request: Request,
    limit: int = 50,
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
) -> dict[str, Any]:
    if not 1 <= limit <= 100:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 100")
    operations: OperationsStore = request.app.state.operations
    return {"jobs": operations.list_jobs(allowed_tenants, limit)}


@app.post("/v1/document-loader/jobs/{job_id}/cancel")
async def cancel_document_loader_job(
    job_id: str,
    request: Request,
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
) -> dict[str, str]:
    operations: OperationsStore = request.app.state.operations
    job = operations.get_job(job_id, allowed_tenants)
    if job is None:
        raise HTTPException(status_code=404, detail="Loader job not found")
    task: asyncio.Task[Any] | None = request.app.state.document_loader_job_tasks.get(job_id)
    if task is None or task.done():
        raise HTTPException(status_code=409, detail="Loader job is not currently running")
    job["status"] = "cancelled"
    job["events"].append({"stage": "cancelled", "message": "Job cancelled by request"})
    operations.save_job(job)
    task.cancel()
    return {"job_id": job_id, "status": "cancelled"}


@app.post("/v1/document-loader/jobs/{job_id}/retry", status_code=202)
async def retry_failed_document_loader_files(
    job_id: str,
    request: Request,
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
    settings: Settings = Depends(get_settings),
    pipelines: PipelineRouter = Depends(get_pipelines),
) -> dict[str, Any]:
    _require_document_loader(settings)
    operations: OperationsStore = request.app.state.operations
    job = operations.get_job(job_id, allowed_tenants)
    if job is None:
        raise HTTPException(status_code=404, detail="Loader job not found")
    if job["status"] not in {"completed_with_errors", "failed"}:
        raise HTTPException(status_code=409, detail="Wait for the loader job to finish before retrying")
    failed_files = [
        file["file"] for file in job.get("files", []) if file.get("status") == "failed"
    ]
    if not failed_files:
        raise HTTPException(status_code=409, detail="This job has no failed files to retry")
    if job["directory"] == "browser upload":
        raise HTTPException(
            status_code=409,
            detail="Uploaded source files are temporary; select and upload the failed files again",
        )
    directory = _resolve_loader_directory(Path(job["directory"]), settings.document_loader_roots)
    for failed_file in failed_files:
        relative_path = PurePosixPath(failed_file)
        if (
            relative_path.is_absolute()
            or any(part in {"", ".", ".."} for part in relative_path.parts)
            or "\x00" in failed_file
        ):
            raise HTTPException(status_code=409, detail="Stored failed-file path is invalid")
        source = directory.joinpath(*relative_path.parts).resolve()
        if not source.is_relative_to(directory) or not source.is_file():
            raise HTTPException(
                status_code=409,
                detail=f"Failed source file is no longer available: {failed_file}",
            )
    return await _queue_document_loader_job(
        directory=directory,
        tenant_id=job["tenant_id"],
        recursive=job["recursive"],
        include_extensions=(
            frozenset(job["include_extensions"]) if job["include_extensions"] else None
        ),
        exclude_extensions=frozenset(job["exclude_extensions"]),
        model=job["model"],
        request=request,
        settings=settings,
        pipeline=_resolve_pipeline(pipelines, job["tenant_id"], job.get("pipeline")),
        file_paths=tuple(failed_files),
    )


@app.delete("/v1/document-loader/jobs")
async def clear_document_loader_history(
    request: Request,
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
) -> dict[str, int]:
    operations: OperationsStore = request.app.state.operations
    deleted = operations.clear_completed_jobs(allowed_tenants)
    return {"deleted_jobs": deleted}


@app.get("/v1/models", dependencies=[Depends(require_api_key)])
async def list_models(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": settings.public_model_name,
                "object": "model",
                "created": 0,
                "owned_by": "local-rag-gateway",
            }
        ],
    }


@app.get("/v1", dependencies=[Depends(require_api_key)])
async def api_root(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    return {
        "object": "gateway",
        "name": app.title,
        "model": settings.public_model_name,
        "models_url": "/v1/models",
        "ollama_models_url": "/v1/api/tags",
        "chat_completions_url": "/v1/chat/completions",
    }


@app.get("/v1/api/tags", dependencies=[Depends(require_api_key)])
async def list_ollama_compatible_models(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    model_name = settings.public_model_name
    return {
        "models": [
            {
                "name": model_name,
                "model": model_name,
                "modified_at": "1970-01-01T00:00:00Z",
                "size": 0,
                "digest": "",
                "details": {
                    "format": "api",
                    "family": "rag-gateway",
                    "families": [],
                    "parameter_size": "remote",
                    "quantization_level": "n/a",
                },
            }
        ]
    }


@app.get("/v1/api/ps", dependencies=[Depends(require_api_key)])
async def list_ollama_running_models() -> dict[str, list[Any]]:
    return {"models": []}


@app.get("/v1/api/version", dependencies=[Depends(require_api_key)])
async def ollama_compatible_version() -> dict[str, str]:
    return {"version": app.version}


@app.post("/v1/ingest", response_model=IngestResult)
async def ingest_document(
    body: IngestDocument,
    allowed_tenants: list[str] | None = Depends(require_api_key),
    settings: Settings = Depends(get_settings),
    pipelines: PipelineRouter = Depends(get_pipelines),
) -> IngestResult:
    if allowed_tenants is not None and body.tenant_id not in allowed_tenants:
        raise HTTPException(status_code=403, detail="API key is not authorized for this tenant")
    if len(body.text) > settings.max_document_chars:
        raise HTTPException(status_code=413, detail="Document exceeds MAX_DOCUMENT_CHARS")
    pipeline = _resolve_pipeline(pipelines, body.tenant_id, body.pipeline)
    chunks = chunk_text(body.text, settings.chunk_size, settings.chunk_overlap)
    try:
        count = await pipeline.index_document(body.tenant_id, body.document_id, chunks, body.metadata)
    except PipelineCapabilityError as error:
        raise _pipeline_http_error(error) from error
    except (httpx.HTTPError, RuntimeError, PyMongoError) as error:
        raise HTTPException(status_code=502, detail=f"Ingestion failed: {error}") from error
    return IngestResult(
        document_id=body.document_id,
        tenant_id=body.tenant_id,
        chunks_upserted=count,
        pipeline=pipeline.id,
    )


def _requested_pipeline(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str) or len(value) > 64:
        raise HTTPException(status_code=422, detail="pipeline must be a pipeline identifier string")
    return value


def _chunk_tenant(tenant_id: str, allowed_tenants: list[str] | None) -> str:
    if not tenant_id or len(tenant_id) > 256:
        raise HTTPException(status_code=400, detail="Invalid tenant ID")
    if allowed_tenants is not None and tenant_id not in allowed_tenants:
        raise HTTPException(status_code=403, detail="API key is not authorized for this tenant")
    return tenant_id


async def _pipeline_call(awaitable: Any) -> Any:
    try:
        return await awaitable
    except PipelineError as error:
        raise _pipeline_http_error(error) from error


@app.delete(
    "/v1/documents/{document_id:path}",
)
async def delete_document(
    document_id: str,
    x_tenant_id: str | None = Header(default=None),
    pipeline: str | None = None,
    allowed_tenants: list[str] | None = Depends(require_api_key),
    settings: Settings = Depends(get_settings),
    pipelines: PipelineRouter = Depends(get_pipelines),
) -> dict[str, int]:
    tenant_id = get_tenant_id(x_tenant_id, settings, allowed_tenants)
    selected = _resolve_pipeline(pipelines, tenant_id, _requested_pipeline(pipeline))
    deleted = await _pipeline_call(selected.delete_document(tenant_id, document_id))
    return {"deleted_chunks": deleted}


@app.get("/v1/pipelines")
async def list_rag_pipelines(
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
    pipelines: PipelineRouter = Depends(get_pipelines),
) -> dict[str, Any]:
    bindings = {
        tenant_id: pipeline_id
        for tenant_id, pipeline_id in pipelines.settings.tenant_pipelines.items()
        if allowed_tenants is None or tenant_id in allowed_tenants
    }
    return {"default": pipelines.default_id, "pipelines": pipelines.describe_all(), "tenant_bindings": bindings}


@app.get("/v1/chunks/tenants")
async def list_chunk_tenants(
    pipeline: str | None = None,
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
    pipelines: PipelineRouter = Depends(get_pipelines),
) -> dict[str, Any]:
    selected = _resolve_pipeline(pipelines, None, _requested_pipeline(pipeline))
    statistics = await _pipeline_call(selected.list_tenant_statistics(allowed_tenants))
    return {"pipeline": selected.id, "tenants": statistics}


@app.get("/v1/chunks/documents")
async def list_chunk_documents(
    tenant_id: str,
    pipeline: str | None = None,
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
    pipelines: PipelineRouter = Depends(get_pipelines),
) -> dict[str, Any]:
    _chunk_tenant(tenant_id, allowed_tenants)
    selected = _resolve_pipeline(pipelines, tenant_id, _requested_pipeline(pipeline))
    documents = await _pipeline_call(selected.list_documents(tenant_id))
    return {"tenant_id": tenant_id, "pipeline": selected.id, "documents": documents}


@app.delete("/v1/chunks/documents/{document_id:path}")
async def delete_chunk_document(
    document_id: str,
    tenant_id: str,
    pipeline: str | None = None,
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
    pipelines: PipelineRouter = Depends(get_pipelines),
) -> dict[str, int]:
    _chunk_tenant(tenant_id, allowed_tenants)
    selected = _resolve_pipeline(pipelines, tenant_id, _requested_pipeline(pipeline))
    deleted = await _pipeline_call(selected.delete_document(tenant_id, document_id))
    return {"deleted_chunks": deleted}


@app.delete("/v1/chunks/tenant")
async def delete_chunk_tenant(
    tenant_id: str,
    pipeline: str | None = None,
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
    pipelines: PipelineRouter = Depends(get_pipelines),
) -> dict[str, int]:
    _chunk_tenant(tenant_id, allowed_tenants)
    selected = _resolve_pipeline(pipelines, tenant_id, _requested_pipeline(pipeline))
    deleted = await _pipeline_call(selected.delete_tenant(tenant_id))
    return {"deleted_chunks": deleted}


@app.post("/v1/retrieve")
async def retrieve(
    body: dict[str, Any],
    request: Request,
    x_tenant_id: str | None = Header(default=None),
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
    settings: Settings = Depends(get_settings),
    pipelines: PipelineRouter = Depends(get_pipelines),
) -> dict[str, Any]:
    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        raise HTTPException(status_code=422, detail="query must be a non-empty string")
    tenant_id = get_tenant_id(x_tenant_id, settings, allowed_tenants)
    top_k = _requested_top_k(body.get("top_k"), settings.retrieval_top_k)
    rerank_enabled = _requested_rerank_enabled(body.get("rerank_enabled"))
    hybrid_enabled = _requested_hybrid_enabled(body.get("hybrid_enabled"))
    overrides = _requested_overrides(body)
    pipeline = _resolve_pipeline(pipelines, tenant_id, _requested_pipeline(body.get("pipeline")))
    diagnostics = request.scope.setdefault("state", {}).setdefault("diagnostics", {})
    diagnostics.update({"pipeline": pipeline.id, "pipeline_type": pipeline.info.type,
                        "retrieval_options": _retrieval_diagnostics(body, settings, pipeline),
                        "query_chars": min(len(query), settings.max_query_chars)})
    try:
        async with request_stage(request.scope, "retrieval"):
            sources = await retrieve_sources(
                pipeline,
                query[: settings.max_query_chars],
                tenant_id,
                settings,
                top_k,
                rerank_enabled,
                hybrid_enabled,
                overrides.retrieval_num_candidates,
                overrides.retrieval_min_score,
            )
    except PipelineCapabilityError as error:
        raise _pipeline_http_error(error) from error
    except (httpx.HTTPError, RuntimeError, PyMongoError) as error:
        raise HTTPException(status_code=502, detail=f"Retrieval failed: {error}") from error
    diagnostics["source_count"] = len(sources)
    return {"pipeline": pipeline.id, "data": sources}


async def _evaluation_completion(
    request: Request,
    settings: Settings,
    payload: dict[str, Any],
    tenant_id: str,
    operation: str,
    parse: Callable[[str], _CompletionResult],
) -> _CompletionResult:
    usage: Any = None
    outcome = "error"
    try:
        async with request_stage(request.scope, "ollama"):
            annotate_model_span("ollama", operation, settings.ollama_model)
            response = await request.app.state.http.post(
                f"{settings.ollama_base_url.rstrip('/')}/chat/completions",
                json=payload,
                headers=trace_headers(),
            )
            response.raise_for_status()
            try:
                data = response.json()
            except ValueError as error:
                raise HTTPException(status_code=502, detail="Ollama returned invalid JSON") from error
            if not isinstance(data, dict):
                raise HTTPException(status_code=502, detail="Ollama returned an unexpected response")
            usage = data.get("usage")
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise RuntimeError("Invalid Ollama completion")
            message = choices[0].get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("Empty Ollama completion")
            parsed = parse(content.strip())
            outcome = "success"
            return parsed
    finally:
        await persist_model_usage(
            "ollama", operation, settings.ollama_model, usage, outcome, tenant_id=tenant_id,
        )


async def _evaluate_answer_quality(
    request: Request,
    settings: Settings,
    tenant_id: str,
    query: str,
    expected_answer: str,
    sources: list[dict[str, Any]],
    temperature: float | None,
) -> dict[str, Any]:
    if any(not isinstance(source.get("text"), str) for source in sources):
        raise RuntimeError("Retrieved source has no text")
    messages = add_rag_system_message([{"role": "user", "content": query}], sources)
    generation_payload = _chat_payload({"temperature": temperature}, messages, settings)
    answer = await _evaluation_completion(
        request, settings, generation_payload, tenant_id, "generation", str,
    )
    citations = citation_statistics(answer, len(sources))
    payload = _chat_payload(
        {"temperature": 0.0, "response_format": {"type": "json_object"}},
        judge_messages(query, expected_answer, answer, sources),
        settings,
    )
    def parse_judgment(content: str) -> AnswerJudgment:
        try:
            judgment = AnswerJudgment.model_validate_json(content)
        except ValidationError as error:
            raise HTTPException(
                status_code=502, detail="Ollama returned an invalid evaluation judgment"
            ) from error
        if citations["valid"] and judgment.citation_support is None:
            raise HTTPException(status_code=502, detail="Ollama returned an invalid evaluation judgment")
        return judgment

    judgment = await _evaluation_completion(
        request, settings, payload, tenant_id, "evaluation_judge", parse_judgment,
    )
    scores = judgment.model_dump()
    if not citations["valid"]:
        scores["citation_support"] = None
        if scores["citation_coverage"] is not None:
            scores["citation_coverage"] = 0.0
    return {"answer": answer, "citations": citations, **scores}


@app.post("/v1/evaluations/retrieval")
async def evaluate_retrieval(
    body: RetrievalEvaluationRequest,
    request: Request,
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
    settings: Settings = Depends(get_settings),
    pipelines: PipelineRouter = Depends(get_pipelines),
) -> dict[str, Any]:
    tenant_id = get_tenant_id(body.tenant_id, settings, allowed_tenants)
    pipeline = _resolve_pipeline(pipelines, tenant_id, body.pipeline)
    diagnostics = request.scope.setdefault("state", {}).setdefault("diagnostics", {})
    diagnostics.update({"pipeline": pipeline.id, "pipeline_type": pipeline.info.type,
                        "retrieval_options": _retrieval_diagnostics(body.model_dump(), settings, pipeline),
                        "case_count": len(body.cases), "cases_completed": 0, "case_timings": []})
    try:
        rerank_enabled, hybrid_enabled = pipeline.resolve_options(
            body.rerank_enabled, body.hybrid_enabled,
            settings.retrieval_rerank_enabled, settings.retrieval_hybrid_enabled,
        )
    except PipelineCapabilityError as error:
        raise _pipeline_http_error(error) from error
    run_name = (
        f"tenant={tenant_id} | rerank={'on' if rerank_enabled else 'off'} "
        f"| hybrid={'on' if hybrid_enabled else 'off'}"
    )
    if len(pipelines.ids) > 1:
        run_name += f" | pipeline={pipeline.id}"
    if body.answer_quality:
        run_name += " | answer-quality=on"
    cases = []
    cases_with_hits = 0
    matched_relevant_documents = 0
    expected_document_count = 0
    reciprocal_rank_sum = 0.0
    latency_sum = 0.0

    for case in body.cases:
        query = case.query.strip()
        query = query[: settings.max_query_chars]
        expected = set(case.expected_document_ids)
        expected_document_count += len(expected)
        started_at = asyncio.get_running_loop().time()
        previous_timings = dict(diagnostics.get("stage_durations_ms", {}))
        previous_stage_counts = dict(diagnostics.get("stage_counts", {}))
        case_completed = False
        try:
            async with request_stage(request.scope, "retrieval"):
                sources = await pipeline.retrieve(
                    tenant_id,
                    query,
                    body.top_k,
                    rerank_enabled=rerank_enabled,
                    hybrid_enabled=hybrid_enabled,
                    retrieval_num_candidates=body.retrieval_num_candidates,
                    retrieval_min_score=body.retrieval_min_score,
                )
            latency_ms = (asyncio.get_running_loop().time() - started_at) * 1000
            quality = None
            if body.answer_quality:
                if case.expected_answer is None:
                    raise RuntimeError("Missing expected answer")
                quality = await _evaluate_answer_quality(
                    request, settings, tenant_id, query, case.expected_answer, sources,
                    body.temperature,
                )
            case_completed = True
        except (httpx.HTTPError, RuntimeError, PyMongoError) as error:
            raise HTTPException(
                status_code=502,
                detail=f"Evaluation failed: {type(error.__cause__ or error).__name__}",
            ) from error
        finally:
            diagnostics["case_timings"].append({
                "case_index": len(diagnostics["case_timings"]) + 1,
                "status": "success" if case_completed else "error",
                "duration_ms": round((asyncio.get_running_loop().time() - started_at) * 1000, 2),
                "stage_durations_ms": {
                    key: round(value - previous_timings.get(key, 0), 2)
                    for key, value in diagnostics.get("stage_durations_ms", {}).items()
                    if diagnostics.get("stage_counts", {}).get(key, 0) > previous_stage_counts.get(key, 0)
                },
            })
        diagnostics["cases_completed"] += 1
        latency_sum += latency_ms
        ranked_ids = [str(source["document_id"]) for source in sources]
        relevant_ranks = [index for index, document_id in enumerate(ranked_ids, start=1) if document_id in expected]
        matched_relevant_documents += len(set(ranked_ids) & expected)
        reciprocal_rank = 1 / relevant_ranks[0] if relevant_ranks else 0.0
        cases_with_hits += bool(relevant_ranks)
        reciprocal_rank_sum += reciprocal_rank
        case_result: dict[str, Any] = {
            "query": case.query,
            "expected_document_ids": sorted(expected),
            "retrieved_document_ids": ranked_ids,
            "hit": bool(relevant_ranks),
            "reciprocal_rank": reciprocal_rank,
            "latency_ms": round(latency_ms, 2),
            "sources": [
                {
                    "document_id": source["document_id"],
                    "chunk_index": source["chunk_index"],
                    "score": source["score"],
                    "metadata": source.get("metadata", {}),
                }
                for source in sources
            ],
        }
        if quality is not None:
            case_result["expected_answer"] = case.expected_answer
            case_result["answer_quality"] = quality
        cases.append(case_result)

    case_count = len(cases)
    result = {
        "tenant_id": tenant_id,
        "pipeline": pipeline.id,
        "pipeline_info": pipeline.info.as_dict(),
        "top_k": body.top_k,
        "rerank_enabled": rerank_enabled,
        "hybrid_enabled": hybrid_enabled,
        "run_name": run_name,
        "temperature": settings.temperature if body.temperature is None else body.temperature,
        "retrieval_num_candidates": (
            settings.retrieval_num_candidates
            if body.retrieval_num_candidates is None else body.retrieval_num_candidates
        ),
        "retrieval_min_score": (
            pipeline.info.default_min_score
            if body.retrieval_min_score is None else body.retrieval_min_score
        ),
        "metrics": {
            "case_count": case_count,
            "hit_rate_at_k": cases_with_hits / case_count,
            "recall_at_k": (
                matched_relevant_documents / expected_document_count
                if expected_document_count
                else 0.0
            ),
            "mean_reciprocal_rank": reciprocal_rank_sum / case_count,
            "mean_latency_ms": latency_sum / case_count,
        },
        "cases": cases,
    }
    if body.answer_quality:
        result["answer_quality"] = True
        result["answer_model"] = settings.ollama_model
        result["judge_model"] = settings.ollama_model
        for field in (
            "answer_correctness", "faithfulness", "citation_support", "citation_coverage",
        ):
            values = [
                case["answer_quality"][field]
                for case in cases if case["answer_quality"][field] is not None
            ]
            result["metrics"][f"mean_{field}"] = sum(values) / len(values) if values else None
            result["metrics"][f"{field}_case_count"] = len(values)
        validities = [
            case["answer_quality"]["citations"]["validity"]
            for case in cases if case["answer_quality"]["citations"]["validity"] is not None
        ]
        result["metrics"]["mean_citation_validity"] = (
            sum(validities) / len(validities) if validities else None
        )
        result["metrics"]["citation_validity_case_count"] = len(validities)
    operations: OperationsStore = request.app.state.operations
    run_id = await run_in_threadpool(operations.save_evaluation, result)
    saved = await run_in_threadpool(operations.get_evaluation, run_id, allowed_tenants)
    if saved is None:
        raise HTTPException(status_code=500, detail="Could not load saved evaluation")
    return saved


@app.get("/v1/evaluations/retrieval")
async def list_retrieval_evaluations(
    request: Request,
    tenant_id: str | None = None,
    limit: int = 50,
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
) -> dict[str, Any]:
    if not 1 <= limit <= 100:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 100")
    if tenant_id is not None and (
        not tenant_id or len(tenant_id) > 256
    ):
        raise HTTPException(status_code=400, detail="Invalid tenant ID")
    if tenant_id is not None and allowed_tenants is not None and tenant_id not in allowed_tenants:
        raise HTTPException(status_code=403, detail="API key is not authorized for this tenant")
    operations: OperationsStore = request.app.state.operations
    runs = await run_in_threadpool(
        operations.list_evaluations, allowed_tenants, tenant_id, limit
    )
    return {"runs": runs}


@app.get("/v1/evaluations/retrieval/{run_id}")
async def get_retrieval_evaluation(
    run_id: str,
    request: Request,
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
) -> dict[str, Any]:
    operations: OperationsStore = request.app.state.operations
    result = await run_in_threadpool(operations.get_evaluation, run_id, allowed_tenants)
    if result is None:
        raise HTTPException(status_code=404, detail="Evaluation run not found")
    return result


@app.get("/v1/evaluations/retrieval/{run_id}/compare/{baseline_id}")
async def compare_retrieval_evaluations(
    run_id: str,
    baseline_id: str,
    request: Request,
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
) -> dict[str, Any]:
    operations: OperationsStore = request.app.state.operations
    current = await run_in_threadpool(operations.get_evaluation, run_id, allowed_tenants)
    baseline = await run_in_threadpool(
        operations.get_evaluation, baseline_id, allowed_tenants
    )
    if current is None or baseline is None:
        raise HTTPException(status_code=404, detail="Evaluation run not found")
    if current["tenant_id"] != baseline["tenant_id"]:
        raise HTTPException(status_code=400, detail="Evaluation runs must use the same tenant")
    if current["top_k"] != baseline["top_k"]:
        raise HTTPException(status_code=400, detail="Evaluation runs must use the same top_k")
    if current["dataset_id"] != baseline["dataset_id"]:
        raise HTTPException(
            status_code=400,
            detail="Evaluation runs must use the same cases and reference answers",
        )
    if current.get("answer_quality") != baseline.get("answer_quality"):
        raise HTTPException(status_code=400, detail="Evaluation runs must use the same evaluation mode")
    if current.get("answer_quality") and current.get("judge_model") != baseline.get("judge_model"):
        raise HTTPException(status_code=400, detail="Evaluation runs must use the same judge model")
    warnings = []
    # Runs saved before pipelines existed were all produced by the Atlas pipeline.
    if (current.get("pipeline") or DEFAULT_PIPELINE_ID) != (baseline.get("pipeline") or DEFAULT_PIPELINE_ID):
        warnings.append({
            "code": "pipeline_mismatch",
            "message": "Runs used different RAG pipelines; scores and latencies are not directly comparable",
        })
    current_metrics = current["metrics"]
    baseline_metrics = baseline["metrics"]
    metric_names = [
        "hit_rate_at_k", "recall_at_k", "mean_reciprocal_rank", "mean_latency_ms",
    ]
    if current.get("answer_quality"):
        metric_names.extend([
            "mean_answer_correctness", "mean_faithfulness", "mean_citation_support",
            "mean_citation_coverage", "mean_citation_validity",
        ])
    comparison_metrics = {
        key: {
            "current": current_metrics[key],
            "baseline": baseline_metrics[key],
            "delta": (
                round(current_metrics[key] - baseline_metrics[key], 6)
                if current_metrics[key] is not None and baseline_metrics[key] is not None
                else None
            ),
        }
        for key in metric_names
    }
    if current.get("answer_quality"):
        for key in metric_names[4:]:
            count_key = f"{key.removeprefix('mean_')}_case_count"
            comparison_metrics[key]["current_case_count"] = current_metrics[count_key]
            comparison_metrics[key]["baseline_case_count"] = baseline_metrics[count_key]
    return {
        "run_id": run_id,
        "baseline_id": baseline_id,
        "tenant_id": current["tenant_id"],
        "run_name": current["run_name"],
        "rerank_enabled": current["rerank_enabled"],
        "hybrid_enabled": current["hybrid_enabled"],
        "baseline_run_name": baseline["run_name"],
        "baseline_rerank_enabled": baseline["rerank_enabled"],
        "baseline_hybrid_enabled": baseline["hybrid_enabled"],
        "pipeline": current.get("pipeline"),
        "baseline_pipeline": baseline.get("pipeline"),
        "warnings": warnings,
        "metrics": comparison_metrics,
    }


def _chat_payload(body: dict[str, Any], messages: list[dict[str, Any]], settings: Settings) -> dict[str, Any]:
    forwarded_keys = (
        "temperature",
        "top_p",
        "max_tokens",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "seed",
        "tools",
        "tool_choice",
        "response_format",
    )
    payload: dict[str, Any] = {
        "model": settings.ollama_model,
        "messages": messages,
        "stream": bool(body.get("stream", False)),
    }
    payload.update({key: body[key] for key in forwarded_keys if key in body})
    temperature = _requested_overrides(body).temperature
    payload["temperature"] = settings.temperature if temperature is None else temperature
    if "reasoning_effort" in body:
        reasoning_effort = body["reasoning_effort"]
        if reasoning_effort is not None and not isinstance(reasoning_effort, str):
            raise HTTPException(status_code=422, detail="reasoning_effort must be a string or null")
        if isinstance(reasoning_effort, str):
            reasoning_effort = reasoning_effort.strip()
            if len(reasoning_effort) > 64 or any(
                character in reasoning_effort for character in "\r\n"
            ):
                raise HTTPException(status_code=422, detail="Invalid reasoning_effort")
    else:
        reasoning_effort = settings.ollama_reasoning_effort
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    return payload


def _ollama_chat_body(body: dict[str, Any]) -> dict[str, Any]:
    options = body.get("options")
    options = options if isinstance(options, dict) else {}
    payload: dict[str, Any] = {
        "messages": body.get("messages"),
        "stream": body.get("stream", True),
        "top_k": body.get("top_k"),
    }
    option_mapping = {
        "temperature": "temperature",
        "top_p": "top_p",
        "num_predict": "max_tokens",
        "stop": "stop",
        "seed": "seed",
    }
    payload.update(
        {
            target: options[source]
            for source, target in option_mapping.items()
            if source in options
        }
    )
    if body.get("format") == "json":
        payload["response_format"] = {"type": "json_object"}
    return payload


def _ollama_chat_result(result: dict[str, Any], model: str) -> dict[str, Any]:
    choices = result.get("choices", [])
    choice = choices[0] if choices else {}
    message = choice.get("message", {})
    response: dict[str, Any] = {
        "model": model,
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "message": {
            "role": message.get("role", "assistant"),
            "content": message.get("content", ""),
        },
        "done": True,
        "done_reason": choice.get("finish_reason"),
    }
    if "sources" in result:
        response["sources"] = result["sources"]
    return response


async def _ollama_chat_stream(response: StreamingResponse, model: str) -> AsyncIterator[bytes]:
    created_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    buffer = b""
    async for chunk in response.body_iterator:
        buffer += chunk.encode() if isinstance(chunk, str) else chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            if line.startswith(b"data: "):
                event = line[6:]
                if event == b"[DONE]":
                    yield (
                        json.dumps(
                            {
                                "model": model,
                                "created_at": created_at,
                                "message": {"role": "assistant", "content": ""},
                                "done": True,
                            }
                        )
                        + "\n"
                    ).encode()
                    continue
                chunk_data = json.loads(event)
                if "error" in chunk_data:
                    yield (json.dumps(chunk_data) + "\n").encode()
                    continue
                choice = (chunk_data.get("choices") or [{}])[0]
                delta = choice.get("delta", {})
                ollama_chunk: dict[str, Any] = {
                    "model": model,
                    "created_at": created_at,
                    "message": {
                        "role": delta.get("role", "assistant"),
                        "content": delta.get("content", ""),
                    },
                    "done": choice.get("finish_reason") is not None,
                }
                if "sources" in chunk_data:
                    ollama_chunk["sources"] = chunk_data["sources"]
                yield (json.dumps(ollama_chunk) + "\n").encode()


@app.post("/v1/chat/completions")
async def chat_completions(
    body: dict[str, Any],
    request: Request,
    x_tenant_id: str | None = Header(default=None),
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
    settings: Settings = Depends(get_settings),
    pipelines: PipelineRouter = Depends(get_pipelines),
) -> Response:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise HTTPException(status_code=422, detail="messages must be a non-empty array")
    query = extract_user_query(messages, settings.max_query_chars)
    overrides = _requested_overrides(body)
    diagnostics = request.scope.setdefault("state", {}).setdefault("diagnostics", {})
    diagnostics.update({"model": settings.ollama_model, "message_count": len(messages),
                        "query_chars": len(query), "upstream_timeout_seconds": settings.upstream_timeout_seconds})
    sources: list[dict[str, Any]] = []
    tenant_id = get_tenant_id(x_tenant_id, settings, allowed_tenants)
    pipeline = _resolve_pipeline(pipelines, tenant_id, _requested_pipeline(body.get("pipeline")))
    diagnostics.update({"pipeline": pipeline.id, "pipeline_type": pipeline.info.type})
    if query:
        top_k = _requested_top_k(body.get("top_k"), settings.retrieval_top_k)
        rerank_enabled = _requested_rerank_enabled(body.get("rerank_enabled"))
        hybrid_enabled = _requested_hybrid_enabled(body.get("hybrid_enabled"))
        diagnostics["retrieval_options"] = _retrieval_diagnostics(body, settings, pipeline)
        try:
            async with request_stage(request.scope, "retrieval"):
                sources = await retrieve_sources(
                    pipeline,
                    query,
                    tenant_id,
                    settings,
                    top_k,
                    rerank_enabled,
                    hybrid_enabled,
                    overrides.retrieval_num_candidates,
                    overrides.retrieval_min_score,
                )
        except PipelineCapabilityError as error:
            raise _pipeline_http_error(error) from error
        except (httpx.HTTPError, RuntimeError, PyMongoError) as error:
            raise HTTPException(status_code=502, detail=f"Retrieval failed: {error}") from error

    augmented_messages = add_rag_system_message(messages, sources)
    payload = _chat_payload(body, augmented_messages, settings)
    endpoint = f"{settings.ollama_base_url.rstrip('/')}/chat/completions"
    diagnostics.update({"source_count": len(sources), "stream": payload["stream"],
                        "upstream_host": _host_label(settings.ollama_base_url),
                        "generation_options": {
                            key: payload[key] for key in ("temperature", "top_p", "max_tokens", "seed")
                            if key in payload and type(payload[key]) in {int, float}
                        }})
    if payload.get("reasoning_effort") in {"none", "low", "medium", "high"}:
        diagnostics["generation_options"]["reasoning_effort"] = payload["reasoning_effort"]
    if payload["stream"]:
        payload["stream_options"] = {"include_usage": True}
        return StreamingResponse(
            _stream_completion(
                request.app.state.http, endpoint, payload, sources, request.scope,
                tenant_id=tenant_id, pipeline_id=pipeline.id,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    usage: Any = None
    outcome = "error"
    try:
        async with request_stage(request.scope, "ollama"):
            annotate_model_span("ollama", "generation", settings.ollama_model)
            upstream = await request.app.state.http.post(
                endpoint, json=payload, headers=trace_headers(),
            )
            diagnostics["upstream_status"] = upstream.status_code
            upstream.raise_for_status()
            try:
                result = upstream.json()
            except ValueError as error:
                raise HTTPException(status_code=502, detail="Ollama returned invalid JSON") from error
            if not isinstance(result, dict):
                raise HTTPException(status_code=502, detail="Ollama returned an unexpected response")
            usage = result.get("usage")
            outcome = "success"
    except httpx.HTTPError as error:
        raise HTTPException(status_code=502, detail="Local Ollama chat request failed") from error
    finally:
        await persist_model_usage(
            "ollama", "generation", settings.ollama_model,
            usage, outcome, tenant_id=tenant_id,
        )
    _completion_diagnostics(diagnostics, result)
    result["model"] = body.get("model", settings.public_model_name)
    result["rag_pipeline"] = pipeline.id
    result["sources"] = [
        {
            "citation": f"S{index}",
            "document_id": source["document_id"],
            "chunk_index": source["chunk_index"],
            "score": source.get("score"),
            "vector_score": source.get("vector_score"),
            "lexical_score": source.get("lexical_score"),
            "rerank_score": source.get("rerank_score"),
            "metadata": source.get("metadata", {}),
        }
        for index, source in enumerate(sources, start=1)
    ]
    return JSONResponse(content=result)


@app.post("/v1/api/chat")
async def ollama_compatible_chat(
    body: dict[str, Any],
    request: Request,
    x_tenant_id: str | None = Header(default=None),
    allowed_tenants: list[str] | None = Depends(require_tool_api_key),
    settings: Settings = Depends(get_settings),
    pipelines: PipelineRouter = Depends(get_pipelines),
) -> Response:
    chat_body = _ollama_chat_body(body)
    if not isinstance(chat_body["messages"], list) or not chat_body["messages"]:
        raise HTTPException(status_code=422, detail="messages must be a non-empty array")
    response = await chat_completions(
        chat_body,
        request,
        x_tenant_id,
        allowed_tenants,
        settings,
        pipelines,
    )
    if isinstance(response, StreamingResponse):
        return StreamingResponse(
            _ollama_chat_stream(response, settings.public_model_name),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    result = json.loads(response.body)
    return JSONResponse(content=_ollama_chat_result(result, settings.public_model_name))


async def _stream_completion(
    client: httpx.AsyncClient,
    endpoint: str,
    payload: dict[str, Any],
    sources: list[dict[str, Any]],
    scope: Scope | None = None,
    *,
    tenant_id: str = "",
    pipeline_id: str | None = None,
) -> AsyncIterator[bytes]:
    source_event = {
        "id": "rag-sources",
        "object": "chat.completion.chunk",
        "rag_pipeline": pipeline_id,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": ""},
                "finish_reason": None,
            }
        ],
        "sources": [
            {
                "citation": f"S{index}",
                "document_id": source["document_id"],
                "chunk_index": source["chunk_index"],
                "score": source.get("score"),
                "metadata": source.get("metadata", {}),
            }
            for index, source in enumerate(sources, start=1)
        ],
    }
    yield f"data: {json.dumps(source_event)}\n\n".encode()
    usage: Any = None
    outcome = "incomplete"
    try:
        async with (
            request_stage(scope, "ollama_stream"),
            client.stream("POST", endpoint, json=payload, headers=trace_headers()) as response,
        ):
            annotate_model_span("ollama", "generation", payload["model"])
            if scope is not None:
                scope["state"]["diagnostics"]["upstream_status"] = response.status_code
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line:
                    if line == "data: [DONE]":
                        if outcome != "error":
                            outcome = "success"
                    elif line.startswith("data: "):
                        try:
                            event = json.loads(line[6:])
                        except ValueError:
                            event = None
                        if isinstance(event, dict):
                            if isinstance(event.get("usage"), dict):
                                usage = event["usage"]
                            if scope is not None:
                                _completion_diagnostics(scope["state"]["diagnostics"], event)
                            if event.get("error"):
                                outcome = "error"
                                if scope is not None:
                                    record_request_error(scope, HTTPException(502), 502)
                    yield f"{line}\n\n".encode()
            if outcome == "incomplete" and scope is not None:
                record_request_error(scope, HTTPException(502), 502)
    except httpx.HTTPError as error:
        outcome = "error"
        if scope is not None:
            record_request_error(scope, error, 502)
        yield b'data: {"error":{"message":"Local Ollama chat request failed"}}\n\n'
        yield b"data: [DONE]\n\n"
    finally:
        await persist_model_usage(
            "ollama", "generation", payload["model"],
            usage, outcome, tenant_id=tenant_id,
        )
