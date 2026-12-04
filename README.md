# Atlas RAG Gateway

> **Project status:** Atlas RAG Gateway is an independent personal project. It is not affiliated with, sponsored by, or endorsed by MongoDB, Inc.

A local-first Retrieval-Augmented Generation (RAG) service for local agents and chat UIs. It indexes document chunks and answers questions through pluggable RAG pipelines, then sends the augmented conversation to a model served by local Ollama. Two pipeline types are available and can run side by side:

- **Atlas** (default): embeddings through MongoDB's AI Models API (Voyage), MongoDB Atlas Vector Search, optional Atlas Search hybrid retrieval, and optional Atlas Native Reranking.
- **Qdrant** (fully local): embeddings from an Ollama model, Qdrant dense search, optional BM25 sparse hybrid retrieval, and optional reranking with an Ollama-hosted reranker model.

![landingpage](docs/pics/01-RAG-gateway-landingpage.png)

The project is built around a practical balance: keep answer generation on infrastructure you control, use a capable embedding model to find relevant knowledge, and connect existing clients such as Open WebUI and Hermes through familiar APIs. This can reduce dependence on hosted generation and make answers more grounded in your own documents. The Atlas pipeline keeps embedding and vector storage managed; it is not a zero-cost or fully private stack, so review the data boundary and ongoing service costs before use. The Qdrant pipeline keeps everything on your own hosts, at the cost of operating Qdrant and running embedding and reranking models on Ollama.

Read the [story behind the project](docs/project-story.md), the [beginner's guide in English](docs/beginner-guide-rag-gateway.md), or the [guide en français](docs/guide-debutant-rag-gateway.md) for the architecture, workflows, and user-facing tools. Pipeline internals are described in [Atlas data flow](docs/atlas-data-flow.md) and [Qdrant data flow](docs/qdrant-data-flow.md).

> **Data boundary:** the Atlas pipeline is not a fully on-premises stack. Document text and query text are sent to the configured MongoDB AI model endpoint for embedding; if reranking is enabled, query text and candidate chunk text are also processed by MongoDB's Native Reranking service. Hybrid search sends query text to Atlas Search; chunks, metadata, and vectors are stored in MongoDB Atlas. The Qdrant pipeline sends text only to your Ollama and Qdrant hosts. Chat generation always stays on your Ollama host. Check your organization's data classification, MongoDB AI model terms, Atlas region, retention, and network policy before ingesting real data into an Atlas pipeline.

## Architecture

```mermaid
flowchart LR
    Clients[Open WebUI / Hermes / web tools] --> API[Gateway API<br/>FastAPI]
    API --> Router{Pipeline router<br/>request > tenant > default}
    subgraph Atlas[Atlas pipeline - managed]
        Voyage[MongoDB AI Models API<br/>Voyage embeddings] --> AVS[Atlas Vector Search]
        AS[Atlas Search<br/>optional hybrid] -.RRF.-> AVS
        AVS --> AR[Atlas Native Reranking<br/>optional]
    end
    subgraph Local[Qdrant pipeline - local]
        OE[Ollama embeddings] --> QD[Qdrant dense]
        BM[Qdrant BM25 sparse<br/>optional hybrid] -.RRF.-> QD
        QD --> OR[Ollama reranker<br/>optional]
    end
    Router --> Voyage
    Router --> OE
    AR --> Chat[Ollama chat model]
    OR --> Chat
    Chat --> Answer[Grounded answer with citations]
```

The welcome page (`/`) renders the same view live, with one band per configured pipeline and each component colored by its current health.

Editable diagrams.net sources:

- [System architecture](docs/architecture.drawio)
- [Chat request sequence](docs/request-sequence.drawio)

Open either file with [diagrams.net](https://app.diagrams.net/) or a VS Code Draw.io integration to inspect and edit it.

## Stack

| Component | Role | Where it runs |
| --- | --- | --- |
| Python 3.11+ / FastAPI | Ingestion, pipeline routing, retrieval, OpenAI-compatible chat endpoint | Your workstation or on-prem host |
| MongoDB AI Models API | Atlas pipeline: shared embedding model for documents and queries | MongoDB AI model endpoint |
| MongoDB Atlas Vector Search and Atlas Search | Atlas pipeline: chunks, metadata, vectors, filtered semantic and optional lexical search, optional native reranking | MongoDB Atlas |
| Qdrant | Qdrant pipeline: chunks, dense and BM25 sparse vectors, tenant-filtered search | Your local/on-prem host |
| Ollama | Chat completion and document OCR; for Qdrant pipelines also embeddings and reranking | Already-running local/on-prem service |
| Open WebUI / Hermes | User and agent clients | Your local environment |

For the Atlas pipeline, the default embedding model is `voyage-4`, requested through MongoDB's AI Models API, with 1024 dimensions. Verify model availability and dimensions for your MongoDB AI endpoint before creating the index. The model, `EMBEDDING_DIMENSIONS`, and Atlas index must agree exactly. Do not silently change only one of them. For Qdrant pipelines, the same rule applies to `OLLAMA_EMBEDDING_MODEL`, `OLLAMA_EMBEDDING_DIMENSIONS`, and the Qdrant collection size.

The basic ingester handles UTF-8 `.txt` and `.md` files. An optional document loader adds recursive directory scanning, pre-ingestion extracted-text previews, and support for common document and image formats, using the configured Ollama OCR model for PDF pages and images. Chunking is section-aware and keeps heading context. Retrieval considers the latest three user turns and uses vector search filtered by tenant and by the configured embedding model in the selected pipeline. Optional hybrid search adds tenant-filtered lexical results (Atlas Search, or Qdrant BM25 sparse vectors) and combines both ranked lists with reciprocal-rank fusion; it is disabled by default. For Atlas it requires the `rag_chunks_text` Atlas Search index. Set `RETRIEVAL_HYBRID_ENABLED=true` or send `hybrid_enabled: true` per request. Optional reranking reorders the candidates (or the fused pool when hybrid search is enabled): Atlas pipelines use Atlas Native Reranking, which requires MongoDB 9.0+ and Native Reranking enabled in Atlas project settings and sends the query and candidate text to MongoDB; Qdrant pipelines use the Ollama reranker set by `QDRANT_RERANK_MODEL`. The evaluation workbench measures retrieval per pipeline and can optionally use Ollama to assess generated answers and citations against reference answers and retrieved evidence. Embedding requests use item and estimated-token batching with retries for transient errors. Scheduled sync and document-level ACL filtering remain later phases.

## Build Plan

The plan below describes the Atlas pipeline. For a fully local deployment, skip steps 2, 3 and 5: run Qdrant, pull an embedding model (and optionally a reranker) in Ollama, and define a `qdrant` pipeline in `RAG_PIPELINES` (see [RAG Pipelines](#rag-pipelines)).

1. **Agree on the data boundary.** Identify allowed source folders and data classifications. Decide whether MongoDB AI models may receive source text and questions, which Atlas region is acceptable, and who can call the gateway. If policy requires all text to stay on-prem, replace the hosted embedding service before ingesting anything; Atlas and its AI model endpoint are cloud services in this design.
2. **Prepare Atlas.** Create or select a cluster in the intended region. Create a database user scoped to read/write on the gateway database, allow only the gateway's egress IP in Atlas Network Access, and use the Atlas-provided SRV connection string. Avoid broad `0.0.0.0/0` access for normal use.
3. **Prepare the MongoDB AI Models API.** Configure its API key and endpoint in `.env`. Set the model and its output dimension. Embedding model changes require re-embedding documents and recreating or migrating the vector index.
4. **Run the local service.** Configure `.env`, install the project in the Miniconda environment, check that Ollama serves the chosen model, then start FastAPI. Docker is optional packaging.
5. **Create the Atlas indexes.** Create the Vector Search index named `rag_chunks_vector` from [`src/rag_gateway/infra_atlas-vector-index.json`](src/rag_gateway/infra_atlas-vector-index.json). If enabling hybrid search, also create an Atlas Search index named `rag_chunks_text` from [`infra/atlas-search-index.json`](infra/atlas-search-index.json). It indexes chunk `text` and tokenized `tenant_id` for lexical retrieval and tenant filtering. Wait until each required index is ready; the service does not create or update managed indexes automatically.
6. **Ingest a small, non-sensitive corpus.** Start with a few Markdown/text files. Check ingestion counts, run retrieval, inspect scores and source text, then ask known-answer questions through chat. Confirm a question with no matching evidence is handled as unknown.
7. **Connect Open WebUI.** Add an OpenAI-compatible connection with base URL `http://localhost:8000/v1` when Open WebUI runs on the host. If Open WebUI runs in Docker, use `http://host.docker.internal:8000/v1` and ensure the gateway is reachable from that container. Set its API key to `GATEWAY_API_KEY` when using shared-key mode, or to a registered key when `API_KEY_REGISTRY` is enabled; select model `rag-local` and send the authorized tenant in `X-Tenant-ID`.
8. **Connect Hermes.** Configure its OpenAI-compatible provider/base URL as above, set the shared or tenant-registered key, and select `rag-local`. If your Hermes build does not support a custom OpenAI-compatible base URL, call `POST /v1/chat/completions` from its HTTP/API tool; keep the gateway key in the agent's secret store, not prompts or repository files.
9. **Evaluate before broad rollout.** Build representative questions with expected source documents. Record retrieval hit rate, answer correctness, citation correctness, latency, embedding spend, and Atlas cost. Adjust chunk size/overlap and `RETRIEVAL_TOP_K` using this set.
10. **Harden and operate.** Put the service behind authenticated TLS for remote clients, rotate keys, back up source documents, add structured request IDs and metrics, monitor Atlas and MongoDB AI model usage, and define deletion/re-index procedures. The optional key registry restricts keys to configured tenant IDs; it is not end-user identity or document-level ACL authorization.

For tenant-scoped API keys, set `API_KEY_REGISTRY` to a JSON object mapping each bearer key's SHA-256 hex digest to its allowed tenant IDs, for example `{"<sha256-hex>":["tenant-a"]}`. Hash the exact bearer secret with SHA-256 and use its lowercase hexadecimal digest as the key. Registered keys are restricted to their configured tenants. The raw `GATEWAY_API_KEY` remains an administrator credential for the document-loader, chunk-management, retrieval, evaluation, and chat tools, including when a registry is configured; on other routes with registry-only authentication, use a registered key. Ingestion uses the request body's `tenant_id`; retrieval, chat, and deletion use `X-Tenant-ID` (or `DEFAULT_TENANT_ID` if omitted). Leave the registry empty to retain shared-key behavior.

## Prerequisites

- Python 3.11 or newer, and Git. The included Conda environment uses Python 3.12.
- A running Ollama service and a model already pulled (`ollama list`). Set `OLLAMA_MODEL` to the exact installed model tag.
- For the Atlas pipeline: a MongoDB Atlas cluster with Vector Search available, a database user, a network rule for the gateway host, and a MongoDB AI Models API key.
- For a Qdrant pipeline: a reachable Qdrant server, an Ollama embedding model (for example `bge-m3`), and optionally an Ollama reranker model (for example `dengcao/Qwen3-Reranker-0.6B:Q8_0`, Ollama 0.12.11+).
- Docker Engine and the Compose plugin only if using the optional container deployment.

## Install from source

Create and configure `.env` from `.env.example`, then install and run the gateway:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[loader]"
cp .env.example .env
python -m rag_gateway
```

Set `MONGODB_URI`, `MONGODB_API_KEY`, and `GATEWAY_API_KEY` (or configure
`API_KEY_REGISTRY`) in `.env` before using the API. On Windows PowerShell, activate
the environment with `.venv\Scripts\Activate.ps1`; the same install command applies.
The Conda workflow below is an alternative.

## Linux Setup (Miniconda)

From the repository root in Bash:

```bash
conda env create -f environment.yml
conda activate atlas-rag-gateway
cp .env.example .env
chmod 600 .env
${EDITOR:-nano} .env
ollama list
python -m rag_gateway
```

In `.env`, set `MONGODB_URI`, `MONGODB_API_KEY`, and one authentication mode: `GATEWAY_API_KEY` for shared-key mode, or a non-empty `API_KEY_REGISTRY` for tenant-scoped keys. See [Generate and use gateway keys](#generate-and-use-gateway-keys) below. Set `OLLAMA_MODEL` to an installed Ollama tag. For native Linux execution, the default `OLLAMA_BASE_URL=http://localhost:11434/v1` is suitable when Ollama listens on its normal local port.

Native startup reads `GATEWAY_BIND_ADDRESS` and `GATEWAY_PORT` from `.env`; use `python -m rag_gateway` or the installed `rag-gateway` command so those values are applied. Direct `uvicorn rag_gateway.main:app` starts Uvicorn with its own bind defaults and does not read these Gateway settings. In Docker Compose, the same variables configure the host-side published address and port; the container continues listening on `0.0.0.0:8000`.

The Conda environment installs the project and its development tools from `pyproject.toml`. To apply later dependency changes, run `conda env update -f environment.yml --prune` while the environment is active.

Open `http://127.0.0.1:8000/docs` for the local API explorer. The gateway starts without waiting for Atlas, the MongoDB AI embedding API, or Ollama; their startup diagnostics run in the background. `/healthz` is a liveness check; `/readyz` remains unavailable until required configuration and Atlas connectivity are ready. Atlas-dependent requests can fail while Atlas is unavailable, and embedding/chat requests require their respective services. Loopback binding keeps the gateway accessible only to local host processes by default. If a client runs in a container, use the Docker networking guidance below and restrict any broader host binding with the host firewall.

### Generate and use gateway keys

For shared-key mode, generate a fresh, URL-safe secret with Python:

```bash
python -c 'import secrets; print(secrets.token_urlsafe(32))'
```

Copy the generated output into your private `.env` file as `GATEWAY_API_KEY`. Do not commit `.env`, paste the key into source code, or share it in logs. The key is the bearer token itself; clients send the same raw secret in the HTTP header `Authorization: Bearer <secret>`. `YOUR_GATEWAY_API_KEY` in examples is only a placeholder, not a literal value to send.

For Bash, load the same value into the current shell before using the CLI or `curl`:

```bash
export GATEWAY_API_KEY="paste-the-generated-secret-here"
curl -H "Authorization: Bearer ${GATEWAY_API_KEY}" http://127.0.0.1:8000/v1/models
```

For PowerShell, use `$env:GATEWAY_API_KEY = 'paste-the-generated-secret-here'` and send the header with `curl.exe -H "Authorization: Bearer $env:GATEWAY_API_KEY" ...`. Do not include the word `Bearer` in the `.env` value; it belongs only in the HTTP header.

To use tenant-scoped keys instead, generate a separate raw secret the same way, then compute its SHA-256 hex digest without displaying the secret:

```bash
python -c 'import getpass, hashlib; print(hashlib.sha256(getpass.getpass("Bearer key: ").encode()).hexdigest())'
```

`API_KEY_REGISTRY` must be a JSON object with this structure:

```json
{
  "<lowercase SHA-256 hex digest of one raw bearer key>": ["tenant-a", "tenant-b"],
  "<lowercase SHA-256 hex digest of another raw bearer key>": ["default"]
}
```

Each property name is the 64-character lowercase hexadecimal SHA-256 digest of a raw bearer-key secret; each value is a JSON array of tenant ID strings that this key may access. Generate the digest from the exact raw secret using `hashlib.sha256(raw_secret.encode()).hexdigest()`. Do not put raw API secrets in `API_KEY_REGISTRY`, and give the client the raw secret, never the digest. A non-empty registry replaces shared-key authentication for normal API routes: only matching registered secrets are accepted and every requested tenant must be in that key's array. Browser management tools (`/tools/document-loader` and `/tools/chunks`) additionally accept `GATEWAY_API_KEY` as an administrator key with access to all tenants; registry keys remain tenant-scoped. The environment settings editor always requires `GATEWAY_API_KEY`. Ingestion uses the tenant in its JSON body; retrieval, chat, and chunk management use `X-Tenant-ID` or a `tenant_id` parameter. An empty registry retains shared-key authentication via `GATEWAY_API_KEY`. Keep `GATEWAY_API_KEY` configured as the key used by local ingestion scripts.

### Configure Atlas Vector Search

Atlas must have a running cluster with Vector Search available, a database user with `readWrite` access to the gateway database, and a Network Access rule allowing the gateway host's outbound IP. Do not use `0.0.0.0/0` for routine deployments. Put the Atlas SRV connection string in `.env` as `MONGODB_URI`; keep its username/password private. The default database and collection are `rag_gateway.chunks`, configurable with `MONGODB_DATABASE` and `MONGODB_COLLECTION`.

Create the collection in Atlas Data Explorer first, or start the gateway once after configuring `MONGODB_URI` so it creates the collection and ordinary `{tenant_id, document_id}` index. Then create the managed Vector Search index:

1. In Atlas Data Explorer, select the configured database and collection, then open **Search & Vector Search** and choose **Create Search Index** / **Vector Search**.
2. When Atlas asks how vectors will be created, choose **Bring your own embeddings**. This application generates vectors through the configured MongoDB AI Models API and stores them in the `embedding` field; do not choose **Automated Embedding**, which asks Atlas to generate/manage embeddings for text fields instead.
3. Choose the JSON editor and paste the contents of [`src/rag_gateway/infra_atlas-vector-index.json`](src/rag_gateway/infra_atlas-vector-index.json). The file uses Atlas's index-definition JSON shape with a top-level `fields` array; set the index name separately in Atlas. The duplicate deployment copy is [`infra/atlas-vector-index.json`](infra/atlas-vector-index.json); both definitions must stay aligned.
4. Set the index name to `rag_chunks_vector`, matching `ATLAS_VECTOR_INDEX` in `.env`. The definition uses the `embedding` field with 1024 dimensions and cosine similarity, plus `tenant_id`, `document_id`, `embedding_model`, and `chunk_policy` as filter fields.
5. Create/save the index and wait until Atlas reports **READY**. Vector retrieval will not work while it is building or if the filter fields are missing. The service does not create or update this managed index on startup.

The dimensions in the index must match the configured embedding model output and `EMBEDDING_DIMENSIONS`. If you change the model or dimensions later, re-embed the corpus and create/migrate the index deliberately; editing the JSON file alone does not change an index already deployed in Atlas. The default score cutoff is `0.72`; calibrate `RETRIEVAL_MIN_SCORE` against representative queries.

### Configure Atlas Search for Hybrid Retrieval

Hybrid retrieval uses two indexes on the same collection: the Vector Search index above and a separate Atlas Search index. In Atlas Data Explorer, create a Search index using [`infra/atlas-search-index.json`](infra/atlas-search-index.json), name it `rag_chunks_text` (or set `ATLAS_SEARCH_INDEX` to another name), and wait until it is queryable. The definition indexes `text` with `lucene.standard` and `tenant_id` as a token field for exact tenant filtering. Enable hybrid retrieval with `RETRIEVAL_HYBRID_ENABLED=true`, or pass `hybrid_enabled: true` to `POST /v1/retrieve` or chat requests. `RETRIEVAL_HYBRID_CANDIDATES` controls the maximum candidates from each branch before fusion. Hybrid `score` is an RRF score and is not comparable to the vector-only `RETRIEVAL_MIN_SCORE`; the minimum applies to the vector branch before fusion, while lexical-only matches remain eligible. Branch scores are returned as `vector_score` and `lexical_score` when available. With reranking enabled, both branches are retrieved without reranking, fused and deduplicated, and the highest-ranked fused candidates (up to `RETRIEVAL_RERANK_CANDIDATES`, or top K if larger) are sent together to Atlas `$rerank` before selecting the final top K. Lexical-only candidates participate in reranking. Fusion remains in the Gateway; a database-level `$documents` aggregation passes the exact fused passages to Atlas without fetching them again. The returned `score` preserves the RRF score, while `rerank_score` records final relevance; results follow reranker order.

### Ingest local files

Put `.txt` or `.md` files in a directory, then run in another shell with the Conda environment active:

```bash
export GATEWAY_API_KEY="your-local-key"
python scripts/ingest_folder.py ./sample-docs --tenant default
```

The script sends file contents to the local gateway, which sends text to the configured MongoDB AI model endpoint for embeddings. Document IDs are relative paths; rerunning updates those documents. Embedding requests are capped by `EMBEDDING_BATCH_SIZE` and an estimated 100,000-token batch budget; transient transport errors and HTTP 408, 429, 500, 502, 503, and 504 responses are retried up to five attempts with backoff. Token counts are estimates, not tokenizer-exact limits. The API also accepts one document as JSON at `POST /v1/ingest`.

### Ollama document loader

The optional loader extracts text locally where possible and sends image content to the configured Ollama model for OCR. The default image OCR model is `glm-ocr:latest`: PDF pages are rendered locally and passed to Ollama; PNG and JPEG files are sent directly to Ollama, while TIFF/BMP files are converted locally first. Pillow is only needed for TIFF/BMP conversion, not for PNG/JPEG OCR. Text, Markdown, CSV, HTML, JSON, XML/YAML, DOCX, XLSX/XLSM, and PPTX use local text/table extractors. Embedded images inside DOCX/PPTX are not parsed in this version. Supported image extensions are PNG, JPEG, TIFF, and BMP.

Install the optional format dependencies and make sure the configured parser model is available through the local Ollama server:

```bash
python -m pip install -e ".[dev,loader]"
```

When the web loader is enabled, application startup logs the models discovered from Ollama and warns if the configured parser model is not installed. The loader also checks that the selected model is listed before starting a job. Verify that the installed model can execute image prompts before loading a large corpus.

Run the CLI against a local directory. It scans recursively by default, prints parsing/ingestion progress per file, continues after individual failures, and prints an overall summary:

```bash
export GATEWAY_API_KEY="your-local-key"
python scripts/document_loader.py ./sample-docs --tenant default \
  --include .pdf,.txt,.md,.docx,.xlsx,.pptx,.csv,.html \
  --exclude .log
```

For a browser UI, configure and restart the gateway with an explicit allowlist of host directories. The UI is disabled by default because it can read files from the gateway host:

```dotenv
DOCUMENT_LOADER_ENABLED=true
DOCUMENT_LOADER_ROOTS=["/data/policies","/data/handbooks"]
DOCUMENT_PARSER_MODEL=glm-ocr:latest
DOCUMENT_PARSER_TIMEOUT_SECONDS=300
```

Open `http://127.0.0.1:8000/tools/document-loader`, enter a gateway bearer token, and select the Ollama parser model. Upload files or entire folders by choosing them or dragging them into the drop area; uploaded folders retain their relative paths as document IDs. Unchanged files are detected by source-file hash before extraction, OCR, embedding, or Atlas writes. For a selected folder, an optional **Remove indexed documents missing from this folder** setting removes only documents missing under that folder's tenant-scoped path prefix, and only after every eligible upload succeeds. Failed or cancelled jobs never prune; individual-file uploads, gateway-host scans, and retries never delete documents. The page also retains the option to scan an allowed directory already on the Gateway host. Browser uploads are limited to 500 files, 50 MiB per file, and 200 MiB total per job. The page polls job status and displays the current file, eligible/processed/succeeded/failed counts, unchanged/skipped files, removals, and recent events. Jobs run in the Gateway process and their status, file outcomes, and recent events are persisted in the local SQLite database configured by `OPERATIONS_DB_PATH`. History survives a restart when the database is retained. Jobs still active at restart are marked `interrupted` and require a new import to continue. The API limits active jobs with `DOCUMENT_LOADER_MAX_ACTIVE_JOBS` (default `2`), and extracted text must fit within `MAX_DOCUMENT_CHARS`.

### Smoke-test retrieval and chat

The examples use the `GATEWAY_API_KEY` environment variable set above. If you use `API_KEY_REGISTRY`, set it to the raw secret registered for the requested tenant.

When `API_KEY_REGISTRY` is enabled, use the raw secret corresponding to a registered hash and ensure the requested tenant (including `default` in these examples) is in that key's allowlist.

```bash
curl -H "Authorization: Bearer ${GATEWAY_API_KEY}" http://127.0.0.1:8000/v1/models
curl -X POST http://127.0.0.1:8000/v1/retrieve -H "Authorization: Bearer ${GATEWAY_API_KEY}" -H "Content-Type: application/json" -H "X-Tenant-ID: default" -d '{"query":"What does the policy say about retention?","hybrid_enabled":true}'
curl -X POST http://127.0.0.1:8000/v1/chat/completions -H "Authorization: Bearer ${GATEWAY_API_KEY}" -H "Content-Type: application/json" -H "X-Tenant-ID: default" -d '{"model":"rag-local","messages":[{"role":"user","content":"What does the policy say about retention?"}],"stream":false}'
```

Chat responses include source metadata, including streaming responses in an initial SSE chunk with a non-standard `sources` extension that clients may ignore. The model is instructed to cite retrieved evidence inline as `[S1]`, `[S2]`. Retrieved text is treated as untrusted evidence: prompt-fence strings and citation-shaped markers in source text are sanitized before prompt construction, and each prompt uses a random evidence delimiter.

## Docker (Optional)

Create and configure `.env` as above, then run:

```bash
docker compose up --build -d
docker compose logs -f rag-gateway
```

Compose publishes the gateway on `127.0.0.1:8000` by default and points its container to Ollama at `host.docker.internal:11434` using Docker's `host-gateway` mapping. Set `OLLAMA_DOCKER_BASE_URL` in `.env` if Ollama is reachable at a different URL from inside the container; this is separate from the native `OLLAMA_BASE_URL`. Atlas Network Access must allow the host/container's public egress IP. If Open WebUI runs in a different container, add `host.docker.internal:host-gateway` to its `extra_hosts` and use `http://host.docker.internal:8000/v1`. If host-gateway routing is unavailable, place both containers on one Docker network and address the gateway by its Compose service name. The gateway container may need Ollama to listen on a Docker-reachable host interface; if so, configure Ollama's `OLLAMA_HOST` and firewall to allow only the required Docker bridge. Do not expose either service broadly to the LAN.

The Docker image installs the `loader` optional dependencies so PDF and office documents can be parsed. Rebuild and recreate the container after changing the Dockerfile with `docker compose up --build -d`.

## API

All `/v1/*` endpoints require a bearer token. With an empty `API_KEY_REGISTRY`, it must match `GATEWAY_API_KEY`; with a non-empty registry, it must match a registered key hash.

For an OpenAI-compatible client, use `/v1` as the base URL and select `rag-local`. The gateway root is also available at `GET /v1`; `GET /v1/api/tags` returns an Ollama-compatible listing containing the gateway model for clients that use Ollama-style discovery. `GET /v1/api/ps` returns an empty `models` list because the gateway does not track model residency, and `GET /v1/api/version` returns the gateway application version. Chat is supported through both OpenAI-compatible `POST /v1/chat/completions` and Ollama-compatible `POST /v1/api/chat`; both routes perform the same RAG retrieval before generation.

| Method and path | Purpose |
| --- | --- |
| `GET /healthz` | Liveness probe |
| `GET /readyz` | Configuration and Atlas readiness; retries Atlas initialization after a startup connection failure |
| `GET /metrics` | Administrator-only Prometheus HTTP/stage metrics and durable model usage/cost counters |
| `GET /v1/document-loader/jobs?limit=25` | List recent ingestion jobs for authorized tenants |
| `GET /v1/document-loader/jobs/{job_id}` | Get durable ingestion job progress and file outcomes |
| `POST /v1/document-loader/jobs/{job_id}/cancel` | Cancel a currently running ingestion job |
| `POST /v1/document-loader/jobs/{job_id}/retry` | Retry failed files from an allowed directory-based job |
| `DELETE /v1/document-loader/jobs` | Clear completed job history for authorized tenant(s) |
| `GET /v1/status` | Safe global status for the welcome page; reports Atlas, vector index, Ollama, and MongoDB AI API status without credentials; retries Atlas connections on refresh, without requiring a restart |
| `GET /tools/monitoring` | Live, administrator-authenticated request activity dashboard |
| `GET /v1/admin/monitoring` | Administrator-only in-memory request feed, in-flight calls, status totals, and per-route durations |
| `GET /v1/admin/usage?tenant_id=...` | Administrator-only durable token/cost totals by tenant, provider, operation and model |
| `GET /tools/evaluation` | Run retrieval and optional answer-quality evaluations and compare saved baselines |
| `GET /tools/playground` | Inspect retrieval or RAG chat, processing metrics, and an eight-option search benchmark |
| `POST /v1/evaluations/retrieval` | Evaluate retrieval and optionally answer quality; accepts `rerank_enabled`, `hybrid_enabled`, and `answer_quality` |
| `GET /v1/evaluations/retrieval?tenant_id=...` | List saved retrieval evaluation runs |
| `GET /v1/evaluations/retrieval/{run_id}` | Get a saved evaluation run and its case details |
| `GET /v1/evaluations/retrieval/{run_id}/compare/{baseline_id}` | Compare runs on the same tenant, top K, and labeled cases, including different search options |
| `POST /v1/document-loader/preview` | Extract and preview one uploaded document without ingesting it |
| `GET /v1/admin/environment` | Admin-only redacted settings snapshot |
| `PUT /v1/admin/environment` | Admin-only persistent settings update |
| `POST /v1/admin/environment/gateway-api-key` | Admin-only generation of a new key, returned once and not persisted until saved |
| `GET /v1/admin/ollama/models`, `GET /v1/admin/ollama/running`, `GET /v1/admin/ollama/version` | Admin-only installed models, running models, and Ollama version |
| `POST /v1/admin/ollama/pull` | Admin-only model download; accepts `model` |
| `POST /v1/admin/ollama/delete`, `POST /v1/admin/ollama/show`, `POST /v1/admin/ollama/stop` | Admin-only model deletion, inspection, or unload; accepts `model` |
| `POST /v1/admin/ollama/copy` | Admin-only model copy; accepts `source` and `destination` |
| `POST /v1/admin/ollama/context` | Admin-only context variant creation; accepts `model`, `context_size`, and optional `name` |
| `GET /v1` | Authenticated gateway status and compatibility routes |
| `GET /v1/models` | Advertise the configured gateway model |
| `GET /v1/api/tags` | Ollama-compatible model discovery for clients that append `/api/tags` to the configured base URL |
| `GET /v1/api/ps` | Ollama-compatible running-model status; empty because the gateway does not expose backend model process state |
| `GET /v1/api/version` | Ollama-compatible version response using the gateway application version |
| `POST /v1/api/chat` | Ollama-compatible chat route adapted to the gateway's RAG chat flow; optional `top_k` must be between 1 and 50 |
| `POST /v1/ingest` | Chunk, embed, and upsert a document |
| `DELETE /v1/documents/{document_id}` | Delete a document for `X-Tenant-ID` |
| `GET /v1/chunks/tenants` | List chunk and document statistics for authorized tenants |
| `GET /v1/chunks/documents?tenant_id=...` | List source documents and chunk counts for a tenant |
| `DELETE /v1/chunks/documents/{document_id}?tenant_id=...` | Delete one document's chunks |
| `DELETE /v1/chunks/tenant?tenant_id=...` | Delete every document and chunk in a tenant |
| `POST /v1/retrieve` | Inspect top-k chunks for a query; optional `top_k` must be between 1 and 50 |

The playground and retrieval evaluation accept optional per-request overrides for
`temperature` (0-2), `retrieval_num_candidates` (positive integer), and
`retrieval_min_score` (0-1). Leave these controls blank to use the environment
settings. Chat requests forward the effective temperature to Ollama; retrieval-only
evaluation records it with the run but does not generate an answer. The minimum
score applies to vector-only retrieval, including reranking; hybrid retrieval
continues to use reciprocal-rank fusion without this cutoff. Candidate count is
always raised to at least the vector result limit. Overrides do not change saved
environment settings, and evaluation results retain their effective values.
| `POST /v1/chat/completions` | Retrieve evidence, augment prompt, and call local Ollama; optional `top_k` must be between 1 and 50 |

The root URL (`/`) is a welcome page with links to the tools and API docs, a live global status check, and a visual diagram of document-ingestion and question-answering flows with component health indicators. Open `/tools/monitoring` and enter `GATEWAY_API_KEY` to watch recent API calls, in-flight requests, response codes, durations, and per-route totals; the feed is process-local, retains at most 500 completed calls, and refreshes every 1.5 seconds. Only matched route templates are recorded—request bodies and query-string values are not captured. `/tools/document-loader` accepts browser uploads by file/folder selection or drag-and-drop, as well as scanning allowed Gateway-host directories. Preview one selected upload before ingestion; extraction is temporary and does not send text to embeddings or Atlas, though PDF/image OCR sends rendered image data to the configured Ollama service. Open `/tools/ollama` to list, pull, copy, inspect, or delete Ollama models, create a context-window variant, inspect running models, and view model details including Ollama-supported reasoning levels; this page requires the administrator `GATEWAY_API_KEY`. Open `/tools/evaluation` to submit up to 100 question cases, choose reranking and hybrid search, and optionally evaluate generated answers. Compare saved runs using the same tenant, top K, evaluation mode, and labeled dataset. Open `/tools/playground` to inspect activity and per-request timing, token usage, retrieved-source scores, and optional expected-source hits. Its benchmark runs all eight combinations of reranking, hybrid search, and reasoning on/off, with answers, scores, timings, and token use available for comparison and Markdown clipboard export. Ollama reasoning can be set by `OLLAMA_REASONING_EFFORT` and overridden in the playground. The API accepts a registered tenant key for its allowed tenant(s), or `GATEWAY_API_KEY` as an administrator key when `API_KEY_REGISTRY` is enabled. Open `/tools/chunks` to review per-tenant statistics and documents, delete individual documents, or clear a tenant. The management pages use bearer authentication; registered keys remain limited to their authorized tenants. Tenant-wide deletion requires typing the tenant ID to confirm.

### Answer-quality evaluation

Retrieval-only evaluation remains the default. To evaluate answers, select the workbench checkbox or send `answer_quality: true` and a nonblank `expected_answer` for every case:

```json
{
  "tenant_id": "default",
  "answer_quality": true,
  "cases": [{
    "query": "How long are audit events retained?",
    "expected_document_ids": ["sample-docs/retention-policy.md"],
    "expected_answer": "Service audit events are retained for 90 days."
  }]
}
```

Each case retrieves evidence once, generates an answer using the regular RAG prompt and configured `OLLAMA_MODEL`, then asks the same model at temperature zero to judge it. This adds two Ollama calls per case, sends the question, reference, answer, and retrieved text to the configured Ollama endpoint, and can increase latency and usage. The judge must support JSON output; malformed judgments fail the run rather than producing a score. Retrieval latency still measures embedding and search only.

The judge returns scores from 0 to 1 for correctness against the reference, faithfulness to the retrieved evidence, support for cited claims, and coverage of claims needing citations, plus an explanation. The gateway independently counts exact `[S<number>]` occurrences with IDs matching retrieved sources and reports valid and invalid citations and their validity ratio. Citation support is unavailable without valid citations; validity is unavailable when there are no recognized citations; coverage is unavailable if the judge finds no claims needing citations. Numeric coverage is forced to zero when there are no valid citations. Run-level scores are means over applicable cases, with their case counts; comparisons include counts and show unavailable deltas as null. Scores and explanations are estimates, not ground truth or a security guarantee; validate them with human-labeled examples.

Runs persist generated and reference answers, judgments, and source metadata in the operations SQLite database, but not the retrieved text. Answer-quality comparisons additionally require identical reference answers and the same judge model. Existing retrieval-only runs remain available for retrieval-only comparison. Quality-mode token usage is recorded as `ollama:generation` and `ollama:evaluation_judge`.

Ingestion jobs and retrieval evaluation runs are stored in the local SQLite database configured by `OPERATIONS_DB_PATH` (default `data/rag_gateway_operations.sqlite3`). Keep this file on persistent storage and include it in the Gateway's backup/retention policy. The database contains ingestion metadata and evaluation queries/results, so protect it accordingly. Jobs still active at restart are marked `interrupted` and require a new import to continue. Failed files from directory-based jobs can be retried while the source files remain available under `DOCUMENT_LOADER_ROOTS`; browser-upload sources are temporary and must be uploaded again. Clearing history removes terminal job records but never deletes active jobs or ingested Atlas content. Docker Compose stores this database in the `rag-gateway-data` named volume. Request logs include a validated/generated `X-Request-ID` and route/status/duration fields as JSON. The authenticated `/metrics` endpoint exposes process-local Prometheus HTTP counters and `rag_gateway_processing_stage_duration_seconds` histograms, labeled only by internal processing stage (for example, embedding and Atlas search). These metrics reset when the Gateway restarts and are not intended as durable billing records.

### Request Diagnostics

See [MONITORING.md](MONITORING.md) for Grafana dashboards using Prometheus or
InfluxDB/Telegraf, OpenTelemetry/Tempo configuration, pricing and usage coverage.
`/metrics` now requires the administrator `GATEWAY_API_KEY`, including when the
tenant-key registry is enabled. It exports durable model usage/cost counters
alongside the existing process-local HTTP/stage metrics. Model usage is stored
in the `model_usage` table in `OPERATIONS_DB_PATH`; missing usage and prices stay
unknown, not zero. `MODEL_PRICING` supplies your USD rates by upstream model.

Tracing is disabled by default. Set `OTEL_TRACES_ENABLED=true` and point
`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` at an approved OTLP/HTTP collector to export
request and stage spans. `rag.request_id` correlates spans with `X-Request-ID`;
the trace ID is included in request diagnostics. No prompt, answer, evidence,
raw URL or exception message is included in these spans.

For a 502, retain the response's `X-Request-ID` and search for that ID in the
Gateway container logs or `/tools/monitoring`. The monitoring page supports
outcome filters, request-ID search, and expandable processing details. Chat and
retrieval details include the current stage, measured stage durations, effective
options, configured model, retrieved-source count, response size, and token usage
when the upstream returns it. Evaluation requests also report case progress.

Failed requests produce structured JSON logs at ERROR level for server/upstream
failures, or WARNING for client errors. Safe diagnostics identify exception
types, upstream HTTP status/host when available, and file/function/line locations.
Raw exception messages, upstream error bodies, prompts, evidence, answers,
authorization headers, full URLs and query-string values are not copied into
this request telemetry. Successful requests remain INFO-level events.

A stream can fail after HTTP 200 has already been sent. Such calls retain their
actual HTTP status but have `outcome=error`, appear as stream errors in the live
monitor, and count toward its failed-request and per-route error totals.
Prometheus HTTP status counters continue to reflect the actual transport status.
The processing-stage histogram reports wall-clock durations independently of
routes and requests. Atlas empty/low-score retrieval warnings include the request
ID when emitted during a request.
Each query has a stacked time-contribution chart in the live monitor, with stage
durations, percentages and the current stage's elapsed time. Embedding, Atlas
vector search, lexical search and Ollama are measured independently. Native
For vector-only retrieval, Atlas `$rerank` executes inside the vector aggregation,
so its client-visible duration is shown as **Vector + rerank**. For hybrid retrieval,
reranking executes after fusion in a separate aggregation and is measured as
**Reranking fused results** (`atlas_hybrid_rerank`). No extra search or explain
requests are issued to estimate a split.

These are Gateway-observed wall-clock durations: embedding includes the embedding
API call; Atlas timings include aggregation and cursor consumption; Ollama includes
network transfer and, for streams, response delivery/backpressure. They are not
database-internal execution or pure GPU inference measurements. The enclosing
`retrieval` total remains in the raw details but is excluded from the chart when
its child stages are available, preventing double counting. **Other / app** covers
the remaining request time, including scheduling, fusion, serialization and
unattributed work. Disabled, pending and unreached stages are labeled separately
from measured zero-duration stages. Missing fields are unavailable, not zero.

Batch retrieval evaluations show a batch overview and individual case charts in
expanded processing details, including partial timings for failed cases. Case
numbers are retained without copying question text or document content into
request telemetry. Fine-grained Atlas work runs in a worker thread so status
polling remains responsive while a query is waiting for MongoDB.

Example ingestion body:

```json
{
  "tenant_id": "default",
  "document_id": "handbook/leave-policy.md",
  "text": "Employees receive ...",
  "metadata": {"source": "handbook/leave-policy.md", "department": "people"}
}
```

Ingestion recognizes Markdown ATX and Setext headings and prefixes each section's chunks with the applicable heading hierarchy before embedding and storage. HTML titles/headings, DOCX title/heading styles, and PowerPoint slide titles are converted to headings by the loader; OCR headings depend on the parser's output. Headings inside fenced code blocks are not treated as sections. Text without recognized headings retains character-based chunking. The prefix counts toward `CHUNK_SIZE` and leaves at least one quarter of it for section text; nearest headings take priority, and headings too long to fit are stored separately. Overlap is capped at half the remaining section-text budget when a prefix is present.

Existing indexed documents are not migrated automatically. Re-ingest them to apply the new chunking; the document loader will reprocess previously indexed files when their stored chunking policy differs.

Use the same tenant ID at ingestion and query time. `X-Tenant-ID` selects retrieval, chat, and deletion tenant and defaults to `DEFAULT_TENANT_ID`; ingestion sets `tenant_id` in its JSON body. Atlas applies the tenant filter. In shared-key mode callers can choose a tenant ID. With `API_KEY_REGISTRY`, the requested tenant must be in the authenticated key's allowlist. This is key-to-tenant authorization, not per-user identity or document-level ACL filtering.

## RAG Pipelines

The gateway supports pluggable pipelines covering indexing through retrieval:

- **Atlas** (default): Voyage embeddings through the MongoDB AI API, Atlas Vector Search, optional Atlas Search hybrid and `$rerank`.
- **Qdrant (open)**: embeddings from Ollama (`bge-m3` by default), Qdrant dense search, optional BM25 sparse hybrid search, and optional reranking with an Ollama-hosted reranker model. No cloud service is involved. Install with `pip install ".[qdrant]"`, and set `OLLAMA_EMBEDDING_DIMENSIONS` to the model's output size.

Define pipelines with `RAG_PIPELINES`, for example `{"atlas":{"type":"atlas"},"open":{"type":"qdrant"}}`. A pipeline is chosen per request by the optional `pipeline` field (ingest, retrieve, chat and evaluation bodies, and the document-loader and chunk tools), otherwise by `TENANT_PIPELINES`, otherwise by `DEFAULT_RAG_PIPELINE`. Pipelines have separate stores, so a document must be ingested into the pipeline that will serve it; the web tools show the pipeline in use. Without `RAG_PIPELINES`, behavior is unchanged from the Atlas-only gateway.

At most one Atlas pipeline can be defined; any number of Qdrant pipelines can be, each overriding the flat `QDRANT_*` / `OLLAMA_EMBEDDING_*` settings with optional `label`, `qdrant_url`, `qdrant_collection`, `embedding_model`, `embedding_dimensions`, `embedding_query_prefix`, `embedding_document_prefix`, `retrieval_min_score` and `rerank_model` fields:

```json
{"atlas":{"type":"atlas"},
 "local":{"type":"qdrant","label":"bge-m3 + Qwen3 rerank","rerank_model":"dengcao/Qwen3-Reranker-0.6B:Q8_0"},
 "nomic":{"type":"qdrant","qdrant_collection":"rag_nomic","embedding_model":"nomic-embed-text","embedding_dimensions":768,"embedding_query_prefix":"search_query: ","embedding_document_prefix":"search_document: "}}
```

| | Atlas | Qdrant |
| --- | --- | --- |
| Embeddings | Voyage via MongoDB AI Models API | Ollama `/api/embed` |
| Vector search | Atlas Vector Search | Qdrant dense vectors (cosine) |
| Hybrid | Atlas Search + RRF | Qdrant BM25 sparse vectors + RRF |
| Reranking | Atlas Native Reranking (`RETRIEVAL_RERANK_MODEL`) | Ollama reranker (`QDRANT_RERANK_MODEL`) |
| Score scale | cosine normalized to 0..1 (`RETRIEVAL_MIN_SCORE`) | raw cosine -1..1 (`QDRANT_RETRIEVAL_MIN_SCORE`) |
| Data boundary | MongoDB cloud services | your hosts only |

Scores are not comparable across pipelines; compare pipelines with the evaluation workbench, which records the pipeline of each run and warns when comparing runs from different pipelines. `/v1/status` reports every pipeline with its components, capabilities and health; for Qdrant pipelines that includes whether the embedding and reranker models are installed in Ollama.

## Configuration

See `.env.example`. Important settings:

The authenticated settings editor is available at `/tools/environment`. Enter the current `GATEWAY_API_KEY` in the page to load or save configuration; it can update all application settings, including credentials, without displaying existing secret values. **Generate new GATEWAY_API_KEY** creates a cryptographically random key and displays it once in the page so it can be copied. Copy it before saving: the server does not persist or return generated keys from the generation endpoint, and the settings page hides it again after save. Saving writes `.env` atomically with owner-only permissions; restart the Gateway and update clients to apply a rotated key. Blank secret inputs preserve the current value; use the corresponding Clear checkbox to remove an optional secret. Configure and use this page only over localhost or a trusted HTTPS connection. `GATEWAY_API_KEY` also acts as the administrator credential for the document-loader and chunks-management tools, even when `API_KEY_REGISTRY` is configured; registry-only keys remain scoped to their allowed tenants. By default, process environment variables take precedence over `.env`. The `infra/rag-gateway-compose.yaml` deployment opts into the reverse precedence so settings saved through the editor persist across container restarts; its environment variables act as defaults until settings are saved. Uvicorn command-line options such as `--host` and `--port` remain controlled by the launcher.

| Setting | Default | Meaning |
| --- | --- | --- |
| `MONGODB_URI` | empty | Atlas SRV connection URI |
| `MONGODB_API_MODEL_ENDPOINT` | `ai.mongodb.com` | MongoDB API model service hostname |
| `MONGODB_API_KEY` | empty | Key used for embedding requests and the startup model check |
| `ATLAS_VECTOR_INDEX` | `rag_chunks_vector` | Atlas Vector Search index |
| `ATLAS_SEARCH_INDEX` | `rag_chunks_text` | Atlas Search index used for hybrid retrieval |
| `VOYAGE_EMBEDDING_MODEL` | `voyage-4` | Model used for documents and queries |
| `EMBEDDING_DIMENSIONS` | `1024` | Must match model output and Atlas index |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Local Ollama OpenAI-compatible API |
| `RAG_PIPELINES` | `{}` | JSON map of pipeline ID to `{"type":"atlas"\|"qdrant", ...}`; empty means one Atlas pipeline. At most one Atlas pipeline |
| `DEFAULT_RAG_PIPELINE` | first pipeline | Pipeline used when neither the request nor the tenant selects one |
| `TENANT_PIPELINES` | `{}` | JSON map of tenant ID to pipeline ID |
| `QDRANT_URL` / `QDRANT_API_KEY` | `http://localhost:6333` / empty | Qdrant endpoint and optional key |
| `QDRANT_COLLECTION` | `rag_chunks` | Qdrant collection; `QDRANT_AUTO_CREATE` (default `true`) creates it |
| `QDRANT_RETRIEVAL_MIN_SCORE` | `0.4` | Minimum dense score for Qdrant pipelines |
| `QDRANT_RERANK_MODEL` | empty | Ollama reranker model for Qdrant pipelines, for example `dengcao/Qwen3-Reranker-0.6B:Q8_0`. Each candidate is scored through `/api/generate` with the Qwen3-Reranker prompt; the score is P(yes) from the token logprobs (requires Ollama 0.12.11+). Leave empty to disable. Atlas pipelines use `RETRIEVAL_RERANK_MODEL` instead. |
| `OLLAMA_RERANK_BASE_URL` | empty | Ollama URL for reranking; blank reuses the embedding URL |
| `OLLAMA_RERANK_CONCURRENCY` | `4` | Parallel rerank scoring requests; align with Ollama's `OLLAMA_NUM_PARALLEL` |
| `OLLAMA_EMBEDDING_MODEL` | `bge-m3` | Ollama embedding model for Qdrant pipelines |
| `OLLAMA_EMBEDDING_DIMENSIONS` | `1024` | Must match the model and the Qdrant collection |
| `OLLAMA_EMBEDDING_BASE_URL` | empty | Ollama URL for embeddings; blank reuses `OLLAMA_BASE_URL` |
| `OLLAMA_EMBEDDING_QUERY_PREFIX` / `OLLAMA_EMBEDDING_DOCUMENT_PREFIX` | empty | Optional prefixes for models that require them |
| `OLLAMA_MODEL` | `qwen3.5:9b` | Exact locally installed model tag |
| `OLLAMA_REASONING_EFFORT` | empty | Optional model-supported reasoning level; blank preserves the model default |
| `UPSTREAM_TIMEOUT_SECONDS` | `180` | Timeout for chat and embedding upstream requests |
| `OLLAMA_ADMIN_TIMEOUT_SECONDS` | `1800` | Timeout for long-running Ollama administration requests such as model pulls |
| `OTEL_TRACES_ENABLED` | `false` | Opt-in export of safe request/stage traces |
| `OTEL_SERVICE_NAME` | `rag-gateway` | Trace service identity |
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` | `http://localhost:4318/v1/traces` | Full OTLP/HTTP traces receiver URL |
| `OTEL_TRACES_SAMPLE_RATIO` | `1.0` | Sampling probability for new root traces; incoming parent decisions are respected |
| `MODEL_PRICING` | `{}` | USD rate map keyed by `provider:operation:model`; see [MONITORING.md](MONITORING.md) |
| `TEMPERATURE` | `0.8` | Default chat sampling temperature (0-2); configurable in environment settings |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1200` / `150` | Character-based chunking; tune with evaluation |
| `EMBEDDING_BATCH_SIZE` | `64` | Maximum texts in one embedding request (also constrained by the estimated token budget) |
| `RETRIEVAL_TOP_K` | `5` | Maximum retrieved chunks per request |
| `RETRIEVAL_NUM_CANDIDATES` | `100` | Minimum number of vector-search candidates requested |
| `RETRIEVAL_MIN_SCORE` | `0.72` | Minimum Atlas vector score accepted as evidence; calibrate against an evaluation set |
| `RETRIEVAL_RERANK_ENABLED` | `false` | Enables the Atlas `$rerank` stage after vector search |
| `RETRIEVAL_RERANK_MODEL` | `rerank-2.5` | Voyage reranking model used when reranking is enabled |
| `RETRIEVAL_RERANK_CANDIDATES` | `100` | Maximum vector-only or fused hybrid candidates sent to `$rerank` (1–1,000; at least top K) |
| `RETRIEVAL_HYBRID_ENABLED` | `false` | Enables tenant-filtered vector + Atlas Search fusion |
| `RETRIEVAL_HYBRID_CANDIDATES` | `100` | Maximum candidates from each hybrid search branch (1–1,000) |
| `API_KEY_REGISTRY` | `{}` | JSON map of SHA-256 bearer-key hashes to allowed tenant IDs; overrides the shared key when non-empty |
| `DOCUMENT_LOADER_ENABLED` | `false` | Enables the authenticated browser loader and its job APIs |
| `DOCUMENT_LOADER_ROOTS` | `[]` | JSON array of directories the browser loader is allowed to scan |
| `DOCUMENT_LOADER_MAX_ACTIVE_JOBS` | `2` | Maximum concurrent browser loader jobs |
| `OPERATIONS_DB_PATH` | `data/rag_gateway_operations.sqlite3` | SQLite file for durable ingestion and retrieval-evaluation history |
| `DOCUMENT_PARSER_MODEL` | `glm-ocr:latest` | Ollama model used to parse PDF pages and images |
| `DOCUMENT_PARSER_TIMEOUT_SECONDS` | `300` | Timeout for an Ollama parsing request |

After the gateway starts, a background check logs Ollama model discovery and checks the configured chat/document-parser model tags. It also pings MongoDB Atlas, checks whether the configured `ATLAS_VECTOR_INDEX` exists and is queryable, and lists the distinct `tenant_id` values present in the configured collection. These diagnostics log the host and database/collection connection result without exposing URI credentials. When `MONGODB_API_KEY` is set, the check sends a small embeddings smoke request to `MONGODB_API_MODEL_ENDPOINT` using `VOYAGE_EMBEDDING_MODEL` and compares its returned vector size with `EMBEDDING_DIMENSIONS`. The smoke request uses the same MongoDB AI API endpoint and key used by ingestion, and may count toward API usage. Missing or unavailable integrations are logged but do not prevent the gateway from starting. Without `MONGODB_API_KEY`, the MongoDB AI API model check is logged as skipped, and embedding requests will fail with a configuration error.

Each stored chunk also records `embedding_model`, `embedding_dim`, `chunk_policy`, and a SHA-256 hash of its chunk text. The loader uses the stored source hash, parser model, embedding configuration, and chunking policy to skip unchanged files; there is no automatic re-embedding migration.

## Verification

```bash
python -m pytest -q
ruff check src tests scripts
```

## Limitations and next improvements

- DOCX/PPTX extraction currently reads text and tables but not embedded images; the configured Ollama OCR model is used for PDF pages and standalone image files.
- Atlas pipelines store chunk text and vectors together in Atlas. Atlas and its AI model endpoint are cloud services; do not ingest restricted content without approval, or use a Qdrant pipeline.
- Tenant-scoped API keys are optional and configured statically through `API_KEY_REGISTRY`. There is no user identity provider, dynamic tenant provisioning, or document-level ACL enforcement.
- Retrieval uses tenant-filtered vector search, optional hybrid fusion (Atlas Search or Qdrant BM25), and optional reranking (Atlas `$rerank` or an Ollama reranker). Atlas hybrid search requires the separate `rag_chunks_text` Atlas Search index. Atlas reranking requires MongoDB 9.0+ and Native Reranking enabled in Atlas project settings; the `rerank-3` and `rerank-3-lite` models additionally require an M10+ cluster. Ollama reranking scores each candidate with one generation request, so its latency grows with `RETRIEVAL_RERANK_CANDIDATES`; it currently supports Qwen3-Reranker-style models. Additional metadata/ACL filters and query rewriting are not implemented; evaluate them against a labeled test set before adding them.
- Documents are not migrated between pipelines; switching a tenant to another pipeline requires re-ingesting its documents there.
- Embedding model, dimensions, chunking policy, and per-chunk content hash are recorded, but there is no automated re-embedding migration, incremental ingestion manifest, or deleted-file synchronization.
- Chunking normalizes text into character-based chunks. Chat and retrieve request bodies also use manual rather than complete typed-schema validation.
- Automated answer-quality scores are approximate model judgments, not verified ground truth. Review samples manually and calibrate against human labels; the configured answer model also acts as the judge and may exhibit self-preference. MongoDB Native Reranking may incur usage-based charges.

## References

- [MongoDB Atlas Vector Search](https://www.mongodb.com/docs/atlas/atlas-vector-search/)
- [MongoDB Vector Search query stage](https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-stage/)
- [MongoDB `$rerank` aggregation stage](https://www.mongodb.com/docs/vector-search/query/aggregation-stages/rerank/)
- [Qdrant hybrid queries](https://qdrant.tech/documentation/concepts/hybrid-queries/)
- [Qwen3-Reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)
- [Ollama OpenAI compatibility](https://github.com/ollama/ollama/blob/main/docs/openai.md)
- [Open WebUI OpenAI-compatible connections](https://docs.openwebui.com/getting-started/api-endpoints/)
- [FastAPI deployment](https://fastapi.tiangolo.com/deployment/)

## License

This project is distributed under the [MIT License](LICENSE).
