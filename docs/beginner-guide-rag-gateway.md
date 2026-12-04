# Beginner's Guide: Atlas RAG Gateway

> **Project status:** Atlas RAG Gateway is an independent personal project. It is not affiliated with, sponsored by, or endorsed by MongoDB, Inc.

This guide explains how the application turns documents into answers with sources, where the main responsibilities live in the code, and how a client such as Open WebUI or Hermes uses it. Read the [story behind the project](project-story.md) for its design motivation, or use the [French version](guide-debutant-rag-gateway.md).

Despite its name, the gateway is no longer Atlas-only. It runs one or more pluggable **RAG pipelines** side by side: the default **Atlas** pipeline (managed embeddings and search on MongoDB) and an optional **Qdrant** pipeline that keeps embeddings, search, and reranking entirely on your own hosts. Answer generation always uses your local Ollama service.

## 1. The Basics

### RAG: retrieve before answering

A language model answers using what it learned during training and the text it receives in its conversation. It does not automatically know your organization's private documents, and it can produce a plausible but inaccurate answer.

RAG, short for *Retrieval-Augmented Generation*, adds a search step before generation:

1. Turn the question into a search representation.
2. Find relevant passages in a document collection.
3. Add those passages to the conversation as evidence.
4. Ask the model to answer from that evidence and say when evidence is missing.

The gateway orchestrates this sequence. The local Ollama model generates the answer; a *RAG pipeline* converts text into search vectors and retrieves passages.

### RAG pipelines: interchangeable retrieval back ends

A pipeline covers everything from indexing to retrieval: an embedding model, a vector store, optional lexical (keyword) search for hybrid retrieval, and an optional reranker. Two pipeline types exist and can run at the same time:

| | Atlas pipeline (`type: "atlas"`, default) | Qdrant pipeline (`type: "qdrant"`, fully local) |
| --- | --- | --- |
| Embeddings | Voyage model (`voyage-4`) through the MongoDB AI Models API | Ollama embedding model (`bge-m3` by default) |
| Vector store | MongoDB Atlas Vector Search | Qdrant dense vectors (cosine) |
| Hybrid search | Atlas Search text index + reciprocal-rank fusion | Qdrant BM25 sparse vectors + reciprocal-rank fusion |
| Reranking | Atlas Native Reranking (`$rerank`) | Reranker model hosted by Ollama |
| Score scale | Normalized cosine, `0..1` | Raw cosine, `-1..1` |
| Data boundary | Text goes to MongoDB cloud services | Nothing leaves your Ollama and Qdrant hosts |

Pipelines are declared in `RAG_PIPELINES`, a JSON map from a pipeline ID to its definition, for example `{"atlas":{"type":"atlas"},"open":{"type":"qdrant"}}`. Leaving it empty keeps the original behavior: a single Atlas pipeline. At most one Atlas pipeline can be defined, but you can define several Qdrant pipelines (for example with different collections or embedding models).

Each request is routed to exactly one pipeline, in this order:

1. the optional `pipeline` field of the request (ingestion, retrieval, chat, evaluation, document loader, and chunk tools);
2. otherwise the tenant binding in `TENANT_PIPELINES` (tenant ID → pipeline ID);
3. otherwise `DEFAULT_RAG_PIPELINE` (the first configured pipeline when blank).

Each pipeline has its **own store**: a document ingested through the Atlas pipeline cannot be found by a Qdrant pipeline, and vice versa. Ingest each document into the pipeline that will answer questions about it. Pipelines are built lazily, so a request served by Qdrant never opens a MongoDB connection.

For a detailed walkthrough of each pipeline, see [Atlas data flow](atlas-data-flow.md) and [Qdrant data flow](qdrant-data-flow.md).
### Embeddings: represent meaning as a vector

An embedding is a list of numbers calculated from text. Texts with similar meanings tend to produce nearby vectors. This makes it possible to find passages related to a question even when they do not use exactly the same words.

The Atlas pipeline requests the `voyage-4` embedding model through MongoDB's AI Models API to produce 1024-dimensional vectors. The same model is used for documents and questions, with distinct modes (`document` and `query`). The model's output dimensions, the `EMBEDDING_DIMENSIONS` setting, and the Atlas index must match.

The Qdrant pipeline calls Ollama's `/api/embed` endpoint with `OLLAMA_EMBEDDING_MODEL` (default `bge-m3`, 1024 dimensions). Models that expect different query and document instructions can use `OLLAMA_EMBEDDING_QUERY_PREFIX` and `OLLAMA_EMBEDDING_DOCUMENT_PREFIX`. Here too, the model, `OLLAMA_EMBEDDING_DIMENSIONS`, and the Qdrant collection size must agree; the gateway refuses to use a collection whose dimensions differ.

Both pipelines compare vectors with cosine similarity, but they do not report it on the same scale. Atlas returns a normalized score between 0 and 1, and vector-only retrieval discards results below `RETRIEVAL_MIN_SCORE` (default `0.72`). Qdrant returns the raw cosine value, between -1 and 1, filtered by `QDRANT_RETRIEVAL_MIN_SCORE` (default `0.4`). **Scores from the two pipelines are not comparable.** Treat both thresholds as starting points to evaluate against your own questions, not a universal guarantee of relevance.

### Chunking: split a document into passages

A whole document is often too long to use as one search result. *Chunking* splits it into shorter passages that can be retrieved separately. Chunking is shared by all pipelines.

The current code normalizes whitespace and line breaks, splits text into chunks of about `CHUNK_SIZE` characters, and keeps `CHUNK_OVERLAP` characters in common between neighboring chunks. Overlap reduces the chance of cutting an idea exactly at a chunk boundary.

Chunking is section-aware. Markdown headings (`#` style and underlined style) split the text into sections, and each chunk is prefixed with its heading hierarchy, so a passage keeps the titles of its section and parent sections (for example "Leave policy" and "Parental leave") even when it is retrieved on its own. The document loader converts HTML titles/headings, DOCX title and heading styles, and PowerPoint slide titles into headings; OCR headings depend on the parser output. Headings inside fenced code blocks are ignored, and text without headings keeps plain character-based chunking. Sizes are still counted in characters, not tokens, and the heading prefix counts toward `CHUNK_SIZE`.

The chunking policy is stored with each chunk. Already indexed documents are not migrated automatically: re-ingest them to apply new chunking. The document loader detects the policy change and reprocesses those files.

### Reranking: reorder search results

Vector search selects candidate passages. A *reranker* examines the question and candidates together, then reorders them by relevance. Reranking is disabled by default. Set `RETRIEVAL_RERANK_ENABLED=true` to enable it for every pipeline that supports it, or send `rerank_enabled: true` for one request. `RETRIEVAL_RERANK_CANDIDATES` (default `100`, maximum `1,000`) limits the candidate pool. The reranked order is used for returned results, while the minimum score continues to filter on the original vector-search score.

- **Atlas pipeline:** MongoDB's `$rerank` stage (Atlas Native Reranking) runs after tenant-filtered vector search, with the model chosen by `RETRIEVAL_RERANK_MODEL` (default `rerank-2.5`). It requires MongoDB 9.0 or later and must be enabled in Atlas project settings. It adds inference latency and usage-based cost, and the query and candidate text are sent to MongoDB's reranking service; check current service terms and data policies before enabling it for sensitive content.
- **Qdrant pipeline:** a reranker model hosted by your Ollama service, set by `QDRANT_RERANK_MODEL` (for example `dengcao/Qwen3-Reranker-0.6B:Q8_0`; blank disables reranking). Ollama has no dedicated rerank endpoint, so the gateway scores each (question, passage) pair through `/api/generate` with the Qwen3-Reranker prompt and reads the probability of the answer "yes" from the token log-probabilities; the result is a score between 0 and 1. This requires Ollama 0.12.11 or later. `OLLAMA_RERANK_CONCURRENCY` (default `4`) sets how many pairs are scored in parallel; align it with Ollama's `OLLAMA_NUM_PARALLEL`.

If reranking is enabled globally but a pipeline has no reranker, that pipeline simply skips it. Explicitly requesting `rerank_enabled: true` on such a pipeline returns an error instead.

### Hybrid search: combine meaning and keywords

Hybrid retrieval runs tenant-filtered vector search and a keyword search, then merges both ranked lists using reciprocal-rank fusion (RRF). This can find semantically related passages as well as passages containing important terms such as product codes or names. It is opt-in: set `RETRIEVAL_HYBRID_ENABLED=true`, or enable it for one request with `hybrid_enabled: true`. `RETRIEVAL_HYBRID_CANDIDATES` limits each branch.

- **Atlas pipeline:** the keyword branch is Atlas Search. Create a separate Atlas Search index named `ATLAS_SEARCH_INDEX` (default `rag_chunks_text`) using [`infra/atlas-search-index.json`](../infra/atlas-search-index.json); it maps chunk `text` and tokenized `tenant_id`.
- **Qdrant pipeline:** the keyword branch uses BM25 sparse vectors computed by the gateway at ingestion time (lower-cased, accent-folded words, suitable for French and English) and stored next to the dense vector. Qdrant applies the IDF weighting at query time; no extra index needs to be created by hand.

Hybrid `score` is the fused rank score, not the vector score, so it uses yet another scale. The minimum vector score applies to the vector branch before fusion, while keyword-only matches remain eligible. The response includes branch scores (`vector_score`, `lexical_score`) when available.

### Reasoning effort: tune Ollama thinking

Set `OLLAMA_REASONING_EFFORT` to a level supported by the configured Ollama model; leave it blank to keep that model's default. The playground's **Reasoning effort** field can override the setting for one chat request. Values are model-specific, so check the model's Ollama metadata; unsupported levels may fall back to its default. This option configures thinking effort and does not expose the model's reasoning trace in the playground.

### Playground and retrieval evaluation

The playground shows request activity, elapsed time, token usage when Ollama reports it, retrieved source scores, and an optional expected-source hit rate. The hit rate compares returned document IDs with expected IDs; it is not answer-accuracy scoring. A **pipeline** selector chooses which configured pipeline serves the request (or leaves the choice to the tenant binding and default). Its benchmark runs the same chat question across all eight reranking, hybrid-search, and reasoning on/off combinations. Results include answers, source scores, timings, and token use, and can be copied as a Markdown table. Reasoning-on uses the entered effort or `high` when blank; reasoning-off requests `none`.

The evaluation workbench accepts up to 100 labeled cases, a pipeline choice, and independent reranking and hybrid-search checkboxes. It measures retrieval with hit rate, recall, MRR (how high the first expected document appears), and latency. Saved runs store the pipeline and the effective option values and use a name like `tenant=default | rerank=on | hybrid=off`. Runs can be compared when tenant, top K, and labeled dataset match; the rerank/hybrid settings may differ so their retrieval metrics can be compared. Comparing runs from different pipelines shows a warning, because their stores and score scales differ. Existing runs created before option tracking show the flags as unknown.

Answer-quality evaluation is opt-in. Tick the answer-quality checkbox (or send `answer_quality: true`) and give every case an `expected_answer`. For each case, the gateway retrieves evidence once, generates an answer with the normal RAG prompt and `OLLAMA_MODEL`, then asks the same Ollama model, at temperature zero, to act as a judge. The judge returns scores from 0 to 1 for **correctness** against the reference answer, **faithfulness** to the retrieved evidence, and **citation quality** (whether cited claims are supported and whether claims needing a citation have one), plus an explanation. The gateway also counts `[S1]`-style citations itself and reports valid and invalid ones. This adds two Ollama calls per case. The scores are estimates, not ground truth: validate them against a few human-labeled examples.

## 2. At a Glance

The gateway, its clients, and Ollama run on your workstation or local network. What leaves that environment depends on the pipeline: the Atlas pipeline sends document and question text to MongoDB's AI model endpoint and stores chunks and vectors in Atlas, while the Qdrant pipeline only talks to your own Ollama and Qdrant hosts. Answer generation always stays on the configured Ollama service.

```mermaid
flowchart LR
    subgraph Local["Your workstation or local network"]
        Docs["Documents: .txt/.md, PDF, Office, images"]
        Script["scripts/ingest_folder.py or document loader"]
        UI["Open WebUI"]
        Agent["Hermes or another OpenAI-compatible client"]
        GW["FastAPI: RAG Gateway"]
        Router{"Pipeline router<br/>request > tenant > default"}
        Ollama["Ollama: chat model"]
        subgraph QdrantPipe["Qdrant pipeline (fully local)"]
            OEmb["Ollama embeddings (bge-m3)"]
            Qdrant["Qdrant: dense + BM25 sparse"]
            ORerank["Ollama reranker (optional)"]
        end
        Docs --> Script
        Script -->|"POST /v1/ingest"| GW
        UI -->|"POST /v1/chat/completions"| GW
        Agent -->|"POST /v1/chat/completions"| GW
        GW --> Router
        Router --> OEmb --> Qdrant -.-> ORerank
        GW -->|"augmented prompt"| Ollama
    end

    subgraph Cloud["Atlas pipeline (cloud services)"]
        Voyage["MongoDB AI Models API: Voyage embeddings"]
        Atlas["MongoDB Atlas: Vector Search + Atlas Search"]
        ARerank["Atlas Native Reranking (optional)"]
    end

    Router -->|"document or question text"| Voyage
    Voyage --> Atlas -.-> ARerank
```

The welcome page (`/`) draws this architecture live in its **Gateway architecture and live flow** panel. It has two lanes, *Document ingestion* and *Question answering*, and one dashed band per configured pipeline: embedding → store for ingestion; query embedding → vector search (plus optional keyword search fused with RRF) → optional reranker → Ollama chat → grounded answer for questions. Each node is colored by its current health, so a missing Ollama model or an unreachable Qdrant or Atlas service is visible at a glance.

## 3. Code Structure

Application code is under `src/rag_gateway/`. Each module has one main responsibility. Everything that depends on a specific embedding model, vector store, or reranker lives in the `pipelines/` package; the rest of the gateway only talks to the common `RagPipeline` interface.

| File | Responsibility |
| --- | --- |
| [main.py](../src/rag_gateway/main.py) | Starts FastAPI, checks authentication, exposes HTTP routes, selects the pipeline for each request, and coordinates ingestion, retrieval, and generation. |
| [config.py](../src/rag_gateway/config.py) | Reads environment settings, validates values such as chunk size and overlap, and parses `RAG_PIPELINES`, `DEFAULT_RAG_PIPELINE`, and `TENANT_PIPELINES`. |
| [models.py](../src/rag_gateway/models.py) | Defines request and response bodies (ingestion, document loader, evaluation), including the optional `pipeline` field. |
| [chunking.py](../src/rag_gateway/chunking.py) | Splits text into overlapping, section-aware chunks that keep their headings. |
| [rag.py](../src/rag_gateway/rag.py) | Retrieves sources through the selected pipeline, assembles them into the prompt with sanitized evidence, and extracts a query from chat history. |
| [answer_evaluation.py](../src/rag_gateway/answer_evaluation.py) | Builds the Ollama judge prompt, validates its JSON judgment, and counts valid and invalid `[S1]`-style citations. |
| [document_loader.py](../src/rag_gateway/document_loader.py) | Scans directories, extracts multiple formats, calls the configured Ollama OCR model for pages/images, and reports progress. |
| [operations.py](../src/rag_gateway/operations.py) | SQLite store for durable ingestion jobs and evaluation runs. |
| [observability.py](../src/rag_gateway/observability.py), [telemetry.py](../src/rag_gateway/telemetry.py) | Request monitoring, processing-stage timings, Prometheus metrics, OpenTelemetry traces, and model usage/cost records. |
| [environment.py](../src/rag_gateway/environment.py) | Redacted settings snapshot and atomic `.env` saving for the environment editor. |
| [runner.py](../src/rag_gateway/runner.py), [\_\_main\_\_.py](../src/rag_gateway/__main__.py) | Start Uvicorn with `GATEWAY_BIND_ADDRESS` and `GATEWAY_PORT` (`python -m rag_gateway`). |
| [store.py](../src/rag_gateway/store.py), [voyage.py](../src/rag_gateway/voyage.py) | Thin compatibility shims that re-export `AtlasStore` and `VoyageEmbedder` from the `pipelines` package. |
| [pipelines/base.py](../src/rag_gateway/pipelines/base.py) | The `RagPipeline` interface (index, retrieve, delete, list, health), capabilities (hybrid, rerank, score kind), and pipeline errors. |
| [pipelines/registry.py](../src/rag_gateway/pipelines/registry.py) | `PipelineRouter`: chooses the pipeline (request > tenant > default) and builds pipelines lazily. |
| [pipelines/atlas/pipeline.py](../src/rag_gateway/pipelines/atlas/pipeline.py), [pipelines/atlas/store.py](../src/rag_gateway/pipelines/atlas/store.py) | Atlas pipeline: Voyage embeddings, then `AtlasStore` writes, replaces, deletes, and searches chunks with Vector Search, Atlas Search hybrid, and `$rerank`. |
| [pipelines/qdrant/pipeline.py](../src/rag_gateway/pipelines/qdrant/pipeline.py) | Qdrant pipeline: collection creation, tenant-filtered dense and hybrid search, RRF fusion, optional reranking, and health checks. |
| [pipelines/qdrant/sparse.py](../src/rag_gateway/pipelines/qdrant/sparse.py) | BM25 sparse-vector encoder used for Qdrant keyword search. |
| [pipelines/embedders/voyage.py](../src/rag_gateway/pipelines/embedders/voyage.py) | Calls the MongoDB AI model endpoint, batches texts, and retries selected transient errors. |
| [pipelines/embedders/ollama.py](../src/rag_gateway/pipelines/embedders/ollama.py) | Calls Ollama `/api/embed` for Qdrant pipelines, with batching and optional query/document prefixes. |
| [pipelines/rerankers/ollama.py](../src/rag_gateway/pipelines/rerankers/ollama.py) | Scores (question, passage) pairs with an Ollama-hosted reranker model. |
| [static/](../src/rag_gateway/static/) | Web tools (welcome page, playground, evaluation, document loader, chunks, monitoring, environment, Ollama); `pipelines.js` is the shared pipeline selector. |
| [scripts/ingest_folder.py](../scripts/ingest_folder.py) | Scans a local folder and sends text/Markdown files to the API. |
| [scripts/document_loader.py](../scripts/document_loader.py) | CLI for the Ollama multi-format loader. |
| [infra/atlas-vector-index.json](../infra/atlas-vector-index.json) | Example Vector Search index definition to create in Atlas (Atlas pipeline only). |
| [compose.yaml](../compose.yaml) | Describes the optional Docker Compose deployment; the image includes the `loader` and `qdrant` extras. |

### Main HTTP routes

The `/v1/*` routes require a bearer token. When `API_KEY_REGISTRY` is empty, the token must match `GATEWAY_API_KEY`. When the registry is configured, standard API requests require a registered key authorized for the requested tenant. Browser tools accept either the administrator `GATEWAY_API_KEY` (all tenants) or a registered key limited to its allowed tenant IDs.

| Route | Purpose |
| --- | --- |
| `GET /v1/models` | Advertises the model name exposed by the gateway, `rag-local` by default. |
| `GET /v1/status` | Reports safe status for Ollama, Gateway authentication, and each configured pipeline (embedding, vector store, keyword search, reranker, capabilities, health); for Atlas, this includes the vector index and the MongoDB AI API. |
| `GET /v1/pipelines` | Lists configured pipelines, the default pipeline, and the tenant bindings visible to the key; used by the web tools' pipeline selector. |
| `GET /tools/playground` | Opens the playground for retrieval, RAG chat, processing metrics, and an eight-option benchmark. |
| `GET /tools/evaluation` | Opens the labeled retrieval and answer-quality evaluation and saved-baseline comparison workbench. |
| `GET /tools/ollama` | Manages Ollama models and shows model details, including reported reasoning options. |
| `GET /v1` | Returns authenticated gateway status and compatibility route information. |
| `GET /v1/api/tags` | Returns an Ollama-compatible list containing the gateway model for model discovery. |
| `GET /v1/api/ps` | Returns an Ollama-compatible running-model response with an empty list; backend model residency is not exposed. |
| `GET /v1/api/version` | Returns an Ollama-compatible version response containing the gateway application version. |
| `POST /v1/api/chat` | Accepts Ollama-style chat requests and adapts them to the same RAG chat flow. |
| `POST /v1/ingest` | Receives a document, chunks it, creates embeddings, and stores the chunks in the selected pipeline. |
| `DELETE /v1/documents/{document_id}` | Deletes a document for the selected tenant. |
| `GET /v1/chunks/tenants` | Lists document and chunk counts for tenants authorized to the API key. |
| `GET /v1/chunks/documents?tenant_id=...` | Lists source documents and chunk counts for a tenant. |
| `DELETE /v1/chunks/documents/{document_id}?tenant_id=...` | Deletes one source document. |
| `DELETE /v1/chunks/tenant?tenant_id=...` | Deletes all documents for a tenant. |
| `GET /v1/admin/environment` | Admin-only settings snapshot with secret values redacted. |
| `PUT /v1/admin/environment` | Admin-only persistent settings update. |
| `POST /v1/admin/environment/gateway-api-key` | Generates a replacement key, returned once and not persisted until saved. |
| `POST /v1/retrieve` | Searches for and returns passages matching a question, without generating an answer. |
| `POST /v1/evaluations/retrieval` | Evaluates labeled cases; accepts `pipeline`, `rerank_enabled`, `hybrid_enabled`, and `answer_quality` options. |
| `GET /v1/evaluations/retrieval?tenant_id=...` | Lists saved runs, configurations, and metrics for a tenant. |
| `GET /v1/evaluations/retrieval/{run_id}/compare/{baseline_id}` | Compares compatible runs, including different reranking/hybrid settings; warns when pipelines differ. |
| `POST /v1/chat/completions` | Retrieves evidence, augments the conversation, and sends the request to Ollama. |
| `GET /healthz` and `GET /readyz` | Check, respectively, whether the process responds and whether essential configuration and the **default** pipeline are available. |

`POST /v1/ingest`, `POST /v1/retrieve`, `POST /v1/chat/completions`, and the evaluation and document-loader requests accept an optional `pipeline` field in their body; the `/v1/chunks/*` and document deletion routes accept a `pipeline` query parameter. Without it, the tenant binding or the default pipeline is used. An unknown pipeline ID, or explicitly requesting reranking or hybrid search on a pipeline that does not support it, returns a client error.

The `/tools/chunks` page presents the same tenant-scoped statistics and document list for the selected pipeline. It supports deleting one document or clearing a tenant; tenant-wide deletion requires typing the tenant ID to confirm. Use a key authorized for the target tenant.

The root page (`/`) links to the tools and API documentation, reports live status for Ollama, Gateway authentication, and every configured pipeline (for Atlas: the cluster, vector index, and MongoDB AI Models API; for Qdrant: the collection, the embedding model, and the reranker model), and shows the live architecture flow described in [At a Glance](#2-at-a-glance). A Qdrant pipeline is reported unavailable if its Ollama embedding model is not installed, and degraded if its configured reranker model is missing. `/tools/environment` edits all application settings, including the pipeline settings, and persists them to `.env`; configured secrets are redacted. Its **Generate new GATEWAY_API_KEY** action displays the cryptographically random key once for copying. Copy it before saving, then restart the Gateway and update clients. This administration page requires the current `GATEWAY_API_KEY` and should only be used on localhost or trusted HTTPS. The Ollama model manager's **Show** action displays model metadata and any reasoning levels/default reported by the model; it is also a convenient place to pull the embedding and reranker models used by a Qdrant pipeline.

## 4. How a Document Is Ingested

Ingestion prepares data for future searches. It does not ask the chat model to write an answer yet. The original `scripts/ingest_folder.py` only handles UTF-8 `.txt` and `.md` files.

1. `scripts/ingest_folder.py` recursively scans a folder and selects UTF-8 `.txt` and `.md` files.
2. For each file, the script sends its text, relative path as `document_id`, a `tenant_id`, and metadata to `POST /v1/ingest`. The script has no pipeline option, so its documents go to the pipeline bound to the tenant in `TENANT_PIPELINES`, or to the default pipeline. A direct API call can add `"pipeline": "open"` to the body.
3. FastAPI validates the request body, checks the `MAX_DOCUMENT_CHARS` limit, selects the pipeline, and asks the chunking module to split the text into section-aware chunks.
4. The pipeline creates the document embeddings and stores the chunks:
   - **Atlas:** `VoyageEmbedder` sends the chunks to the configured MongoDB AI model endpoint with `input_type=document`. Requests are limited by `EMBEDDING_BATCH_SIZE` and an estimated token budget; selected transient errors are retried with backoff. `AtlasStore` then stores each chunk in the Atlas collection.
   - **Qdrant:** `OllamaEmbedder` sends the chunks (with the optional document prefix) to Ollama's `/api/embed`, in batches of `EMBEDDING_BATCH_SIZE`. The pipeline also computes a BM25 sparse vector for each chunk, creates the collection on first use when `QDRANT_AUTO_CREATE=true`, and upserts one Qdrant point per chunk with a named dense vector `dense` and a sparse vector `bm25`.
5. In both cases, each chunk is stored with its tenant, document, position, metadata, embedding model and dimensions, chunking policy, and a SHA-256 hash of the text. Qdrant pipelines share one collection between tenants and rely on an indexed `tenant_id` payload field; every query filters on the tenant and the embedding model.

```mermaid
sequenceDiagram
    autonumber
    actor Operator
    participant Script as ingest_folder.py
    participant API as FastAPI / Gateway
    participant Chunker as chunking.py
    participant Emb as Embedder (Voyage or Ollama)
    participant Store as Store (Atlas or Qdrant)

    Operator->>Script: Folder, tenant, gateway URL
    loop For each .txt or .md file
        Script->>Script: Read file and determine relative path
        Script->>API: POST /v1/ingest + bearer + text/metadata
        API->>API: Validate document and size, select pipeline
        API->>Chunker: chunk_text(text, size, overlap)
        Chunker-->>API: Section-aware chunks
        alt Atlas pipeline
            API->>Emb: MongoDB AI Models API (input_type=document)
            Emb-->>API: Voyage vectors
            API->>Store: AtlasStore.replace_document: bulk upsert, delete excess chunks
        else Qdrant pipeline
            API->>Emb: Ollama /api/embed (document prefix)
            Emb-->>API: Dense vectors
            API->>API: Compute BM25 sparse vectors
            API->>Store: Upsert points (dense + bm25), delete excess chunks
        end
        Store-->>API: Write result
        API-->>Script: Number of chunks stored and pipeline
    end
    Script-->>Operator: Summary of processed files and failures
```

Chunk IDs are deterministic for a tenant, document, and chunk position (in Qdrant, a UUID derived from those three values). Re-ingesting a file replaces its chunks and removes excess chunks if the new document is shorter. However, the script does not synchronize file deletions: if a file disappears from the folder, its document stays in the pipeline's store until explicitly deleted.

Direct ingestion is also possible by calling `POST /v1/ingest` with a JSON body containing `tenant_id`, `document_id`, `text`, and optional `metadata` and `pipeline`.

### Ollama multi-format loader

The loader shares the `document_loader.py` engine between a CLI and a local web interface. The default OCR model is `glm-ocr:latest`: PDF pages are rendered locally as images and sent through Ollama's local API; PNG/JPEG files go directly to Ollama, while TIFF/BMP files are converted locally first. Pillow is only needed for TIFF/BMP conversion, not PNG/JPEG OCR. Text, CSV, HTML, JSON, XML/YAML, DOCX, XLSX/XLSM, and PPTX use local extractors. For DOCX and PPTX, text and tables are extracted, but embedded images are not analyzed in this version. When the web loader is enabled, application startup logs Ollama's discovered models.

Install the optional libraries and check that the configured model is available in Ollama:

```bash
python -m pip install -e ".[dev,loader]"
```

NVIDIA's model card documents Transformers and vLLM, not an official Ollama distribution. Use a compatible local Ollama package/build and verify that it accepts image requests before processing a large corpus. The loader checks whether the configured tag appears in Ollama's model list, but its presence alone does not guarantee architecture compatibility.

Example CLI usage with explicit include and exclude filters:

```bash
export GATEWAY_API_KEY="your-local-key"
python scripts/document_loader.py ./sample-docs --tenant default \
    --include .pdf,.txt,.md,.docx,.xlsx,.pptx,.csv,.html \
    --exclude .log
```

Scanning is recursive by default. The CLI reports the current stage and file, continues after individual failures, and prints an overall summary at the end.

For the browser interface, explicitly allow the directories readable from the gateway host. The feature is disabled by default because it can access local files:

```dotenv
DOCUMENT_LOADER_ENABLED=true
DOCUMENT_LOADER_ROOTS=["/data/policies","/data/handbooks"]
DOCUMENT_PARSER_MODEL=glm-ocr:latest
```

After restarting the service, open `http://127.0.0.1:8000/tools/document-loader` and enter `GATEWAY_API_KEY` or a registered tenant key. Choose the target pipeline (or keep the tenant default); the page shows which embedding model and store will receive the documents. You can choose or drag-and-drop files and folders from your browser device; folder-relative paths are retained as document IDs. Unchanged files are detected from a source-byte hash before extraction/OCR, embedding, and store writes; this check is done in the selected pipeline, and a file is reprocessed if its stored chunking policy, embedding model, or parser model differs. For a selected folder, the optional **Remove indexed documents missing from this folder** checkbox synchronizes only that folder's document-ID prefix for the selected tenant and pipeline, and only after every eligible file succeeds. Any failed or cancelled file prevents deletion. Single-file uploads, gateway-host directory scans, and retries never prune existing indexed documents. The page also supports scanning gateway-host directories under `DOCUMENT_LOADER_ROOTS`. Uploads are limited to 500 files, 50 MiB per file, and 200 MiB total per job. The page shows the current file and counts for unchanged, skipped, removed, and completed files. Job history is saved in the SQLite database configured by `OPERATIONS_DB_PATH` and survives a restart when the database is retained. Jobs still active at restart are marked `interrupted` and require a new import to continue. A registered key must authorize the selected tenant; the administrator key has access to all tenants. Extracted text must fit within `MAX_DOCUMENT_CHARS`.

### Experiment with uploaded documents in the playground

After the document-loader job reports successful ingestion, open `http://127.0.0.1:8000/tools/playground`, enter the same tenant ID and an authorized bearer key, select the **same pipeline** used for ingestion, and select **Retrieve sources only**. Ask a question about the uploaded content to see the matching chunks, document IDs, and retrieval scores. This tests extraction and retrieval without calling the chat model. In **Answer with RAG** mode, the workbench reports elapsed time, Ollama token usage when available, source scores, and optional source hits against expected document IDs. Use **Benchmark all 8 combinations** to compare reranking, hybrid search, and reasoning on/off; each result includes its answer and sources, and the set can be exported to the clipboard as a Markdown table. Options the selected pipeline cannot honor (for example reranking on a Qdrant pipeline without `QDRANT_RERANK_MODEL`) are disabled.

Retrieval still needs the selected pipeline's services: for Atlas, the MongoDB AI embedding service and MongoDB Atlas with a ready vector-search index; for Qdrant, the Ollama embedding model and a reachable Qdrant server. PDF/image OCR may also need the configured Ollama parser during ingestion. Chat mode (**Answer with RAG**) additionally calls the configured Ollama chat model. A document preview alone does not ingest it, so finish the loader job before testing it in the playground.

## 5. How a Question Becomes an Answer

A user types in Open WebUI or sends a request from Hermes. These applications do not query Atlas or Qdrant themselves; they call the gateway, which applies the same retrieval logic regardless of the client.

1. The client sends an OpenAI-compatible request to `POST /v1/chat/completions`, with `messages`, a bearer token, and optionally `X-Tenant-ID` and a `pipeline` field.
2. The gateway selects the pipeline (request `pipeline` > `TENANT_PIPELINES` > `DEFAULT_RAG_PIPELINE`), then extracts the last three non-empty user messages and combines them to provide some context for follow-up questions, such as “what about backups?”
3. The combined question is turned into a vector by the pipeline's embedder: the MongoDB AI model endpoint with `input_type=query` for Atlas, or Ollama `/api/embed` with the optional query prefix for Qdrant.
4. The pipeline searches within the authorized tenant and the configured embedding model:
   - **Atlas:** `$vectorSearch`, plus Atlas Search text retrieval when hybrid search is enabled. Vector results are filtered by `RETRIEVAL_MIN_SCORE` (0..1 scale).
   - **Qdrant:** dense search on the `dense` vector, plus BM25 search on the `bm25` sparse vector when hybrid search is enabled. Dense results are filtered by `QDRANT_RETRIEVAL_MIN_SCORE` (raw cosine scale).
   In hybrid mode, the gateway fuses both ranked lists with reciprocal-rank fusion; fused scores use a different scale and are not filtered by the vector threshold. Optional reranking then reorders the vector candidates or the fused pool, using Atlas `$rerank` or the Ollama-hosted reranker.
5. The gateway adds the retrieved passages to a system message. Sources are labeled `[S1]`, `[S2]`, and so on. Document text is treated as untrusted data: selected prompt and citation markers are neutralized, and the evidence block uses a random delimiter.
6. The augmented request is sent to Ollama's local chat API.
7. The response is returned to the client. In non-streaming mode, sources are in the response's `sources` field. In streaming mode, they appear in an initial SSE event using a non-standard `sources` extension; some clients may ignore it.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Client as Open WebUI / Hermes / other client
    participant GW as RAG Gateway
    participant Emb as Embedder (Voyage or Ollama)
    participant Store as Atlas or Qdrant
    participant Rerank as Reranker (optional)
    participant Ollama as Local Ollama chat

    User->>Client: Ask a question
    Client->>GW: POST /v1/chat/completions + bearer + tenant
    GW->>GW: Select pipeline, read recent user turns
    GW->>Emb: Embed question (query mode)
    Emb-->>GW: Query vector
    alt Atlas pipeline
        GW->>Store: $vectorSearch (+ Atlas Search if hybrid), tenant filter
    else Qdrant pipeline
        GW->>Store: Dense search (+ BM25 sparse if hybrid), tenant filter
    end
    Store-->>GW: Candidate chunks and scores
    GW->>GW: Discard vector scores below threshold, fuse with RRF if hybrid
    opt Reranking enabled
        GW->>Rerank: Question + candidates (Atlas $rerank or Ollama reranker)
        Rerank-->>GW: Relevance scores
    end
    GW->>GW: Add evidence to prompt with [S1], [S2] citations
    GW->>Ollama: Augmented conversation
    Ollama-->>GW: Answer, possibly as SSE
    GW-->>Client: Answer and source metadata
    Client-->>User: Display answer
```

If no source meets the threshold, the gateway tells the model that no relevant evidence was found and asks it not to invent source-backed facts. This reduces hallucination risk but does not, by itself, guarantee that every answer is correct.

## 6. Configure Open WebUI and Hermes

Both clients should connect to the **RAG gateway**, not directly to Ollama, Qdrant, or the MongoDB AI Models API. The gateway retrieves tenant-filtered context from the selected pipeline, adds it to the conversation, and then calls Ollama.

### Before connecting a client

1. Start the gateway and confirm it is ready at `GET /readyz`.
2. Ingest a small set of documents using the intended tenant ID. Ingestion sets `tenant_id` in the request body; chat selects the same tenant using `X-Tenant-ID`. Chat clients usually cannot add a `pipeline` field, so make sure the documents were ingested into the pipeline that serves that tenant: bind the tenant in `TENANT_PIPELINES` or rely on `DEFAULT_RAG_PIPELINE`.
3. Check that the selected API key is accepted:

   ```bash
   curl -H "Authorization: Bearer YOUR_GATEWAY_KEY" \
     http://127.0.0.1:8000/v1/models
   ```

4. Choose the gateway URL reachable from the client:
   - Same host as the gateway: `http://localhost:8000/v1`
   - Open WebUI in Docker, gateway on the host: `http://host.docker.internal:8000/v1` (and ensure the container can resolve/reach the host)
   - Both in Docker on the same network: use the gateway service name, for example `http://rag-gateway:8000/v1`

The client needs the gateway's raw bearer key as its API key. Do not use `MONGODB_API_KEY` or `QDRANT_API_KEY` here; those keys are only for the gateway's own calls to its pipeline services. With a non-empty `API_KEY_REGISTRY`, use a registered raw secret whose allowlist includes the tenant.

### Open WebUI

1. Open **Admin Panel → Settings → Connections** and add an **OpenAI-compatible** connection (the wording may vary by Open WebUI version).
2. Set the **API Base URL** to the gateway URL above, including the `/v1` suffix.
3. Set the **API key** to the raw `GATEWAY_API_KEY`, or to the registered raw key when using `API_KEY_REGISTRY`. Do not add the word `Bearer` to the key field.
4. Save the connection, refresh or fetch its models, and select **`rag-local`**. This is the gateway's public model ID; the gateway forwards generation to its configured `OLLAMA_MODEL`.
5. For a non-default tenant, configure the connection to send `X-Tenant-ID: your-tenant`. If the installed Open WebUI version does not expose custom headers for the connection, use the gateway's `DEFAULT_TENANT_ID` for that connection or another client that can set the header.
6. Ask a question whose answer is present in the ingested documents. Check for citations such as `[S1]`; if the answer does not use expected context, test the same request with `curl` to isolate client configuration from retrieval.

### Hermes

1. Add a provider/model that supports a custom **OpenAI-compatible API base URL**.
2. Set its base URL to the gateway URL above, including `/v1`, and its API key to the raw shared or registered gateway key (without a `Bearer ` prefix).
3. Set the model ID to **`rag-local`**. Do not configure Hermes to call the embedding model; embeddings and retrieval are performed by the gateway's pipeline.
4. If the provider supports custom request headers, add `X-Tenant-ID: your-tenant` for a non-default tenant. The chosen key must be authorized for that tenant if `API_KEY_REGISTRY` is enabled.
5. If your Hermes version/provider cannot use a custom OpenAI-compatible base URL, call `POST /v1/chat/completions` through its HTTP/API tool instead. Send the gateway key in `Authorization: Bearer ...`, the tenant in `X-Tenant-ID`, and an OpenAI-compatible body; an optional `"pipeline"` field selects a specific pipeline. For example:

   ```json
   {
     "model": "rag-local",
     "messages": [{"role": "user", "content": "What does the handbook say about leave?"}],
     "stream": false
   }
   ```

Keep the gateway key in the client's secret store or environment, not in prompts, shared configuration, or source control. For streaming responses, source metadata is sent in an initial SSE event using a non-standard `sources` extension; a client may display the answer without showing that metadata.

All `/v1` compatibility routes require the same gateway bearer key. `GET /v1` reports gateway route information; `GET /v1/api/tags` supports model discovery for clients that append the Ollama-style `/api/tags` path; `GET /v1/api/ps` returns `{"models":[]}` because the gateway does not track backend model residency; and `GET /v1/api/version` returns the gateway application version. Chat works through either OpenAI-compatible `POST /v1/chat/completions` or Ollama-compatible `POST /v1/api/chat`; both use the same tenant-filtered retrieval and generation.

## 7. Configuration and Limitations

Settings are stored in `.env`; `.env.example` lists the names and starting values. The web loader is controlled by `DOCUMENT_LOADER_ENABLED`, `DOCUMENT_LOADER_ROOTS`, and `DOCUMENT_LOADER_MAX_ACTIVE_JOBS`. `DOCUMENT_PARSER_MODEL` and `DOCUMENT_PARSER_TIMEOUT_SECONDS` configure the Ollama parser. Other important settings include:

| Setting | Purpose |
| --- | --- |
| `MONGODB_URI`, `MONGODB_DATABASE`, `MONGODB_COLLECTION` | Atlas pipeline: connection and location of stored chunks. |
| `MONGODB_API_MODEL_ENDPOINT` | Atlas pipeline: MongoDB API model service hostname; defaults to `ai.mongodb.com`. |
| `MONGODB_API_KEY` | Atlas pipeline: required for embedding requests; also used by the startup model check. |
| `ATLAS_VECTOR_INDEX` | Atlas pipeline: name of the Vector Search index already created in Atlas. |
| `ATLAS_SEARCH_INDEX` | Atlas pipeline: name of the Atlas Search index used for hybrid retrieval. |
| `MONGODB_API_KEY`, `VOYAGE_EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | Atlas pipeline: MongoDB AI embedding service and vector format. |
| `GATEWAY_API_KEY` or `API_KEY_REGISTRY` | Shared authentication or static key-to-tenant authorization. |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_REASONING_EFFORT` | Local generation service, model, and optional model-supported reasoning level. Blank reasoning effort uses the model default. |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | Character-based, section-aware document chunking (all pipelines). |
| `EMBEDDING_BATCH_SIZE` | Maximum texts per embedding request (MongoDB AI or Ollama); Atlas also applies an estimated token budget. |
| `RETRIEVAL_TOP_K`, `RETRIEVAL_MIN_SCORE` | Maximum result count and, for Atlas, the minimum original vector score (0..1). |
| `RETRIEVAL_RERANK_ENABLED`, `RETRIEVAL_RERANK_CANDIDATES` | Enables reranking by default on pipelines that have a reranker, and sets the candidate-pool size. |
| `RETRIEVAL_RERANK_MODEL` | Atlas Native Reranking model. Requires MongoDB 9.0+ and project-level enablement. |
| `RETRIEVAL_HYBRID_ENABLED`, `RETRIEVAL_HYBRID_CANDIDATES` | Optional vector + keyword rank fusion (Atlas Search or Qdrant BM25) and its per-branch candidate limit. |

Pipeline selection and the Qdrant pipeline use these settings:

| Setting | Purpose |
| --- | --- |
| `RAG_PIPELINES` | JSON map of pipeline ID to `{"type":"atlas"\|"qdrant", ...}`. Empty means a single Atlas pipeline. At most one Atlas pipeline. Any entry may set a display `label`. A Qdrant entry may also override `qdrant_url`, `qdrant_collection`, `embedding_model`, `embedding_dimensions`, `embedding_query_prefix`, `embedding_document_prefix`, `retrieval_min_score`, and `rerank_model`; the Atlas entry uses the `MONGODB_*`, `ATLAS_*`, and `VOYAGE_*` settings and rejects these Qdrant-only fields. |
| `DEFAULT_RAG_PIPELINE` | Pipeline used when neither the request nor the tenant selects one; blank means the first configured pipeline. |
| `TENANT_PIPELINES` | JSON map of tenant ID to pipeline ID, for example `{"tenant-a":"open"}`. |
| `QDRANT_URL`, `QDRANT_API_KEY` | Qdrant endpoint (default `http://localhost:6333`) and optional key. |
| `QDRANT_COLLECTION`, `QDRANT_AUTO_CREATE` | Collection name (default `rag_chunks`) and whether the gateway creates it on first use (default `true`). Use one collection per Qdrant pipeline. |
| `QDRANT_RETRIEVAL_MIN_SCORE` | Minimum raw cosine score for dense results (default `0.4`); not comparable to `RETRIEVAL_MIN_SCORE`. |
| `OLLAMA_EMBEDDING_MODEL`, `OLLAMA_EMBEDDING_DIMENSIONS` | Ollama embedding model (default `bge-m3`) and its vector size (default `1024`); must match the Qdrant collection. |
| `OLLAMA_EMBEDDING_BASE_URL` | Ollama URL for embeddings; blank reuses `OLLAMA_BASE_URL`. |
| `OLLAMA_EMBEDDING_QUERY_PREFIX`, `OLLAMA_EMBEDDING_DOCUMENT_PREFIX` | Optional instruction prefixes for embedding models that need them. |
| `QDRANT_RERANK_MODEL` | Ollama-hosted reranker for Qdrant pipelines, for example `dengcao/Qwen3-Reranker-0.6B:Q8_0`; blank disables reranking. Requires Ollama 0.12.11+. Atlas uses `RETRIEVAL_RERANK_MODEL` instead. |
| `OLLAMA_RERANK_BASE_URL` | Ollama URL for reranking; blank reuses the embedding URL. |
| `OLLAMA_RERANK_CONCURRENCY` | Number of (question, passage) pairs scored in parallel (default `4`); align with Ollama's `OLLAMA_NUM_PARALLEL`. |

For example, to run both pipelines and send one tenant to the local one:

```dotenv
RAG_PIPELINES={"atlas":{"type":"atlas"},"open":{"type":"qdrant","label":"Fully local"}}
DEFAULT_RAG_PIPELINE=atlas
TENANT_PIPELINES={"tenant-a":"open"}
```

`API_KEY_REGISTRY` is a JSON object whose keys are lowercase SHA-256 hex digests of raw bearer secrets and whose values are arrays of tenant ID strings. Example:

```json
{
  "<sha256-hex-of-client-secret>": ["default", "tenant-a"],
  "<sha256-hex-of-another-secret>": ["tenant-b"]
}
```

Compute each property name as `hashlib.sha256(raw_secret.encode()).hexdigest()`. Store only the digest in the registry and give each client its raw secret. With a non-empty registry, standard API authentication uses registered keys only: each can access only its listed tenants, and requested tenant IDs must match. Browser management tools additionally accept `GATEWAY_API_KEY` as a full-access administrator key; registry keys remain scoped. With an empty registry, API requests use `GATEWAY_API_KEY`. The environment editor requires `GATEWAY_API_KEY`; registry-scoped client keys cannot administer settings.

The data boundary depends on the pipeline. With the Atlas pipeline, embeddings and storage are cloud services: source text and questions are sent to the configured MongoDB AI model endpoint, while chunks and their vectors are stored in Atlas. When reranking is enabled, candidate chunk text and the query are also processed by MongoDB's reranking service. With a Qdrant pipeline, text is sent only to your Ollama and Qdrant hosts and no cloud service is involved. Check your organization's data classification and policies before using real documents, and bind sensitive tenants to a local pipeline with `TENANT_PIPELINES` if needed.

At startup, the gateway logs the Ollama models it discovers. When an Atlas pipeline is configured, it also pings Atlas without exposing URI credentials, checks whether the configured Atlas Vector Search index exists and is queryable, and lists the distinct tenant IDs found in the collection; if `MONGODB_API_KEY` is configured, it also sends a small model-check embedding request to the MongoDB AI API endpoint, which may count toward API usage (otherwise that check is logged as skipped). If no Atlas pipeline is configured, these Atlas checks are skipped. Each Qdrant pipeline is checked as well (collection, embedding model, reranker model). `/readyz` checks the default pipeline: for Atlas, its configuration and connectivity; for Qdrant, the collection and the Ollama embedding and reranker models must be available.

The application stores embedding and chunk provenance, but cannot yet automatically migrate to a new model or copy documents from one pipeline to another; re-ingest them instead. The basic `ingest_folder.py` script does not skip unchanged files or synchronize files removed from the source folder; the document loader does both. The evaluation workbench records the pipeline and rerank/hybrid settings and compares labeled retrieval runs; its optional answer-quality judging gives estimates, not ground truth. Scores from Atlas and Qdrant pipelines use different scales and should not be compared directly. Hybrid search on Atlas requires an Atlas Search index in addition to the Vector Search index. Reranking on Qdrant pipelines runs one Ollama call per candidate, so a large candidate pool adds latency. Document-level ACL filtering is not implemented. Evaluate the score threshold and chunking settings of each pipeline with representative questions before a broad rollout.

## 8. Quick Start

After installing dependencies and configuring `.env`, start the API with:

```bash
python -m rag_gateway
```

Native startup reads `GATEWAY_BIND_ADDRESS` and `GATEWAY_PORT` from `.env`; use `python -m rag_gateway` (or `rag-gateway`) instead of launching the ASGI app directly with Uvicorn. In Docker Compose, these values configure the host-side published address and port; the container listens on `0.0.0.0:8000`.

Before the first search with the default Atlas pipeline, MongoDB Atlas must be reachable, the configured Vector Search index must be `READY`, `MONGODB_API_KEY` must be configured, and Ollama must serve the selected chat model. See the [project README](../README.md) for platform-specific installation instructions.

### Optional: a fully local Qdrant pipeline

To keep embeddings, search, and reranking on your own machine, add a Qdrant pipeline. MongoDB settings are then unnecessary if Qdrant is the only pipeline.

1. Install the optional Qdrant client:

   ```bash
   python -m pip install -e ".[qdrant]"
   ```

2. Run a Qdrant server, for example with Docker:

   ```bash
   docker run -d --name qdrant -p 127.0.0.1:6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant
   ```

3. Pull the embedding model and, optionally, the reranker model in Ollama (reranking needs Ollama 0.12.11 or later):

   ```bash
   ollama pull bge-m3
   ollama pull dengcao/Qwen3-Reranker-0.6B:Q8_0
   ```

4. Declare the pipeline in `.env` (or in `/tools/environment`) and restart the gateway:

   ```dotenv
   RAG_PIPELINES={"open":{"type":"qdrant","label":"Fully local"}}
   QDRANT_URL=http://localhost:6333
   OLLAMA_EMBEDDING_MODEL=bge-m3
   OLLAMA_EMBEDDING_DIMENSIONS=1024
   QDRANT_RERANK_MODEL=dengcao/Qwen3-Reranker-0.6B:Q8_0
   ```

   To keep Atlas as well, use `{"atlas":{"type":"atlas"},"open":{"type":"qdrant"}}` and choose the default with `DEFAULT_RAG_PIPELINE`.

5. Open `/` and check that the Qdrant band of the live architecture is green, then ingest a few documents and test them in the playground with the `open` pipeline selected. The collection is created automatically on first use.

Run the repository's automated tests with:

```bash
python -m pytest -q
```
