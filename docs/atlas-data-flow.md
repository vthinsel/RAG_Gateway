# MongoDB Atlas: data flow and usage

> **Scope:** this guide describes the `atlas` pipeline type (MongoDB Atlas +
> Voyage AI embeddings), which is the default when `RAG_PIPELINES` is empty. The
> gateway also supports `qdrant` pipelines (Qdrant + Ollama embeddings, fully
> local); see [Qdrant: data flow and usage](qdrant-data-flow.md).

This guide describes how Atlas is used by the RAG Gateway: how source text becomes
stored chunks and embeddings, how the Vector Search index is defined, and how the
gateway uses Atlas across ingestion and query requests.

## Pipelines and request routing

A RAG pipeline covers indexing through retrieval: embedder, vector store, optional
lexical/hybrid search, and optional reranker. `RAG_PIPELINES` is a JSON map of
pipeline ID to definition. When it is empty, the gateway runs a single Atlas
pipeline with ID `atlas`, so existing deployments keep working unchanged. At most
one `atlas` pipeline may be defined; it takes no per-pipeline overrides (only
`label`) and uses the flat `MONGODB_*`, `ATLAS_*`, `VOYAGE_*`, `EMBEDDING_*`, and
`RETRIEVAL_*` settings described below.

Each request is routed to one pipeline: an explicit `pipeline` field (ingest,
retrieve, chat, evaluation, document loader, and the chunk tools' `pipeline` query
parameter) wins, then the tenant binding in `TENANT_PIPELINES`, then
`DEFAULT_RAG_PIPELINE` (defaulting to the first configured pipeline). An unknown
pipeline ID returns HTTP 422. Pipelines have separate stores: a document is only
retrievable from the pipeline it was ingested into. Pipelines are built lazily, so
the gateway connects to MongoDB only when an Atlas pipeline is configured and used.

### Where the code lives

| Concern | Module |
| --- | --- |
| Pipeline contract (`RagPipeline`) | `src/rag_gateway/pipelines/base.py` |
| Routing (`PipelineRouter`) | `src/rag_gateway/pipelines/registry.py` |
| Atlas pipeline adapter | `src/rag_gateway/pipelines/atlas/pipeline.py` |
| MongoDB access, `$vectorSearch`, `$search`, `$rerank`, RRF | `src/rag_gateway/pipelines/atlas/store.py` |
| Voyage embeddings via the MongoDB AI Models API | `src/rag_gateway/pipelines/embedders/voyage.py` |
| Section-aware chunking (shared by all pipelines) | `src/rag_gateway/chunking.py` |

`src/rag_gateway/store.py` and `src/rag_gateway/voyage.py` are backward-compatible
re-export shims for `AtlasStore` and `VoyageEmbedder`.

## At a glance

```mermaid
flowchart LR
    Source[Document text] -->|section-aware chunking| Gateway[FastAPI Gateway<br/>pipeline router]
    Gateway -->|document embeddings| AI[MongoDB AI Models API]
    AI -->|vectors| Gateway
    Gateway -->|text, metadata, vectors| Collection[Atlas chunks collection]
    Question[User question] --> Gateway
    Gateway -->|query embedding| AI[MongoDB AI Models API]
    Gateway -->|$vectorSearch and optional $search, tenant filters| Collection
    Collection -->|ranked or fused chunks| Gateway
    Gateway -->|evidence-augmented prompt| Ollama[Ollama chat model]
```

Atlas is the durable chunk store and runs both semantic and optional lexical search.
The configured MongoDB AI Models API generates embeddings; the gateway does not
calculate vectors locally. The chat model is served
by Ollama, not by Atlas. Both source text and user queries are sent to the configured
embedding endpoint, while stored chunk text, metadata, and vectors reside in Atlas.
Review your data classification, endpoint terms, Atlas region, retention, and network
policy before using sensitive content.

## Chunk creation and storage

### From source document to chunks

The normal ingestion endpoint accepts one document as JSON:

```http
POST /v1/ingest
Authorization: Bearer <gateway-key>
Content-Type: application/json
```

```json
{
  "tenant_id": "default",
  "document_id": "handbook/leave-policy.md",
  "text": "The complete extracted document text...",
  "metadata": {
    "source": "handbook/leave-policy.md",
    "department": "people"
  },
  "pipeline": "atlas"
}
```

`document_id` and `text` are required. `tenant_id` defaults to `default`,
`metadata` defaults to an empty object, and `pipeline` is optional (see routing
above); the response echoes the pipeline that indexed the document. Extra
top-level request fields are rejected.
The maximum accepted source text length is controlled by `MAX_DOCUMENT_CHARS`
(default: 1,000,000 characters).

Chunking happens in the gateway before the pipeline is called, so it is identical
for Atlas and Qdrant. `chunk_text` is section-aware and character-based (it does
not count tokens):

- Markdown ATX headings (`#` to `######`) and Setext headings (`===`/`---`
  underlines) start a new section; lines inside fenced code blocks are never
  treated as headings.
- Each chunk of a section is prefixed with its heading path (for example
  `# Handbook ## Leave`), keeping deeper headings and dropping outer ones when the
  prefix would leave less than a quarter of `CHUNK_SIZE` for body text. A heading
  with no body becomes its own chunk.
- Within a section, whitespace runs are collapsed to a single space (original line
  breaks are not retained) and the body is sliced into chunks of at most
  `CHUNK_SIZE` characters including the prefix, preferring a space boundary.
  Adjacent chunks of the same section overlap by up to `CHUNK_OVERLAP` characters
  (reduced to at most half the remaining budget when a heading prefix is present).

Defaults are `CHUNK_SIZE=1200` and `CHUNK_OVERLAP=150`; the overlap must be smaller
than the chunk size.

The same process is used by direct API ingestion and the optional document loader.
The loader extracts text from supported files first (an Ollama OCR model,
`DOCUMENT_PARSER_MODEL`, reads PDF pages and images), uses the relative file path
as the document ID, and adds `source`, `loader`, and `parser_model` metadata.

### Atlas collection and document shape

The default namespace is database `rag_gateway`, collection `chunks`. Configure
these with `MONGODB_DATABASE` and `MONGODB_COLLECTION`. Each chunk is one MongoDB
document with this shape:

```json
{
  "_id": "<sha256 of tenant, document, and chunk index>",
  "tenant_id": "default",
  "document_id": "handbook/leave-policy.md",
  "chunk_index": 0,
  "text": "# Handbook ## Leave One normalized passage from the section...",
  "metadata": {
    "source": "handbook/leave-policy.md",
    "department": "people"
  },
  "embedding": ["<1024 floating-point values>"],
  "embedding_model": "voyage-4",
  "embedding_dim": 1024,
  "chunk_policy": "heading-v2:1200:150",
  "content_sha256": "<sha256 of this chunk text>",
  "source_file_sha256": "<optional hash of original loader file bytes>",
  "updated_at": "<UTC timestamp>"
}
```

The values above illustrate defaults; vectors and hashes are abbreviated. Chunk
documents carry no pipeline field: the Atlas collection belongs to the single Atlas
pipeline. `_id` is
deterministic for `(tenant_id, document_id, chunk_index)`. Re-ingesting a document
therefore replaces/upserts its chunks at those positions. After writing, the gateway
deletes any old chunks for that same tenant and document whose index is beyond the
new chunk count. A document that now produces no chunks removes its prior chunks.
Different tenants may use the same document ID without overwriting each other.

`chunk_policy` records the chunking version (`heading-v2`, the section-aware
chunker) and configured size/overlap, and
`content_sha256` records the chunk text hash. For files loaded by the document
loader, `source_file_sha256` records the original file bytes and is copied onto
each chunk. Before parsing a loader file, the gateway compares this fingerprint
with the stored first chunk and also checks the parser model, embedding model and
dimensions, and chunk policy. If all match, extraction/OCR, embedding, and Atlas
upserts are skipped. Direct API ingestions do not have a source-file fingerprint.
Changing parsing, embedding, dimensions, or chunking settings (including the
chunker version, so documents indexed by the earlier character-only chunker are
re-processed) causes the loader to process the file again.

## Document-loader folder synchronization

Folder deletion is an explicit browser-upload action, not normal ingestion
behavior. When a selected browser folder has one clear top-level root, its upload
form offers **Remove indexed documents missing from this folder**. If selected,
the job considers only document IDs under that root and the selected tenant in the
job's pipeline; after
all eligible files parse and ingest successfully, it deletes IDs under the root
that are absent from the uploaded manifest. An individual-file upload, a
gateway-host directory scan, a retry, an unchecked folder upload, or any failed or
cancelled job does not delete missing Atlas documents. The job reports unchanged,
skipped, and removed counts in its result/history.

When the `AtlasStore` connects (at startup when an Atlas pipeline is configured and
`MONGODB_URI` is set, otherwise on first use), it creates a regular MongoDB
compound index on
`(tenant_id, document_id)`, used by document-oriented operations. This is separate
from the Atlas Vector Search index described below.

## Embeddings

The configured embedding service is called at
`{MONGODB_API_MODEL_ENDPOINT}/v1/embeddings` with a bearer API key. The default
endpoint host is `ai.mongodb.com`; the default model is `voyage-4`.

For document ingestion, the gateway sends each chunk with `input_type: "document"`.
For retrieval, it embeds the query with `input_type: "query"`. Both uses must have
compatible vector dimensions and use the same embedding model configuration.

Embedding inputs are sent in batches. `EMBEDDING_BATCH_SIZE` defaults to 64 and is
capped at 128; a separate estimated token-budget guard limits each request to about
100,000 tokens. The gateway retries transient transport failures and selected HTTP
statuses such as 429 and 5xx responses. It checks that the API returns one vector
per input and that every vector length matches `EMBEDDING_DIMENSIONS` (default:
1024). An embedding dimension mismatch fails ingestion/retrieval rather than
silently storing an incompatible vector.

Each chunk's vector is stored in the `embedding` field alongside its text and
metadata. This lets Atlas Vector Search return the evidence passage and its source
information from the same collection. The query vector is transient: it is used in
the search request and is not written to the collection.

## Atlas Vector Search index

Create the Search index in Atlas for the configured database and collection. The
index name must equal `ATLAS_VECTOR_INDEX` (default: `rag_chunks_vector`). The
repository's index definition is
[`src/rag_gateway/infra_atlas-vector-index.json`](../src/rag_gateway/infra_atlas-vector-index.json):

```json
{
  "fields": [
    {
      "type": "vector",
      "path": "embedding",
      "numDimensions": 1024,
      "similarity": "cosine",
      "quantization": "scalar"
    },
    { "type": "filter", "path": "tenant_id" },
    { "type": "filter", "path": "document_id" },
    { "type": "filter", "path": "embedding_model" },
    { "type": "filter", "path": "chunk_policy" }
  ]
}
```

The vector's `numDimensions` must agree with the selected model's output and
`EMBEDDING_DIMENSIONS`. If any of these differ, vector writes or searches can fail.
The filter fields declare which stored values can be used as Atlas Search filters.
Vector search filters by `tenant_id` and `embedding_model`. Chunks enter the
vector candidate pool only when their model matches `VOYAGE_EMBEDDING_MODEL`.
The lexical branch of hybrid retrieval filters by tenant and can still return
text from chunks indexed with a different embedding model.

The gateway checks the configured index name and whether it is queryable during
startup/status checks. It does not create, update, or migrate the Vector Search
index. Create it in Atlas and wait until it is ready before relying on retrieval.

## Atlas Search index for hybrid retrieval

Hybrid retrieval also requires an Atlas Search index on the same collection. The
default name is `rag_chunks_text`, configured with `ATLAS_SEARCH_INDEX`. Create it
from [`infra/atlas-search-index.json`](../infra/atlas-search-index.json) and wait
until Atlas reports it queryable. This definition indexes `text` with
`lucene.standard` and maps `tenant_id` as a token so Atlas can filter to one tenant
inside the lexical search. The application does not create or update this managed
index. `GET /v1/status` always reports the index state (hybrid retrieval can be
requested per call), and when hybrid mode is on by default and Atlas is the default
pipeline, `/readyz` remains unavailable until it is ready.

## Retrieval request and search behavior

To inspect retrieval without generating a chat response:

```http
POST /v1/retrieve
Authorization: Bearer <gateway-key>
X-Tenant-ID: default
Content-Type: application/json
```

```json
{
  "query": "How many days of leave are available?",
  "top_k": 5,
  "rerank_enabled": false,
  "hybrid_enabled": true,
  "pipeline": "atlas"
}
```

`query` must be a non-empty string. `top_k` is optional and must be an integer from
1 to 50; when omitted, `RETRIEVAL_TOP_K` (default: 5) is used. The query is capped
at `MAX_QUERY_CHARS` (default: 8,000). `X-Tenant-ID` selects the tenant, falling
back to `DEFAULT_TENANT_ID` when omitted. `pipeline` is optional; the request is
handled by the Atlas pipeline only when routing resolves to it.

`rerank_enabled` and `hybrid_enabled` are optional booleans. When omitted, each
uses its corresponding `RETRIEVAL_RERANK_ENABLED` or
`RETRIEVAL_HYBRID_ENABLED` setting; an explicit value overrides the server
default for that request. Optional `retrieval_num_candidates` (integer ≥ 1) and
`retrieval_min_score` (0–1) override `RETRIEVAL_NUM_CANDIDATES` and
`RETRIEVAL_MIN_SCORE` for one request. The same options are accepted by chat
requests.

The gateway embeds the query using `input_type: "query"`, then sends an aggregation
to the configured collection. Its `$vectorSearch` stage uses:

- `index`: `ATLAS_VECTOR_INDEX`
- `path`: `embedding`
- `queryVector`: the newly generated query vector
- `filter`: `tenant_id` equals the selected tenant and `embedding_model` equals
  `VOYAGE_EMBEDDING_MODEL`
- `limit`: the requested `top_k` for vector-only retrieval; the larger of `top_k`
  and `RETRIEVAL_RERANK_CANDIDATES` when only reranking is enabled; the larger of
  `top_k` and `RETRIEVAL_HYBRID_CANDIDATES` whenever hybrid retrieval is enabled
  (with or without reranking).
- `numCandidates`: the larger of `RETRIEVAL_NUM_CANDIDATES` (default: 100, or the
  per-request override) and the Vector Search `limit`

When reranking is enabled without hybrid mode, the vector pipeline next runs Atlas
`$rerank` with `RETRIEVAL_RERANK_MODEL`, the original text query, the chunk `text`
field, and the vector candidates (`numDocsToRerank` equals the vector `limit`, so
at most `RETRIEVAL_RERANK_CANDIDATES`, maximum 1,000). A following
`$addFields` stores the reranking score as `rerank_score`. Reranking is disabled
by default and requires MongoDB 9.0+ plus Native Reranking enabled in Atlas
project settings. The query and candidate text are sent to the Atlas reranking
service.

When `hybrid_enabled` is true in the request, or `RETRIEVAL_HYBRID_ENABLED=true`
and the request omits the option, the gateway also runs an Atlas `$search` query
against `text`, filtered by the same `tenant_id`. Vector candidates below the
minimum score are dropped first; then up to `RETRIEVAL_HYBRID_CANDIDATES` results
from each branch are combined by reciprocal-rank fusion (RRF, `1 / (60 + rank)`
summed over branches). If reranking is also enabled, the top
`max(RETRIEVAL_RERANK_CANDIDATES, top_k)` fused results — including lexical-only
candidates — are passed to a separate `$rerank` aggregation (`$documents` stage)
before the final top K is taken. This application-side merge does not require
MongoDB's `$rankFusion` server version. The query text is sent to Atlas Search;
the lexical branch does not generate another embedding.

Without hybrid mode, results include the Atlas `vectorSearchScore` as `score`
(cosine similarity normalized to 0–1);
when reranking is enabled they also include `rerank_score` and are ordered by it,
while `score` remains the original vector score used by `RETRIEVAL_MIN_SCORE`. With
hybrid mode, `score` is the RRF score and branch scores are exposed as
`vector_score` and `lexical_score` when available. The minimum-score threshold
filters the vector branch only; it is not applied to the fused score, which has a
different scale. Both modes return up to `top_k` matches in
`{"pipeline": "<id>", "data": [...]}`.

## Retrieval evaluation and saved baselines

`POST /v1/evaluations/retrieval` accepts the same `rerank_enabled`,
`hybrid_enabled`, `retrieval_num_candidates`, `retrieval_min_score`, and
`pipeline` options along with a tenant, top K, and manually labeled cases.
Each case contains a query and expected document IDs. The evaluator measures hit
rate, recall, mean reciprocal rank, and latency; with `answer_quality` enabled it
also has the Ollama chat model answer each case and judge correctness,
faithfulness, and citation quality against an expected answer. If an option is
omitted, its current server setting is resolved and the effective value is saved
with the run, together with the pipeline ID and its description (`pipeline_info`).

Evaluation results and case details are stored in the local SQLite database
configured by `OPERATIONS_DB_PATH`. Saved-run summaries preserve these settings and
name each run with its tenant and configuration, for example
`tenant=default | rerank=on | hybrid=off`, with a `| pipeline=<id>` suffix when
more than one pipeline is configured. Existing databases are migrated
without losing earlier runs; records created before these flags existed are
shown with unknown option values, and runs saved before pipelines existed are
treated as Atlas runs.

Runs can be compared when they use the same tenant, top K, labeled dataset, and
evaluation mode. Their reranking and hybrid settings may differ intentionally; the
comparison returns the current and baseline names/configuration and pipelines with
metric deltas. Comparing runs from different pipelines is allowed but returns a
`pipeline_mismatch` warning, because scores and latencies are not directly
comparable.

## How Atlas is used across the gateway

Atlas is shared by the gateway's ingestion and query features:

1. **Ingestion** — `POST /v1/ingest` and document-loader jobs extract or accept
   source text, chunk it, request document embeddings, then upsert chunks in Atlas.
2. **Retrieval-only** — `POST /v1/retrieve` embeds a query and returns qualifying
  Atlas matches for inspection and evaluation, optionally with reranking and/or
  hybrid vector + lexical retrieval.
3. **RAG chat** — `POST /v1/chat/completions` and the Ollama-compatible
   `POST /v1/api/chat` retrieve evidence before forwarding an augmented prompt to
   Ollama. The gateway extracts text from up to the latest three user messages,
   attaches the retrieved text as untrusted evidence, and labels sources `[S1]`,
   `[S2]`, etc. Source identifiers and scores are returned with non-streaming
   responses; streaming responses emit a source event before generated tokens.
4. **Operations and management** — tenant/document listing and deletion operate on
   the same Atlas collection when routed to the Atlas pipeline (the `/v1/chunks/*`
   routes and `DELETE /v1/documents/{id}` accept a `pipeline` parameter). The
   gateway's `/tools/chunks` interface uses these APIs; deleting a document or
   tenant removes its chunk records.
5. **Evaluation** — labeled runs record their pipeline and effective rerank/hybrid
  settings in SQLite and can be compared across those settings when tenant, top K,
  and cases match.
6. **Status checks** — when an Atlas pipeline is configured, startup pings Atlas,
   checks the configured vector index's existence/queryable state, checks the
   MongoDB AI Models API, and logs tenant IDs found in the collection.
   `GET /v1/status` exposes safe dependency state (`atlas`, `vector_index`,
   `search_index`, `mongodb_ai_api`, reported as `not_used` without an Atlas
   pipeline) and a `pipelines` list in which the Atlas entry's health is
   `unavailable` when Atlas is unreachable or the vector index is missing (or the
   search index when hybrid is on by default), and `degraded` while an index is
   still building. `/readyz` checks the default pipeline only: when it is Atlas,
   it requires `MONGODB_URI` and `MONGODB_API_KEY`, Atlas connectivity, and the
   search index when hybrid is on by default.

Protected data and tool routes require a bearer token; the safe global status route
is an exception. A shared `GATEWAY_API_KEY` permits the configured use cases; with
`API_KEY_REGISTRY`, a registered key is restricted to its allowed tenant IDs.
Ingestion sets `tenant_id` in its JSON body; retrieval, chat, and deletion use
`X-Tenant-ID` or a tenant query parameter depending on the route. The Atlas search
itself always filters by tenant. This is tenant isolation, not per-user identity or
document-level authorization.

The local SQLite database configured by `OPERATIONS_DB_PATH` holds loader job
history and retrieval-evaluation results; it is not the vector or chunk store.
MongoDB Atlas remains the source of truth for chunks and embeddings ingested
through the Atlas pipeline; Qdrant pipelines keep their own chunks in Qdrant.

## Configuration quick reference

| Setting | Default | Atlas/data-flow role |
| --- | --- | --- |
| `RAG_PIPELINES` | `{}` | Pipeline map; empty means a single Atlas pipeline with ID `atlas` |
| `DEFAULT_RAG_PIPELINE` | first pipeline | Pipeline used when neither the request nor a tenant binding selects one |
| `TENANT_PIPELINES` | `{}` | Tenant ID → pipeline ID bindings |
| `MONGODB_URI` | empty | Connects the gateway to Atlas |
| `MONGODB_DATABASE` | `rag_gateway` | Database containing the collection |
| `MONGODB_COLLECTION` | `chunks` | Collection containing one record per chunk |
| `ATLAS_VECTOR_INDEX` | `rag_chunks_vector` | Atlas Vector Search index name |
| `ATLAS_SEARCH_INDEX` | `rag_chunks_text` | Atlas Search index name used for hybrid retrieval |
| `MONGODB_API_MODEL_ENDPOINT` | `ai.mongodb.com` | Embedding API endpoint host |
| `MONGODB_API_KEY` | empty | Bearer credential for embedding requests |
| `VOYAGE_EMBEDDING_MODEL` | `voyage-4` | Model used for document and query embeddings |
| `EMBEDDING_DIMENSIONS` | `1024` | Must match model output and vector index |
| `EMBEDDING_BATCH_SIZE` | `64` | Maximum embedding items per request (hard cap 128) |
| `CHUNK_SIZE` | `1200` | Maximum character length per chunk, including the heading prefix |
| `CHUNK_OVERLAP` | `150` | Character overlap between chunks of the same section |
| `RETRIEVAL_TOP_K` | `5` | Default vector result limit |
| `RETRIEVAL_NUM_CANDIDATES` | `100` | Minimum Atlas vector candidates requested |
| `RETRIEVAL_MIN_SCORE` | `0.72` | Minimum normalized (0–1) vector score accepted as Atlas evidence |
| `RETRIEVAL_RERANK_ENABLED` | `false` | Enables Atlas Native Reranking after vector search |
| `RETRIEVAL_RERANK_MODEL` | `rerank-2.5` | Voyage reranking model |
| `RETRIEVAL_RERANK_CANDIDATES` | `100` | Maximum vector candidates passed to reranking (1–1,000) |
| `RETRIEVAL_HYBRID_ENABLED` | `false` | Enables tenant-filtered vector + lexical retrieval with reciprocal-rank fusion |
| `RETRIEVAL_HYBRID_CANDIDATES` | `100` | Maximum candidates from each hybrid search branch (1–1,000) |
| `DEFAULT_TENANT_ID` | `default` | Tenant used when a query omits its tenant |

Keep the Atlas database user's privileges and network access limited to what the
gateway needs. Protect the MongoDB URI, embedding API key, and gateway bearer keys;
never commit populated secret values.
