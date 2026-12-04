# Qdrant: data flow and usage

> **Scope:** this guide describes the `qdrant` pipeline type (Qdrant + Ollama
> embeddings, optional Ollama-hosted reranker). For the default `atlas` pipeline
> type (MongoDB Atlas + Voyage AI) see
> [MongoDB Atlas: data flow and usage](atlas-data-flow.md).

This guide describes how a Qdrant pipeline turns source text into stored points,
how its collection is laid out, and how the gateway uses Qdrant and Ollama across
ingestion and query requests. Everything here is based on:

| Concern | Module |
| --- | --- |
| Qdrant pipeline (collection, indexing, retrieval, management, health) | `src/rag_gateway/pipelines/qdrant/pipeline.py` |
| BM25 sparse encoder | `src/rag_gateway/pipelines/qdrant/sparse.py` |
| Ollama embeddings | `src/rag_gateway/pipelines/embedders/ollama.py` |
| Ollama reranker | `src/rag_gateway/pipelines/rerankers/ollama.py` |
| Pipeline construction and routing | `src/rag_gateway/pipelines/registry.py` |
| Settings and `RAG_PIPELINES` validation | `src/rag_gateway/config.py` |

Qdrant pipelines need the optional client library: `pip install ".[qdrant]"`
(the default Docker image installs the `loader,qdrant` extras).

## At a glance

```mermaid
flowchart LR
    Source[Document text] -->|section-aware chunking| Gateway[FastAPI Gateway<br/>pipeline router]
    Gateway -->|POST /api/embed, document prefix| Embed[Ollama embedding model]
    Embed -->|dense vectors| Gateway
    Gateway -->|BM25 term weights, client-side| Gateway
    Gateway -->|payload, dense + bm25 vectors| Collection[Qdrant collection]
    Question[User question] --> Gateway
    Gateway -->|POST /api/embed, query prefix| Embed
    Gateway -->|dense and optional bm25 query, tenant + model filter| Collection
    Collection -->|scored points, RRF-fused in hybrid mode| Gateway
    Gateway -->|optional POST /api/generate logprobs| Rerank[Ollama reranker model]
    Gateway -->|evidence-augmented prompt| Ollama[Ollama chat model]
```

Qdrant is the durable chunk store and runs both dense (semantic) and sparse (BM25
lexical) search. Ollama computes the embeddings, the optional reranking scores,
and the chat answer. Reciprocal-rank fusion and BM25 term weighting run in the
gateway. No cloud service is involved: with Ollama and Qdrant running in your
infrastructure, document text, queries, and vectors never leave it.

## Pipelines and request routing

`RAG_PIPELINES` is a JSON map of pipeline ID to definition. Any number of
`"type": "qdrant"` pipelines may be defined, next to at most one Atlas pipeline.
Each request is routed to one pipeline: an explicit `pipeline` field or query
parameter wins, then `TENANT_PIPELINES` (tenant ID → pipeline ID), then
`DEFAULT_RAG_PIPELINE` (defaulting to the first configured pipeline). Pipelines are
built lazily on first use, so a request routed to a Qdrant pipeline never opens a
MongoDB connection. Pipelines that share the same Qdrant URL and API key share one
Qdrant client. Each pipeline has its own store: a document must be ingested into
the pipeline that will serve it.

## Chunk creation and storage

### From source document to chunks

Ingestion uses the same request as the Atlas pipeline; select the pipeline
explicitly or through routing:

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
  "metadata": { "source": "handbook/leave-policy.md" },
  "pipeline": "open"
}
```

Chunking happens in the gateway before the pipeline is called and is identical for
all pipelines: section-aware, character-based chunking (`CHUNK_SIZE`, default
1200; `CHUNK_OVERLAP`, default 150) that prefixes each chunk with its Markdown
heading path. See the Atlas guide for the detailed rules. The document loader
(OCR via `DOCUMENT_PARSER_MODEL`) feeds the same chunker and passes the selected
pipeline through.

### Collection layout

One Qdrant collection serves one pipeline (`QDRANT_COLLECTION`, default
`rag_chunks`, or the pipeline's `qdrant_collection` override). Tenants share the
collection. When the collection does not exist and `QDRANT_AUTO_CREATE=true`
(default), the pipeline creates it on first use with:

- **Named dense vector `dense`** — size = the pipeline's embedding dimensions,
  cosine distance.
- **Named sparse vector `bm25`** — with the `idf` modifier, so Qdrant applies
  inverse document frequency at query time.
- **Payload indexes** — `tenant_id` (keyword, `is_tenant=true`, which lets Qdrant
  co-locate and optimize per-tenant data), `document_id` (keyword),
  `embedding_model` (keyword), and `chunk_index` (integer).

Payload indexes are only created together with the collection. With
`QDRANT_AUTO_CREATE=false`, a missing collection is an error. For an existing
collection, the pipeline checks that the `dense` vector size equals the configured
dimensions and fails otherwise (`dimension_mismatch` in health).

Each chunk is one point:

```json
{
  "id": "<uuid5 of tenant_id, document_id, chunk_index>",
  "vector": {
    "dense": ["<1024 floating-point values>"],
    "bm25": { "indices": ["<crc32 token ids>"], "values": ["<BM25 tf weights>"] }
  },
  "payload": {
    "tenant_id": "default",
    "document_id": "handbook/leave-policy.md",
    "chunk_index": 0,
    "text": "# Handbook ## Leave One normalized passage from the section...",
    "metadata": { "source": "handbook/leave-policy.md" },
    "embedding_model": "bge-m3",
    "embedding_dim": 1024,
    "chunk_policy": "heading-v2:1200:150",
    "content_sha256": "<sha256 of this chunk text>",
    "source_file_sha256": "<optional hash of original loader file bytes>",
    "updated_at": "<UTC ISO-8601 timestamp>"
  }
}
```

Point IDs are deterministic: a UUIDv5 (fixed namespace) of
`tenant_id`, `document_id`, and `chunk_index`. Re-ingesting a document upserts its
points in pages of 256 (`wait=true`), then deletes the tenant's points for that
document whose `chunk_index` is at or beyond the new chunk count. Different tenants
may use the same document ID without collision. Because the ID does not include
the embedding model, give each Qdrant pipeline its own collection; two pipelines
sharing a collection would overwrite each other's points.

For loader files, the pipeline reads point `chunk_index=0` of the document and
skips extraction, embedding, and upserts when `source_file_sha256`, embedding
model, dimensions, `chunk_policy`, and `metadata.parser_model` all match the
current configuration.

## Ollama embeddings

Embeddings come from Ollama's native `POST {base}/api/embed` endpoint, where the
base is `OLLAMA_EMBEDDING_BASE_URL` or, when blank, `OLLAMA_BASE_URL` (a trailing
`/v1` is removed). The model is `OLLAMA_EMBEDDING_MODEL` (default `bge-m3`) or the
pipeline's `embedding_model`; the request sets `"truncate": true`.

- **Prefixes** — Ollama has no query/document input type, so asymmetric models
  (nomic, e5, qwen3-embedding, …) are supported through text prefixes:
  `OLLAMA_EMBEDDING_QUERY_PREFIX` is prepended to queries and
  `OLLAMA_EMBEDDING_DOCUMENT_PREFIX` to chunks before embedding (both blank by
  default; per-pipeline `embedding_query_prefix`/`embedding_document_prefix`
  override them, including with an empty string). Stored text has no prefix.
- **Batching** — inputs are batched by `EMBEDDING_BATCH_SIZE` (default 64, max
  128) and an estimated budget of about 100,000 tokens per request.
- **Retries** — up to 4 attempts on transport errors and HTTP 408, 429, 500, 502,
  503, 504, with exponential backoff and jitter.
- **Checks** — Ollama must return one vector per input and every vector must have
  `OLLAMA_EMBEDDING_DIMENSIONS` (default 1024, or the pipeline's
  `embedding_dimensions`) values; otherwise the request fails instead of storing
  incompatible vectors.

Token counts (`prompt_eval_count`) are recorded as model usage with provider
`ollama`, operation `embedding`.

## BM25 sparse encoding

The `bm25` sparse vectors are computed in the gateway, without corpus statistics:

- **Tokenization** — text is case-folded, accent-folded (NFKD, combining marks
  removed), and split into `\w+` tokens; single-character tokens are dropped unless
  they are digits. This suits French and English text.
- **Token IDs** — the 31-bit CRC32 hash of each token (stable across processes).
- **Documents** — each token gets the BM25 term-frequency weight
  `tf·(k1+1) / (tf + k1·(1 − b + b·len/avg_len))` with `k1=1.2`, `b=0.75`, and a
  fixed `avg_len` of 256 tokens.
- **Queries** — each distinct token gets weight 1.0; Qdrant multiplies by IDF
  through the collection's `idf` modifier. A query with no usable token skips the
  lexical branch.

## Retrieval request and search behavior

`POST /v1/retrieve` (and chat, which retrieves the same way from the latest three
user messages) accepts `query`, `top_k` (1–50, default `RETRIEVAL_TOP_K`),
`rerank_enabled`, `hybrid_enabled`, `retrieval_num_candidates`,
`retrieval_min_score`, and `pipeline`; `X-Tenant-ID` selects the tenant. The query
is embedded with the query prefix, and every Qdrant query is filtered on
`tenant_id` **and** `embedding_model` (the pipeline's model), in both the dense and
the lexical branch.

Capabilities: hybrid is always available; reranking is available only when a
rerank model is configured. Server defaults (`RETRIEVAL_RERANK_ENABLED`,
`RETRIEVAL_HYBRID_ENABLED`) are silently ignored when unsupported, but an explicit
`"rerank_enabled": true` on a pipeline without a reranker returns HTTP 422.

### Dense (default)

`query_points` on the `dense` vector with:

- `limit`: `top_k`, or `max(RETRIEVAL_RERANK_CANDIDATES, top_k)` when reranking;
- `score_threshold`: the minimum score (below);
- `hnsw_ef`: `max(RETRIEVAL_NUM_CANDIDATES or the per-request override, limit)`.

`score` is the **raw cosine similarity (−1 to 1)**, not the 0–1 normalized score of
Atlas, so thresholds are not interchangeable. The minimum is
`QDRANT_RETRIEVAL_MIN_SCORE` (default 0.4), the pipeline's `retrieval_min_score`
(−1 to 1), or the per-request `retrieval_min_score` (validated to 0–1). An empty
result logs a warning with the tenant, collection, and threshold.

### Hybrid (dense + BM25 with RRF)

When hybrid is enabled, the dense query (same threshold) and the `bm25` sparse
query run concurrently, each with `limit = max(RETRIEVAL_HYBRID_CANDIDATES, top_k)`.
Results are fused client-side by reciprocal-rank fusion keyed on point ID:
`score = Σ 1 / (60 + rank)` over the branches. Branch scores are exposed as
`vector_score` and `lexical_score`. The minimum score filters the dense branch
only; lexical hits and the fused score are not thresholded.

### Ollama rerank

When reranking is enabled, the candidates (dense results, or the top
`max(RETRIEVAL_RERANK_CANDIDATES, top_k)` fused results, including lexical-only
hits) are scored by the Ollama model `QDRANT_RERANK_MODEL` (or the pipeline's
`rerank_model`; blank disables reranking), e.g.
`dengcao/Qwen3-Reranker-0.6B:Q8_0`. Ollama has no rerank endpoint, so each
(query, chunk) pair is one `POST {base}/api/generate` call with:

- the Qwen3-Reranker chat prompt (system: judge whether the Document meets the
  Query and Instruct, answer only "yes" or "no"; user:
  `<Instruct>: Given a web search query, retrieve relevant passages that answer the query`,
  `<Query>: …`, `<Document>: …`; assistant turn with an empty `<think>` block);
- `raw: true`, `stream: false`, `logprobs: true`, `top_logprobs: 20`,
  `temperature: 0`, `num_predict: 1`.

The relevance is `P(yes) / (P(yes) + P(no))` from the first token's logprobs, in
0–1, stored as `rerank_score`; results are re-sorted by it and cut to `top_k`
(`score` keeps the cosine or RRF value). Logprobs require Ollama 0.12.11 or later;
a response without them fails the request. Calls go to `OLLAMA_RERANK_BASE_URL`
(blank → the embedding base URL), run with at most `OLLAMA_RERANK_CONCURRENCY`
(default 4) pairs in flight per request — align it with the Ollama server's
`OLLAMA_NUM_PARALLEL` — and retry up to 3 times on transport errors and HTTP
408/429/5xx. Each rerank is recorded as model usage with provider `ollama`,
operation `rerank`, and timed as the `rerank` stage.

Responses have the form `{"pipeline": "<id>", "data": [...]}`, each match with
`document_id`, `chunk_index`, `text`, `metadata`, `score`, and the optional branch
and rerank scores.

## Document management

All operations are tenant-scoped and accept a `pipeline` selector:

- **Delete a document / tenant** — `DELETE /v1/documents/{id}`,
  `DELETE /v1/chunks/documents/{id}`, and `DELETE /v1/chunks/tenant` count the
  matching points (exact) and delete them by payload filter.
- **Folder synchronization** — for an opted-in browser folder upload, after a
  successful job the pipeline lists the tenant's document IDs (facet on
  `document_id`), and deletes those under `<folder root>/` that are absent from
  the uploaded manifest. Other job types never delete.
- **Statistics** — `GET /v1/chunks/tenants` uses an exact facet on `tenant_id`
  (chunk counts) and a facet on `document_id` per tenant (document counts).
  `GET /v1/chunks/documents` returns per-document chunk counts, plus `source` and
  `updated_at` read from each document's `chunk_index=0` point.
- **Chunk iteration** — `iter_chunks` (part of the pipeline contract, not exposed
  by an HTTP route) scrolls the tenant's points in pages of 256 without vectors.

## Health and status

`GET /v1/status` lists every pipeline under `pipelines.items` with its components,
capabilities, `search_defaults`, and `health`. For a Qdrant pipeline, health is:

- `ready` with `collection: ready`, or with `collection: created_on_first_write`
  when the collection is missing but auto-create is on;
- `unavailable` when Qdrant is unreachable (`error`), the collection is missing
  with auto-create off, or its dimensions differ (`dimension_mismatch`, with
  `collection_dimensions` and `expected_dimensions`);
- plus `embedding_model: installed|missing|unknown` (checked against the models
  listed by Ollama; `missing` makes the pipeline `unavailable`) and, when a
  reranker is configured, `rerank_model: installed|missing|unknown` (`missing`
  downgrades `ready` to `degraded`).

At startup the gateway logs each Qdrant pipeline's health and whether its
embedding and reranker models are installed in Ollama. When the default pipeline
is a Qdrant pipeline, `/readyz` requires a gateway API key configuration and a
`ready` collection health.

## Per-pipeline overrides

Unset fields inherit the flat settings. A Qdrant definition accepts `label`
(default "Qdrant + Ollama embeddings"), `qdrant_url`, `qdrant_collection`,
`embedding_model`, `embedding_dimensions`, `embedding_query_prefix`,
`embedding_document_prefix`, `retrieval_min_score` (−1 to 1), and `rerank_model`.
Other fields are rejected. `QDRANT_API_KEY`, `QDRANT_AUTO_CREATE`, the Ollama
embedding/rerank base URLs, rerank concurrency, candidate counts, rerank/hybrid
defaults, and chunking are shared by all Qdrant pipelines.

Example with Atlas and two Qdrant pipelines that compare embedding models:

```dotenv
RAG_PIPELINES={"atlas":{"type":"atlas"},"bge":{"type":"qdrant","label":"bge-m3 + Qdrant"},"qwen":{"type":"qdrant","label":"Qwen3 embedding + rerank","qdrant_collection":"rag_chunks_qwen3","embedding_model":"qwen3-embedding:0.6b","embedding_dimensions":1024,"embedding_query_prefix":"Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ","retrieval_min_score":0.3,"rerank_model":"dengcao/Qwen3-Reranker-0.6B:Q8_0"}}
DEFAULT_RAG_PIPELINE=bge
TENANT_PIPELINES={"research":"qwen"}
```

Here `bge` uses the flat settings (`QDRANT_COLLECTION`, `OLLAMA_EMBEDDING_MODEL`,
…), while `qwen` stores its points in a separate collection. Ingest the same
documents into both (`"pipeline": "bge"` and `"pipeline": "qwen"`), then compare
evaluation runs; the comparison warns that the pipelines differ.

## Configuration quick reference

| Setting | Default | Qdrant/data-flow role |
| --- | --- | --- |
| `RAG_PIPELINES` | `{}` | Pipeline map; define `"type": "qdrant"` entries here |
| `DEFAULT_RAG_PIPELINE` | first pipeline | Fallback pipeline |
| `TENANT_PIPELINES` | `{}` | Tenant ID → pipeline ID bindings |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint (`:memory:` runs an in-process instance) |
| `QDRANT_API_KEY` | empty | Optional Qdrant API key |
| `QDRANT_COLLECTION` | `rag_chunks` | Collection name |
| `QDRANT_AUTO_CREATE` | `true` | Create the collection and payload indexes on first use |
| `QDRANT_RETRIEVAL_MIN_SCORE` | `0.4` | Minimum raw cosine (−1 to 1) for dense hits |
| `QDRANT_RERANK_MODEL` | empty | Ollama reranker model; blank disables reranking |
| `OLLAMA_RERANK_BASE_URL` | empty | Reranker Ollama URL; blank uses the embedding URL |
| `OLLAMA_RERANK_CONCURRENCY` | `4` | Max concurrent rerank calls per request (1–64) |
| `OLLAMA_EMBEDDING_BASE_URL` | empty | Embedding Ollama URL; blank uses `OLLAMA_BASE_URL` |
| `OLLAMA_EMBEDDING_MODEL` | `bge-m3` | Embedding model |
| `OLLAMA_EMBEDDING_DIMENSIONS` | `1024` | Expected vector size; must match the collection |
| `OLLAMA_EMBEDDING_QUERY_PREFIX` | empty | Prefix for query embeddings |
| `OLLAMA_EMBEDDING_DOCUMENT_PREFIX` | empty | Prefix for chunk embeddings |
| `EMBEDDING_BATCH_SIZE` | `64` | Max inputs per embedding request (cap 128) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1200` / `150` | Shared chunking settings |
| `RETRIEVAL_TOP_K` | `5` | Default result count |
| `RETRIEVAL_NUM_CANDIDATES` | `100` | Minimum HNSW `ef` for dense search |
| `RETRIEVAL_RERANK_ENABLED` | `false` | Rerank by default (ignored without a reranker) |
| `RETRIEVAL_RERANK_CANDIDATES` | `100` | Candidates passed to the reranker (1–1,000) |
| `RETRIEVAL_HYBRID_ENABLED` | `false` | Dense + BM25 with RRF by default |
| `RETRIEVAL_HYBRID_CANDIDATES` | `100` | Candidates per hybrid branch (1–1,000) |

## Data boundary

A Qdrant pipeline is fully local: chunk text and queries go only to your Ollama
embedding endpoint, query/chunk pairs only to your Ollama reranker endpoint, and
text, payload, and vectors are stored only in your Qdrant instance; the chat answer
is generated by Ollama. No MongoDB, Voyage, or other cloud service is called. The
boundary holds as long as `QDRANT_URL`, `OLLAMA_BASE_URL`,
`OLLAMA_EMBEDDING_BASE_URL`, and `OLLAMA_RERANK_BASE_URL` point to infrastructure
you control. Tenant isolation relies on the `tenant_id` filter applied to every
query; it is not per-user or document-level authorization. Protect the Qdrant API
key and gateway bearer keys, and restrict network access to Qdrant and Ollama.
