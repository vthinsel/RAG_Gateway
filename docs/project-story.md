# Why Atlas RAG Gateway Exists

> **Project status:** Atlas RAG Gateway is an independent personal project. It is not affiliated with, sponsored by, or endorsed by MongoDB, Inc.

## The useful model is not enough

Running a language model locally is an important step toward autonomy. It gives a team control over the generation runtime, lets it choose a model that fits its hardware, and avoids sending every conversation to a hosted chat service. But a local model still does not know the current handbook, runbook, policy, or project notes sitting in a team's files. Asking it to answer from memory alone is a recipe for confident guesses.

The project began with a practical question: how can a local assistant use an organization's own knowledge without rebuilding every client or treating the model's training data as a document search system?

## Give the model evidence at question time

Atlas RAG Gateway puts retrieval between the client and the model. Documents are split into section-aware passages that keep their headings, embedded, and stored with their vectors and metadata. When a user asks a question, the gateway embeds that question, searches for nearby passages within the selected tenant, and can fuse those results with tenant-filtered lexical matches. Ollama then generates an answer using that evidence, with source labels such as `[S1]` and `[S2]`.

This is Retrieval-Augmented Generation: rather than expecting the model to remember private or changing material, retrieve relevant context when it is needed. Optional hybrid retrieval combines semantic and lexical rankings with reciprocal-rank fusion. The same gateway can serve Open WebUI, Hermes, and other compatible clients, so the retrieval behavior is shared instead of re-created in each interface or agent.

The gateway started with MongoDB Atlas as its only retrieval backend. It now has pluggable RAG pipelines, each covering indexing through retrieval: a managed **Atlas pipeline** and an open, fully local **Qdrant pipeline**. They can run side by side; a request can name its pipeline, a tenant can be mapped to one, and a default covers the rest.

```mermaid
flowchart LR
	Client[Open WebUI or Hermes] --> Gateway[Atlas RAG Gateway]
	subgraph AtlasPipeline[Atlas pipeline - managed]
		Embeddings[MongoDB AI Models API - Voyage embeddings]
		Atlas[MongoDB Atlas - vector, text search, rerank]
	end
	subgraph QdrantPipeline[Qdrant pipeline - local]
		OllamaEmbed[Ollama embeddings - e.g. bge-m3]
		Qdrant[Qdrant - dense + BM25 sparse]
		OllamaRerank[Ollama reranker - e.g. Qwen3-Reranker]
	end
	Gateway -->|question embedding| Embeddings
	Gateway -->|vector + optional text search| Atlas
	Atlas -->|ranked evidence| Gateway
	Gateway -->|question embedding| OllamaEmbed
	Gateway -->|dense + optional sparse search| Qdrant
	Qdrant -->|candidates| Gateway
	Gateway -.->|optional rerank| OllamaRerank
	Gateway -->|grounded prompt| Ollama[Local Ollama]
	Ollama -->|answer| Client
```

## A deliberate division of work

The design favors local control where it matters most to interactive use, and lets each deployment choose how much of retrieval runs on managed services:

- **Local generation:** Ollama serves the chat model on the configured local or controlled host. Chat prompts and generated answers go to that service rather than to a hosted generation API, whichever pipeline retrieves the evidence.
- **Atlas pipeline — managed retrieval:** the default `voyage-4` model, called through MongoDB's AI Models API, turns both passages and questions into 1024-dimensional vectors. MongoDB Atlas stores chunks, metadata, and vectors, and runs tenant-filtered Atlas Vector Search plus optional Atlas Search hybrid retrieval and Atlas Native Reranking.
- **Qdrant pipeline — open and local:** Ollama produces embeddings (`bge-m3` by default), Qdrant stores each chunk with a dense vector and a BM25 sparse vector for optional hybrid search, and an optional Ollama-hosted reranker such as Qwen3-Reranker reorders candidates. No cloud service is involved.
- **A compatible gateway:** FastAPI handles ingestion, retrieval, pipeline routing, prompt assembly, authentication, and OpenAI/Ollama-compatible chat routes. Clients select the public model name `rag-local`; the gateway chooses the configured Ollama model behind it.

```mermaid
flowchart TB
	subgraph Local[Local or controlled environment]
		Client[Open WebUI or Hermes]
		Gateway[FastAPI Gateway]
		Ollama[Ollama generation model]
		Client --> Gateway --> Ollama
		subgraph QdrantPipeline[Qdrant pipeline]
			OllamaEmbed[Ollama embeddings and reranker]
			Qdrant[Qdrant dense and sparse search]
		end
	end
	subgraph Managed[Atlas pipeline - MongoDB services]
		AI[AI Models API for embeddings]
		Atlas[Atlas vector and text search, Native Reranking]
	end
	Gateway --> AI
	Gateway --> Atlas
	Gateway --> OllamaEmbed
	Gateway --> Qdrant
```

Pipelines keep separate stores, so a document must be ingested into the pipeline that serves it, and their retrieval scores are not comparable: Atlas reports a normalized 0–1 vector score, Qdrant a raw cosine score with its own threshold.

The Atlas pipeline aims to make the system useful without paying for hosted generation on every answer, and to use a strong managed semantic search representation to improve the context passed to the local model. It does not guarantee lower total cost: embedding requests, Atlas capacity, hardware, electricity, and operations all have costs. Nor is it fully private or on-premises. Source text and questions are sent to the configured embedding service, and stored chunks and vectors reside in Atlas. Data classification, service terms, region, retention, and network policy must be checked before real data is used in that pipeline.

The Qdrant pipeline keeps everything on your infrastructure, which makes it the option for data that should not cross a managed-service boundary. Its costs move rather than disappear: you operate Qdrant, retrieval quality depends on the Ollama embedding and reranker models you choose, and embedding and reranking share GPU or CPU capacity with chat generation on the Ollama host.

## Make the context inspectable

RAG quality depends on the passages found, not just on the model that writes the final response. The gateway therefore includes tools to inspect and operate the knowledge base, each showing and letting you select the pipeline in use:

- **Welcome page:** a live architecture flow draws one band per configured pipeline—embedding and store for ingestion; query embedding, vector search, optional lexical fusion, optional reranker, and Ollama chat for answers—with each node colored by its live health.
- **Playground:** run retrieval without generating an answer, inspect document IDs and scores, or switch to RAG chat and inspect citations. It reports elapsed time, token usage when Ollama provides it, source scores, and optional expected-source hits. Its eight-run benchmark compares reranking, hybrid search, and reasoning on/off, and exports results as a Markdown table.
- **Chunk management:** review document and chunk counts by tenant, list a tenant's documents, delete one document, or clear a tenant. Tenant-wide deletion asks for confirmation in the UI.
- **Document loader:** preview and ingest supported local files, browser uploads, or allowlisted host directories. Source hashes skip unchanged files before parsing and embedding. An explicit folder-upload sync option removes missing documents only after every eligible file succeeds, scoped to that tenant and folder root. Local extractors handle many text and office formats; configured Ollama OCR handles PDF pages and image files. Chunking is section-aware, keeping headings and titles with their passages, and documents are re-processed when the chunking policy changes. The browser loader is disabled by default because it can read files from its host.
- **Retrieval and answer evaluation:** compare retrieved document IDs with manually labeled expected documents. The pipeline, reranking, and hybrid-search options are stored with each run; baseline names include the tenant and option flags. Matching datasets can be compared across option combinations—and across pipelines, with a warning when runs come from different ones—using hit rate, recall, mean reciprocal rank, and latency. An opt-in answer-quality evaluation asks an Ollama judge model to score generated answers for correctness, faithfulness, and citation quality, and saves those scores for comparison.
- **Environment and status pages:** inspect dependency status and edit settings through an authenticated interface, with existing secret values redacted. A generated replacement gateway key is shown once and must be copied before saving.

These tools make it possible to test with a small corpus and known questions before relying on the gateway in a daily workflow. They also expose important operational boundaries: the browser loader needs explicit directory allowlists, tenant keys only scope access by tenant, and this version does not enforce document-level permissions.

## The goal is more relevant assistance

Open WebUI remains the conversational interface; Hermes remains the agent. The gateway does not try to replace either one or change their personalities. It gives them a shared, current, tenant-scoped evidence source, so their answers can be more relevant to the documents a user is allowed to query. If the evidence is missing or falls below the configured score threshold, the gateway asks the model not to invent source-backed facts. This reduces one failure mode, but it is not a correctness guarantee.

The project is intentionally transparent about what remains unfinished: chunk boundaries still follow a character budget even though headings are preserved, automatic source deletion is limited to the explicit successful folder-upload sync option, and the answer-quality judge is itself a model whose scores should be spot-checked. On the Atlas pipeline, hybrid search is optional and requires a separate Atlas Search index; its query text is processed by Atlas and its fused score is not comparable to the vector-only threshold. Atlas Reranking is also an optional Gateway setting, disabled by default; enabling it sends the query and candidate text to MongoDB's reranking service and may add latency and usage-based charges. On the Qdrant pipeline, nothing leaves your infrastructure, but you operate Qdrant yourself and reranking scores each candidate through a separate Ollama call, adding latency and load on the Ollama host. Pipelines do not share data, so moving a tenant between them means re-ingesting its documents. The next improvements should be chosen using representative questions, inspected retrieval results, measured latency and cost, and the data policies of the environment where the gateway will run.