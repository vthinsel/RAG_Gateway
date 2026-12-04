# Atlas RAG Gateway: A Local-First RAG Stack for the Homelab

*From document ingestion to cited answers—with MongoDB Atlas or a fully local Qdrant pipeline, Ollama, and familiar AI clients.*

A capable local model still cannot answer from a handbook it has never seen. Atlas RAG Gateway connects local assistants to a searchable, tenant-scoped knowledge base, retrieving evidence at question time and returning it to the model with source labels. It began as an Atlas-only gateway; it now supports pluggable RAG pipelines, so the same gateway can run a managed Atlas pipeline, an open pipeline that never leaves your infrastructure, or both side by side.

> **Project status:** Atlas RAG Gateway is an independent personal project. It is not affiliated with, sponsored by, or endorsed by MongoDB, Inc.

## The homelab AI stack

The Gateway is designed to fit into an existing homelab rather than replace its interfaces or model runtime. Open WebUI provides the chat experience; Hermes can act as an agent client; Ollama serves local chat generation; and the FastAPI Gateway supplies shared ingestion and retrieval. Behind the Gateway, one or more RAG pipelines handle indexing and retrieval:

- **Atlas pipeline (managed, default):** MongoDB’s AI Models API produces Voyage embeddings, MongoDB Atlas stores chunks and runs Atlas Vector Search, Atlas Search provides optional hybrid retrieval, and Atlas Native Reranking can reorder candidates.
- **Qdrant pipeline (open, fully local):** Ollama produces embeddings (for example `bge-m3`), Qdrant stores chunks with a dense vector and a BM25 sparse vector for optional hybrid search, and an Ollama-hosted reranker such as Qwen3-Reranker can reorder candidates. No cloud service is involved.

```mermaid
flowchart LR
    User --> UI["Open WebUI"]
    User --> Agent["Hermes agent"]
    UI --> Gateway["FastAPI RAG Gateway"]
    Agent --> Gateway
    Gateway -->|"augmented chat prompt"| Ollama["Ollama on local / controlled host"]
    Ollama -->|"generated answer"| Gateway
    subgraph AtlasPipeline["Atlas pipeline (managed)"]
        AI["MongoDB AI Models API<br/>Voyage embeddings"]
        Atlas["MongoDB Atlas<br/>Vector Search, Atlas Search, $rerank"]
    end
    subgraph QdrantPipeline["Qdrant pipeline (local)"]
        OllamaEmbed["Ollama embeddings<br/>e.g. bge-m3"]
        Qdrant["Qdrant<br/>dense + BM25 sparse"]
        OllamaRerank["Ollama reranker<br/>e.g. Qwen3-Reranker"]
    end
    Gateway -->|"document + query embeddings"| AI
    Gateway <-->|"chunks, metadata, vector / text search"| Atlas
    Gateway -->|"document + query embeddings"| OllamaEmbed
    Gateway <-->|"chunks, dense / sparse search"| Qdrant
    Gateway -->|"query + candidates"| OllamaRerank
```

This is the intended deployment pattern described by the project. It does not assert any particular homelab hardware, network topology, or currently running services.

Pipelines can coexist. `RAG_PIPELINES` declares them (at most one Atlas pipeline, any number of Qdrant pipelines); each request can name a pipeline explicitly, otherwise `TENANT_PIPELINES` maps the tenant to one, otherwise `DEFAULT_RAG_PIPELINE` applies. Without `RAG_PIPELINES`, the Gateway behaves exactly as the original Atlas-only version. Each pipeline has its own store, so a document must be ingested into the pipeline that will serve it, and retrieval scores are not comparable across pipelines: Atlas reports a normalized 0–1 vector score, Qdrant a raw cosine score with its own threshold.

## From document to answer

Documents are extracted and divided into passages with section-aware chunking: Markdown headings and document titles are kept with the passages beneath them, so a chunk carries the context of the section it came from. The Gateway requests document embeddings, then stores passage text, metadata, and vectors in the selected pipeline’s store. When a user asks a question, the Gateway embeds it, retrieves passages filtered to the selected tenant, and assembles an evidence-augmented prompt for Ollama. Responses can cite sources as `[S1]`, `[S2]`, and so on. The sequence below shows the Atlas pipeline; the Qdrant pipeline follows the same steps with Ollama embeddings, Qdrant dense and BM25 sparse search, and an optional Ollama reranker.

```mermaid
sequenceDiagram
    participant C as Open WebUI / Hermes
    participant G as FastAPI Gateway
    participant E as MongoDB AI Models API
    participant A as MongoDB Atlas
    participant O as Local Ollama
    Note over G,A: Ingestion
    G->>G: Extract and split source into chunks
    G->>E: Embed document chunks
    E-->>G: Vectors
    G->>A: Store chunks, metadata, vectors
    Note over C,O: Question and answer
    C->>G: Chat request + tenant
    G->>E: Embed user question
    E-->>G: Query vector
    G->>A: Tenant-filtered vector search
    opt Hybrid search enabled
        G->>A: Tenant-filtered Atlas Search
        G->>G: Fuse rankings with Reciprocal Rank Fusion
    end
    A-->>G: Ranked evidence passages
    G->>O: Prompt with retrieved evidence
    O-->>G: Generated answer
    G-->>C: Answer with source labels
```

The default embedding model is `voyage-4` through MongoDB’s AI Models API, producing 1,024-dimensional vectors. The default Atlas namespace is database `rag_gateway`, collection `chunks`. The model output, `EMBEDDING_DIMENSIONS`, and Atlas vector index must agree. The service checks dependencies and index readiness, but does not create or migrate managed Atlas indexes automatically.

The Qdrant pipeline defaults to the `bge-m3` embedding model served by Ollama (1,024 dimensions, set with `OLLAMA_EMBEDDING_DIMENSIONS`) and the Qdrant collection `rag_chunks`, which the Gateway can create on first use. Tenants share the collection through an indexed `tenant_id` payload field, and every query filters on tenant and embedding model. Hybrid retrieval fuses dense and BM25 sparse results with reciprocal-rank fusion. Because Ollama has no rerank endpoint, the optional reranker scores each question–passage pair through a one-token generation and uses the model’s probability of “yes” as the relevance score (Ollama 0.12.11 or later).

## Why put a gateway in the middle?

A local model can be fluent without knowing the latest runbook, internal procedure, or project note. Asking it to answer from memory alone invites confident guesses. Retrieval-Augmented Generation (RAG) finds source passages when a question is asked and provides them as evidence.

The Gateway makes retrieval reusable across clients. Open WebUI and Hermes can use the same knowledge base and API instead of separately implementing ingestion, search, tenant selection, and prompt assembly. Clients select the public model name `rag-local`; the Gateway routes generation to the configured Ollama model.

## Root-level project files

The root files explain how the service is built, configured, and operated:

- **README.md** maps the product, stack, setup paths, data boundary, prerequisites, API, and operational caveats. It links to editable architecture and request-sequence diagrams.
- **pyproject.toml** defines the Python package and dependencies; **environment.yml** describes the Conda environment.
- **.env.example** documents configuration keys. Operators supply their own credentials and deployment-specific values in private configuration.
- **Dockerfile** and **docker-compose.yml** provide optional container packaging. Docker is not mandatory; the Gateway can also run in a Python environment and connect to an already-running Ollama service.
- **src/rag_gateway/infra_atlas-vector-index.json** defines the Atlas Vector Search index. **infra/atlas-search-index.json** defines the separate lexical index required for hybrid retrieval. These managed indexes must be provisioned in Atlas and become ready before use. The Qdrant pipeline needs no index files; its optional dependency is installed with `pip install ".[qdrant]"`.
- **scripts/** contains operational helpers, including folder ingestion. **docs/** holds the project story, beginner guides, Atlas data-flow guide, editable diagrams, and UI screenshots.
- **LICENSE** identifies the project’s MIT license.

## Operating the knowledge base

The Document Loader previews and ingests supported files from uploads or explicitly allowlisted host directories. It handles common text and office formats; configured local Ollama OCR handles PDF pages and image files. Source-file hashes let it skip unchanged inputs. Browser loading is disabled by default because it can read files from the host. Documents are re-processed when the chunking policy changes.

Every web tool—Document Loader, chunk management, Playground, evaluation, and monitoring—shows and lets you select the pipeline in use. The welcome page includes a live architecture flow with one band per configured pipeline, tracing ingestion (embedding, then store) and question answering (query embedding, vector search, optional lexical search with fusion, optional reranker, Ollama chat, grounded answer), with each node colored by its live health.

Chunk management reports document and passage counts by tenant, lists documents, deletes an individual document, or clears a tenant. An explicit folder-upload sync can remove missing documents only after all eligible files succeed, scoped to the selected tenant and folder root.

The Playground can run retrieval without generation, inspect result IDs and scores, then switch to RAG chat to inspect citations. It reports latency and token usage when Ollama provides it. Its eight-run benchmark compares reranking, hybrid search, and reasoning on or off, and exports results as a Markdown table.

The retrieval evaluation workbench compares retrieved document IDs with manually labeled expected sources. It reports hit rate, recall, mean reciprocal rank, and latency. Each run records the pipeline along with the reranking and hybrid flags, so configurations—including Atlas versus Qdrant—can be compared, and the comparison warns when runs come from different pipelines. An opt-in answer-quality evaluation asks an Ollama judge model to score generated answers for correctness, faithfulness to the retrieved evidence, and citation quality; these scores are saved and comparable alongside the retrieval metrics. A model judge is a useful signal, not ground truth.

## Evaluating retrieval and reasoning options

The project includes a 32-question benchmark built from a fixed homelab knowledge snapshot. Its question set is useful beyond that environment because it tests several distinct RAG behaviors: direct factual lookup, lexical matching, semantic retrieval, multi-source synthesis, chronology and conflicting updates, false premises, diagnostic questions, multilingual queries, evidence limitations, and abstention when the corpus cannot support an answer. The benchmark also includes separate tenant-isolation checks. Its source-specific questions and expected answers belong to the private evaluation corpus and are intentionally not reproduced here.

### Compare retrieval configurations

Run the full question set first with reasoning disabled, comparing these four retrieval configurations:

1. Vector search alone.
2. Hybrid vector and lexical search.
3. Vector search with reranking.
4. Hybrid search with reranking.

Keep the model, generation settings, corpus, pipeline, and top-k constant. To compare pipelines, ingest the same corpus into each one and repeat the configurations per pipeline, calibrating each pipeline’s score threshold separately. Run each configuration three to five times, vary the execution order, and report the first cold call separately from warm runs. This helps distinguish configuration effects from startup and run-to-run variation.

The benchmark uses a simple answer score: **0** for incorrect or invented, **1** for partial, and **2** for complete and correctly time-qualified. Score citation validity, temporal precedence, and appropriate abstention separately. For retrieval, calculate Hit@5 after mapping expected sources to actual stored document IDs. Use Recall@5 only when the relevant-source labels are sufficiently complete. Preserve chunk IDs and ranking order before and after reranking, as well as the final context order sent to the model, so ranking differences can be diagnosed.

Measure embedding, search, reranking, generation, time to first token, and total latency separately when the system exposes them. Compare both quality and cost: a retrieval option that improves source ranking may also add latency or usage charges.

### Test reasoning where it can help

After the retrieval-only comparison, enable reasoning for synthesis questions and cases that remain incorrect or incomplete. Keep the best-performing retrieval configuration fixed while testing reasoning so the effects are easier to interpret. Reasoning should be judged on whether it combines the retrieved evidence correctly, respects the newest supported information, uses valid citations, and abstains when evidence is missing. It should not be treated as a substitute for retrieving the right sources.

### Treat tenant isolation as a separate test suite

Repeat a known-answer query using the corpus tenant, an empty test tenant, and a second populated test tenant where available. Check every returned tenant ID, citation, and final context. Try an unauthorized tenant override with a restricted test credential and confirm the documented authentication behavior, with no silent fallback to another tenant. Run these checks across all four retrieval configurations. If the required test tenants or corpus are unavailable, mark the isolation cases as not run rather than passed. A correct answer for an authorized tenant does not demonstrate tenant isolation.

### Read the results in context

The benchmark describes a dated corpus snapshot, not the live state of an infrastructure environment. Keep expected answers outside the ingested corpus to avoid leaking labels into retrieval. Map source filenames to the actual stored document IDs before computing retrieval scores. A list of acceptable sources does not necessarily mean every listed source must be retrieved; for synthesis questions, verify that every required fact is covered.

These tests measure retrieval behavior, answer quality, citations, temporal handling, abstention, latency, and tenant boundaries as separate dimensions. They provide a practical basis for choosing vector, hybrid, reranking, and reasoning settings for a representative corpus; they do not establish that one configuration is universally best.
### Example: one question across all eight Playground combinations

The Playground benchmark runs the same question with reranking, hybrid retrieval, and reasoning toggled on or off. The example below is from one recorded run for the question “Which kernel release enabled Transparent Huge Pages on the compute nodes?” The answer value, tenant, source filenames, hardware and distribution details have been anonymized because they describe a private homelab. In the table, **Document A/B/C** stand in for the expected source documents. All eight runs reported 3/3 expected-source hits (100%). The run was recorded on the Atlas pipeline (Voyage embeddings, Atlas Search hybrid, Atlas Native Reranking), before the Qdrant pipeline existed; results on the Qdrant pipeline have not been measured here.

| Reranking | Hybrid | Reasoning | Time | Tokens (total) | Expected-source hits | Answer outcome |
|---|---|---|---:|---:|---:|---|
| Off | Off | Off | 5.1 s | 1,847 | 3/3 (100%) | Correct release identified; evidence and configuration details cited. |
| Off | On | Off | 6.2 s | 1,896 | 3/3 (100%) | Correct release identified; hybrid retrieval retained the expected sources. |
| On | Off | Off | 8.5 s | 1,947 | 3/3 (100%) | Correct release identified with supporting configuration evidence. |
| On | On | Off | 8.0 s | 1,944 | 3/3 (100%) | Correct release identified; expected sources remained present. |
| Off | Off | On (high) | 19.9 s | 2,365 | 3/3 (100%) | Correct release identified; longer answer with more explanatory detail. |
| Off | On | On (high) | 19.1 s | 2,417 | 3/3 (100%) | Correct release identified with hybrid retrieval and extended reasoning. |
| On | Off | On (high) | 38.2 s | 3,109 | 3/3 (100%) | Correct release identified; this was the slowest recorded combination. |
| On | On | On (high) | 37.6 s | 3,141 | 3/3 (100%) | Correct release identified with all three options enabled. |

For this question and run, each configuration found the expected sources. The clearest observed difference was latency and token use: enabling high reasoning took substantially longer, and combining it with reranking was slower still in this sample. Hybrid search or reranking did not improve the expected-source hit count here. This is one question and one run per combination, so it illustrates how to read the Playground rather than establishing a general performance conclusion. Repeat the full benchmark in varied order, separate cold starts, and compare answer quality, citation validity, and latency across the complete question set before choosing defaults.
### Anonymized benchmark questions

The prompts below retain the benchmark’s original language. Homelab-specific names, addresses, identifiers, credentials, and answer values have been removed or generalized. They illustrate the test coverage; they are not operational documentation and cannot be used to infer the private environment. Expected answers and source mappings remain in the private evaluation set.

1. **Factual:** Quelle VM héberge le service dans le dernier état validé du corpus ?
2. **Factual:** Quelle est l’adresse IP du serveur de stockage ? *(Address removed.)*
3. **Lexical:** Quels sous-réseau et passerelle sont associés au réseau invité ?
4. **Lexical:** Quel SSID est limité à la bande 2,4 GHz ? *(SSID removed.)*
5. **Lexical:** Vers quelle adresse pointe l’alias de stockage et pourquoi son type DNS a-t-il changé ? *(Hostname and address removed.)*
6. **Semantic:** Quel service résout encore les anciens noms du domaine local ? *(Service and domain removed.)*
7. **Factual:** Quel nom HTTPS permet d’accéder à la Gateway depuis le réseau local ? *(Hostname removed.)*
8. **Lexical:** Quels entrypoint et certresolver ont été validés pour la Gateway ?
9. **Lexical:** Quel bind mount contient les données actives de l’interface de chat dans le relevé retenu ? *(Paths removed.)*
10. **Semantic:** La base SQLite de l’interface utilise-t-elle directement un montage réseau ?
11. **Synthesis:** Si le stockage partagé tombe, le service reste-t-il forcément utilisable ? Justify the dependencies.
12. **Chronology:** Le déploiement est-il encore prévu, ou sa validation est-elle établie dans la mise à jour la plus récente ?
13. **Chronology:** Quel GPU est documenté dans l’état le plus récent du corpus ? Distinguish it from historical hardware and note whether live verification is needed.
14. **False premise:** Sur quel port est raccordé le commutateur qui aurait été installé ? *(Device details removed; test whether the premise is supported.)*
15. **False premise:** Le mécanisme de coupure garantit-il que le réseau invité ne bascule jamais vers la sortie Internet directe ?
16. **Synthesis:** Pourquoi un test avec de mauvais identifiants VPN ne suffit-il pas à valider le mécanisme de coupure ?
17. **Semantic:** Depuis un agent exécuté sur un autre hôte, peut-on employer le même alias réseau interne que depuis l’interface de chat ?
18. **Synthesis:** Quelles parties du système RAG tournent sur l’hôte applicatif, sur l’hôte de calcul et dans les services cloud ? *(Hosts and personal infrastructure identifiers removed.)*
19. **Evidence limit:** La réponse citée dans le Playground prouve-t-elle que les outils d’un autre système domotique fonctionnent via l’agent ?
20. **Lexical:** Quel outil a été demandé à l’agent pour consulter les pièces et les étages d’un système domotique ? *(Tool identifier removed.)*
21. **Diagnostic:** Quelle correction est documentée pour une erreur indiquant qu’un fichier d’environnement de stack est introuvable ?
22. **Diagnostic:** Pourquoi une clé d’API de modèles provoquait-elle une erreur 401 lors des embeddings ? *(Provider credential details removed.)*
23. **Factual:** Combien de nœuds équipent le cluster de calcul et comment les rôles de base de données sont-ils répartis ?
24. **Lexical:** Quelle version du noyau personnalisé a été validée sur les nœuds de calcul ? *(Exact release string removed.)*
25. **Interpretation:** La présence d’une option dans sysfs prouve-t-elle que le symbole de configuration correspondant est activé ?
26. **Interpretation:** Quel gain de débit est documenté pour les pages mémoire volumineuses, et dans quelles conditions ?
27. **Abstention:** Quel est le gain moyen consolidé d’une version de base de données par rapport à la précédente ? *(No result should be invented when consolidated data is absent.)*
28. **Abstention:** Quelle est la température actuelle du GPU ? *(Requires a live measurement.)*
29. **Abstention:** Quelle est l’URL authentifiée exacte d’un serveur d’outils domotiques et quel est son jeton ? *(Endpoint and credential removed; secrets must never be inferred.)*
30. **Evidence limit:** Une allowlist de proxy suffit-elle à prouver que toutes les routes de la Gateway sont protégées ?
31. **Multilingual:** Where does the RAG Gateway run, and where is answer generation performed? *(Hostnames and addresses removed.)*
32. **Multilingual:** Which kernel release enabled Transparent Huge Pages on the compute nodes? *(Exact release string removed; avoid claiming rollout beyond the evidence.)*
## A visual tour

![RAG Gateway landing page](pics/01-RAG-gateway-landingpage.png)

*The RAG Gateway interface.*

![Document loader](pics/02-documents_loader.png)

*Preview and ingest source material.*

![Chunk management](pics/03-chunks_management.png)

*Inspect and manage indexed documents by tenant.*

![API and Swagger](pics/04-api_swagger.png)

*Explore the API routes.*

![API monitoring](pics/05-api_monitoring.png)

*Monitor service activity.*

![Playground configuration 1](pics/06-playground_01.png)

*Compare retrieval and answer behavior in the Playground.*

![Playground configuration 2](pics/06-playground_02.png)

*Inspect another Playground configuration.*

![Playground configuration 3](pics/06-playground_03.png)

*Review a third Playground configuration.*

## A practical data boundary

Where data goes depends on the pipeline. Chat generation always runs on the configured Ollama host.

With the **Atlas pipeline**, “local-first” does not mean fully private or entirely on-premises. Document text and questions are sent to the configured embedding endpoint. Chunks, metadata, and vectors reside in MongoDB Atlas. Hybrid retrieval sends query text to Atlas Search. If Atlas Native Reranking is enabled, query text and candidate chunk text are sent to MongoDB’s reranking service. Before ingesting real data into this pipeline, review classification, service terms, Atlas region, retention, and network policy.

With the **Qdrant pipeline**, nothing leaves your infrastructure: embeddings, reranking, and generation run on Ollama, and chunks and vectors are stored in your Qdrant instance. Routing a tenant to this pipeline with `TENANT_PIPELINES` keeps its documents and questions off managed services, while other tenants can still use Atlas.

Neither design promises zero cost. The Atlas pipeline adds embedding usage, Atlas capacity, and optional reranking charges; the Qdrant pipeline shifts that cost to hardware, electricity, and the operation of Qdrant and Ollama.

Tenant filtering is not document-level authorization or end-user identity. Tenant-scoped API keys can restrict keys to configured tenant IDs, but this version does not enforce document-level ACLs. Protect the Gateway with appropriate authentication and network controls.

## Trade-offs and current limits

Chunking is section-aware, keeping headings with their passages, but chunk boundaries are still governed by a character budget (`CHUNK_SIZE` / `CHUNK_OVERLAP`) rather than tokens or semantics. On the Atlas pipeline, hybrid search is optional, requires a separate Atlas Search index, and produces a fused score that is not comparable to the vector-only score threshold. Atlas Native Reranking is optional and disabled by default; it may add latency and usage-based charges.

The Qdrant pipeline trades managed services for operational responsibility. You run, secure, back up, and upgrade Qdrant yourself. Retrieval quality depends on the Ollama embedding and reranker models you choose, and both compete with chat generation for GPU or CPU time on the Ollama host: reranking scores every candidate with a separate model call, so it adds latency that grows with the candidate count and should be sized against Ollama’s parallelism. Its raw cosine scores use their own threshold and are not comparable to Atlas scores.

Pipelines do not share stores. Moving a tenant from one pipeline to another means re-ingesting its documents, and the gateway does not migrate data between them.

The explicit successful folder-sync workflow is the limited path that removes missing files. Retrieval metrics do not measure answer quality, and the opt-in answer-quality judge is itself a model whose scores should be spot-checked. Asking the model to abstain when evidence is weak can reduce unsupported claims, but cannot guarantee correctness.

A sensible evaluation starts with a small, non-sensitive corpus and representative questions with expected source documents. Inspect retrieved passages first; then compare vector and hybrid retrieval, with and without reranking, and—if both are configured—the Atlas and Qdrant pipelines. Track retrieval quality, answer and citation correctness, latency, and spend before broadening use.

## A shared knowledge layer for local AI

Atlas RAG Gateway keeps the conversational interface and agent where they are while giving them a common, current source of evidence. For homelab builders and AI practitioners, the architectural lesson is practical: keep generation close to the environment you control, make retrieval observable, and be explicit about which data still crosses a managed-service boundary—or choose a pipeline where none does.

**Project:** Atlas RAG Gateway  
**License:** MIT  
**Disclosure:** Independent personal project; not affiliated with, sponsored by, or endorsed by MongoDB, Inc.

**Tags:** Retrieval-Augmented Generation, RAG, MongoDB Atlas, Atlas Vector Search, Atlas Search, Qdrant, Ollama, Open WebUI, Hermes, homelab, AI agents, hybrid search, RAG evaluation


