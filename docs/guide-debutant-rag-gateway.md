# Guide de débutant : Atlas RAG Gateway

> **Statut du projet :** Atlas RAG Gateway est un projet personnel indépendant. Il n'est ni affilié à MongoDB, Inc., ni sponsorisé ou approuvé par cette société.

Ce document explique comment l'application transforme des documents en réponses avec sources, où se trouvent les principales responsabilités dans le code et comment un client comme Open WebUI ou Hermes l'utilise. Lisez aussi [l'histoire du projet (en anglais)](project-story.md) pour comprendre les choix d'architecture.

Malgré son nom, la gateway n'est plus limitée à Atlas. Elle exécute un ou plusieurs **pipelines RAG** interchangeables côte à côte : le pipeline **Atlas** par défaut (embeddings et recherche gérés par MongoDB) et un pipeline **Qdrant** optionnel qui garde embeddings, recherche et reranking entièrement sur vos propres machines. La génération des réponses passe toujours par votre service Ollama local.

## 1. Les fondamentaux

### RAG : rechercher avant de répondre

Un modèle de langage répond à partir de ce qu'il a appris pendant son entraînement et du texte reçu dans sa conversation. Il ne connaît pas automatiquement les documents privés de votre organisation et peut produire une réponse plausible mais inexacte.

Le RAG, pour *Retrieval-Augmented Generation*, ajoute une étape de recherche avant la génération :

1. Transformer la question en représentation de recherche.
2. Retrouver des passages pertinents dans un corpus de documents.
3. Ajouter ces passages à la conversation comme éléments de preuve.
4. Demander au modèle de répondre à partir de ces éléments, et de signaler si les preuves manquent.

La gateway orchestre cette séquence. Le modèle Ollama local génère la réponse ; un *pipeline RAG* transforme les textes en vecteurs de recherche et retrouve les passages.

### Pipelines RAG : des moteurs de recherche interchangeables

Un pipeline couvre tout le chemin, de l'indexation à la recherche : un modèle d'embedding, une base vectorielle, une recherche lexicale (par mots-clés) optionnelle pour la recherche hybride et un reranker optionnel. Deux types de pipeline existent et peuvent fonctionner en même temps :

| | Pipeline Atlas (`type: "atlas"`, par défaut) | Pipeline Qdrant (`type: "qdrant"`, entièrement local) |
| --- | --- | --- |
| Embeddings | Modèle Voyage (`voyage-4`) via l'API AI Models de MongoDB | Modèle d'embedding Ollama (`bge-m3` par défaut) |
| Base vectorielle | MongoDB Atlas Vector Search | Vecteurs denses Qdrant (cosinus) |
| Recherche hybride | Index textuel Atlas Search + reciprocal-rank fusion | Vecteurs creux BM25 Qdrant + reciprocal-rank fusion |
| Reranking | Native Reranking d'Atlas (`$rerank`) | Modèle de reranking hébergé par Ollama |
| Échelle des scores | Cosinus normalisé, `0..1` | Cosinus brut, `-1..1` |
| Frontière des données | Le texte part vers les services cloud MongoDB | Rien ne quitte vos serveurs Ollama et Qdrant |

Les pipelines se déclarent dans `RAG_PIPELINES`, un objet JSON associant un identifiant de pipeline à sa définition, par exemple `{"atlas":{"type":"atlas"},"open":{"type":"qdrant"}}`. Laissé vide, il conserve le comportement d'origine : un seul pipeline Atlas. On ne peut définir qu'un seul pipeline Atlas, mais plusieurs pipelines Qdrant (par exemple avec des collections ou des modèles d'embedding différents).

Chaque requête est routée vers un seul pipeline, dans cet ordre :

1. le champ optionnel `pipeline` de la requête (ingestion, recherche, chat, évaluation, chargeur de documents et outils de chunks) ;
2. sinon, l'association du tenant dans `TENANT_PIPELINES` (identifiant de tenant → identifiant de pipeline) ;
3. sinon, `DEFAULT_RAG_PIPELINE` (le premier pipeline configuré s'il est vide).

Chaque pipeline possède **son propre stockage** : un document ingéré par le pipeline Atlas est introuvable depuis un pipeline Qdrant, et inversement. Ingérez chaque document dans le pipeline qui répondra aux questions le concernant. Les pipelines sont construits à la demande : une requête servie par Qdrant n'ouvre jamais de connexion MongoDB.

Pour le détail de chaque pipeline, voir [flux de données Atlas](atlas-data-flow.md) et [flux de données Qdrant](qdrant-data-flow.md) (en anglais).
### Embedding : représenter le sens par un vecteur

Un embedding est une liste de nombres calculée à partir d'un texte. Des textes dont le sens est proche ont tendance à produire des vecteurs proches. On peut alors chercher des passages liés à une question, même si les mots ne sont pas exactement les mêmes.

Le pipeline Atlas demande le modèle d'embedding `voyage-4` via l'API AI Models de MongoDB pour produire des vecteurs de 1024 dimensions. Le même modèle sert pour les documents et les questions, avec des modes distincts (`document` et `query`). Le nombre de dimensions du modèle, la configuration `EMBEDDING_DIMENSIONS` et l'index Atlas doivent correspondre.

Le pipeline Qdrant appelle le point d'accès `/api/embed` d'Ollama avec `OLLAMA_EMBEDDING_MODEL` (par défaut `bge-m3`, 1024 dimensions). Les modèles qui attendent des instructions différentes pour les questions et les documents peuvent utiliser `OLLAMA_EMBEDDING_QUERY_PREFIX` et `OLLAMA_EMBEDDING_DOCUMENT_PREFIX`. Là aussi, le modèle, `OLLAMA_EMBEDDING_DIMENSIONS` et la taille de la collection Qdrant doivent concorder ; la gateway refuse d'utiliser une collection dont les dimensions diffèrent.

Les deux pipelines comparent les vecteurs par similarité cosinus, mais n'expriment pas le score sur la même échelle. Atlas renvoie un score normalisé entre 0 et 1, et la recherche vectorielle seule écarte les résultats sous `RETRIEVAL_MIN_SCORE` (par défaut `0.72`). Qdrant renvoie la valeur cosinus brute, entre -1 et 1, filtrée par `QDRANT_RETRIEVAL_MIN_SCORE` (par défaut `0.4`). **Les scores des deux pipelines ne sont pas comparables.** Ces seuils sont des points de départ à mesurer sur vos propres questions, pas une garantie universelle de pertinence.

### Chunking : découper un document en passages

Un document entier est souvent trop long pour être envoyé comme un seul résultat de recherche. Le *chunking* le découpe en passages plus courts, que l'on peut retrouver séparément. Le découpage est commun à tous les pipelines.

Le code actuel normalise les espaces et retours à la ligne, découpe le texte en blocs d'environ `CHUNK_SIZE` caractères et conserve un chevauchement de `CHUNK_OVERLAP` caractères entre blocs voisins. Le chevauchement réduit le risque de couper une idée exactement à sa frontière.

Le découpage tient compte des sections. Les titres Markdown (style `#` ou soulignés) délimitent des sections, et chaque chunk est préfixé par la hiérarchie de ses titres : un passage conserve ainsi les titres de sa section et des sections parentes (par exemple « Politique de congés » et « Congé parental »), même lorsqu'il est retrouvé seul. Le chargeur de documents convertit en titres les titres HTML, les styles de titre DOCX et les titres de diapositives PowerPoint ; pour l'OCR, cela dépend de la sortie du parseur. Les titres situés dans des blocs de code délimités sont ignorés, et un texte sans titre conserve un découpage simple par caractères. Les tailles restent comptées en caractères, pas en tokens, et le préfixe de titres compte dans `CHUNK_SIZE`.

La politique de découpage est enregistrée avec chaque chunk. Les documents déjà indexés ne sont pas migrés automatiquement : réingérez-les pour appliquer le nouveau découpage. Le chargeur de documents détecte ce changement de politique et retraite les fichiers concernés.

### Reranking : réordonner les résultats

La recherche vectorielle sélectionne des passages candidats. Un *reranker* examine ensemble la question et les passages candidats, puis les réordonne selon leur pertinence. Le reranking est désactivé par défaut. Définissez `RETRIEVAL_RERANK_ENABLED=true` pour l'activer sur tous les pipelines qui le prennent en charge, ou envoyez `rerank_enabled: true` pour une seule requête. `RETRIEVAL_RERANK_CANDIDATES` (par défaut `100`, maximum `1 000`) limite le pool de candidats. L'ordre reranké est utilisé pour les résultats, tandis que le score minimal continue de filtrer sur le score vectoriel d'origine.

- **Pipeline Atlas :** l'étape MongoDB `$rerank` (Native Reranking d'Atlas) s'exécute après la recherche vectorielle filtrée par tenant, avec le modèle choisi par `RETRIEVAL_RERANK_MODEL` (par défaut `rerank-2.5`). Elle nécessite MongoDB 9.0 ou une version ultérieure et doit être activée dans les paramètres du projet Atlas. Elle ajoute de la latence d'inférence et des coûts liés à l'utilisation, et la question ainsi que le texte des candidats sont envoyés au service de reranking MongoDB ; vérifiez les conditions de service et les règles de données applicables avant de l'activer pour des contenus sensibles.
- **Pipeline Qdrant :** un modèle de reranking hébergé par votre service Ollama, défini par `QDRANT_RERANK_MODEL` (par exemple `dengcao/Qwen3-Reranker-0.6B:Q8_0` ; vide, le reranking est désactivé). Ollama n'ayant pas de point d'accès dédié au reranking, la gateway note chaque paire (question, passage) via `/api/generate` avec le prompt Qwen3-Reranker et lit la probabilité de la réponse « yes » dans les log-probabilités du token ; le résultat est un score entre 0 et 1. Il faut Ollama 0.12.11 ou une version ultérieure. `OLLAMA_RERANK_CONCURRENCY` (par défaut `4`) fixe le nombre de paires notées en parallèle ; alignez-le sur `OLLAMA_NUM_PARALLEL` côté Ollama.

Si le reranking est activé globalement mais qu'un pipeline n'a pas de reranker, ce pipeline l'ignore simplement. Demander explicitement `rerank_enabled: true` sur un tel pipeline renvoie en revanche une erreur.

### Recherche hybride : combiner sens et mots-clés

La recherche hybride exécute une recherche vectorielle filtrée par tenant et une recherche par mots-clés avec le même filtre, puis fusionne leurs classements avec la méthode reciprocal-rank fusion (RRF). Elle peut retrouver à la fois des passages sémantiquement proches et ceux qui contiennent des termes importants, comme des codes produit ou des noms. Elle est désactivée par défaut : définissez `RETRIEVAL_HYBRID_ENABLED=true` ou envoyez `hybrid_enabled: true` pour une requête. `RETRIEVAL_HYBRID_CANDIDATES` limite chaque branche.

- **Pipeline Atlas :** la branche mots-clés est Atlas Search. Créez un index Atlas Search distinct nommé `ATLAS_SEARCH_INDEX` (par défaut `rag_chunks_text`) avec [`infra/atlas-search-index.json`](../infra/atlas-search-index.json) ; il indexe le texte des chunks et le `tenant_id` comme token.
- **Pipeline Qdrant :** la branche mots-clés utilise des vecteurs creux BM25 calculés par la gateway à l'ingestion (mots en minuscules et sans accents, adaptés au français et à l'anglais) et stockés à côté du vecteur dense. Qdrant applique la pondération IDF au moment de la requête ; aucun index supplémentaire n'est à créer manuellement.

En mode hybride, `score` est le score fusionné et non le score vectoriel : il utilise encore une autre échelle. Le score vectoriel minimal s'applique à la branche vectorielle avant la fusion, tandis que les résultats trouvés uniquement par mots-clés restent éligibles. La réponse inclut les scores de chaque branche (`vector_score`, `lexical_score`) lorsqu'ils existent.

### Niveau de raisonnement : régler le mode de réflexion d'Ollama

Définissez `OLLAMA_REASONING_EFFORT` sur un niveau pris en charge par le modèle Ollama configuré ; laissez le paramètre vide pour conserver le comportement par défaut du modèle. Le champ **Reasoning effort** du playground peut remplacer ce réglage pour une seule requête de chat. Les valeurs dépendent du modèle : consultez ses métadonnées Ollama ; une valeur non prise en charge peut revenir au niveau par défaut. Ce paramètre règle l'effort de réflexion sans afficher sa trace dans le playground.

### Playground et évaluation de la recherche

Le playground affiche l'activité de la requête, sa durée, l'utilisation des tokens lorsqu'elle est renvoyée par Ollama, les scores des sources et, en option, le taux de documents attendus retrouvés. Ce taux compare les identifiants retournés aux identifiants attendus ; il ne mesure pas l'exactitude de la réponse. Un sélecteur de **pipeline** choisit le pipeline configuré qui traite la requête (ou laisse le choix à l'association du tenant et au pipeline par défaut). Le benchmark exécute la même question de chat avec les huit combinaisons de reranking, recherche hybride et raisonnement activé/désactivé. Il compare les réponses, sources, scores, durées et tokens, puis peut copier un tableau Markdown dans le presse-papiers. Le raisonnement activé utilise le niveau saisi ou `high` si le champ est vide ; le mode désactivé demande `none`.

L'outil d'évaluation accepte jusqu'à 100 cas annotés, un choix de pipeline et des cases séparées pour le reranking et la recherche hybride. Il mesure la recherche avec le taux de réussite (hit rate), le rappel, le MRR (rang du premier document attendu) et la latence. Le pipeline et les valeurs effectives des options sont conservés avec chaque exécution ; son nom inclut par exemple `tenant=default | rerank=on | hybrid=off`. On peut comparer des exécutions ayant le même tenant, le même top K et le même jeu de questions/documents attendus, même si leurs options diffèrent. Comparer des exécutions de pipelines différents affiche un avertissement, car leurs stockages et leurs échelles de score diffèrent. Les anciennes exécutions ne contenant pas ces options les affichent comme inconnues.

L'évaluation de la qualité des réponses est optionnelle. Cochez la case correspondante (ou envoyez `answer_quality: true`) et fournissez une `expected_answer` pour chaque cas. Pour chaque cas, la gateway recherche les preuves une seule fois, génère une réponse avec le prompt RAG habituel et `OLLAMA_MODEL`, puis demande au même modèle Ollama, à température nulle, de jouer le rôle de juge. Le juge renvoie des scores de 0 à 1 pour l'**exactitude** par rapport à la réponse de référence, la **fidélité** aux preuves retrouvées et la **qualité des citations** (les affirmations citées sont-elles étayées, les affirmations qui en ont besoin sont-elles citées), avec une explication. La gateway compte aussi elle-même les citations de type `[S1]` et indique celles qui sont valides ou non. Cela ajoute deux appels Ollama par cas. Ces scores sont des estimations, pas une vérité de référence : validez-les sur quelques exemples annotés par des humains.

## 2. Vue d'ensemble

La gateway, ses clients et Ollama tournent sur votre poste ou votre réseau local. Ce qui sort de cet environnement dépend du pipeline : le pipeline Atlas envoie le texte des documents et des questions au point d'accès du modèle AI MongoDB et stocke chunks et vecteurs dans Atlas, alors que le pipeline Qdrant ne communique qu'avec vos propres serveurs Ollama et Qdrant. La génération de la réponse reste toujours sur le service Ollama configuré.

```mermaid
flowchart LR
    subgraph Local["Votre poste ou réseau local"]
        Docs["Documents : .txt/.md, PDF, Office, images"]
        Script["scripts/ingest_folder.py ou chargeur de documents"]
        UI["Open WebUI"]
        Agent["Hermes ou autre client OpenAI-compatible"]
        GW["FastAPI : RAG Gateway"]
        Router{"Routeur de pipeline<br/>requête > tenant > défaut"}
        Ollama["Ollama : modèle de chat"]
        subgraph QdrantPipe["Pipeline Qdrant (entièrement local)"]
            OEmb["Embeddings Ollama (bge-m3)"]
            Qdrant["Qdrant : dense + BM25 creux"]
            ORerank["Reranker Ollama (optionnel)"]
        end
        Docs --> Script
        Script -->|"POST /v1/ingest"| GW
        UI -->|"POST /v1/chat/completions"| GW
        Agent -->|"POST /v1/chat/completions"| GW
        GW --> Router
        Router --> OEmb --> Qdrant -.-> ORerank
        GW -->|"prompt enrichi"| Ollama
    end

    subgraph Cloud["Pipeline Atlas (services cloud)"]
        Voyage["API AI Models MongoDB : embeddings Voyage"]
        Atlas["MongoDB Atlas : Vector Search + Atlas Search"]
        ARerank["Native Reranking Atlas (optionnel)"]
    end

    Router -->|"texte des documents ou questions"| Voyage
    Voyage --> Atlas -.-> ARerank
```

La page d'accueil (`/`) dessine cette architecture en direct dans son panneau **Gateway architecture and live flow**. Elle comporte deux couloirs, *Document ingestion* et *Question answering*, et une bande en pointillés par pipeline configuré : embedding → stockage pour l'ingestion ; embedding de la question → recherche vectorielle (plus recherche par mots-clés optionnelle fusionnée par RRF) → reranker optionnel → chat Ollama → réponse sourcée pour les questions. Chaque nœud est coloré selon son état de santé actuel : un modèle Ollama manquant ou un service Qdrant ou Atlas injoignable se repère d'un coup d'œil.

## 3. Structure du code

Le code applicatif se trouve dans `src/rag_gateway/`. Chaque module a une responsabilité principale. Tout ce qui dépend d'un modèle d'embedding, d'une base vectorielle ou d'un reranker particulier se trouve dans le paquet `pipelines/` ; le reste de la gateway ne connaît que l'interface commune `RagPipeline`.

| Fichier | Responsabilité |
| --- | --- |
| [main.py](../src/rag_gateway/main.py) | Démarre FastAPI, vérifie l'authentification, expose les routes HTTP, choisit le pipeline de chaque requête et coordonne ingestion, recherche et génération. |
| [config.py](../src/rag_gateway/config.py) | Lit les paramètres d'environnement, vérifie certaines valeurs comme la taille et le chevauchement des chunks, et interprète `RAG_PIPELINES`, `DEFAULT_RAG_PIPELINE` et `TENANT_PIPELINES`. |
| [models.py](../src/rag_gateway/models.py) | Définit les corps de requête et de réponse (ingestion, chargeur de documents, évaluation), y compris le champ optionnel `pipeline`. |
| [chunking.py](../src/rag_gateway/chunking.py) | Découpe le texte en chunks avec chevauchement, en tenant compte des sections et en conservant leurs titres. |
| [rag.py](../src/rag_gateway/rag.py) | Recherche les sources via le pipeline choisi, les assemble dans le prompt avec des preuves nettoyées et extrait la requête depuis l'historique de chat. |
| [answer_evaluation.py](../src/rag_gateway/answer_evaluation.py) | Construit le prompt du juge Ollama, valide son verdict JSON et compte les citations `[S1]` valides et invalides. |
| [document_loader.py](../src/rag_gateway/document_loader.py) | Parcourt des dossiers, extrait plusieurs formats, appelle le modèle OCR Ollama configuré pour les pages/images et transmet la progression. |
| [operations.py](../src/rag_gateway/operations.py) | Base SQLite des jobs d'ingestion et des exécutions d'évaluation. |
| [observability.py](../src/rag_gateway/observability.py), [telemetry.py](../src/rag_gateway/telemetry.py) | Suivi des requêtes, durées par étape, métriques Prometheus, traces OpenTelemetry et enregistrement de l'usage et du coût des modèles. |
| [environment.py](../src/rag_gateway/environment.py) | Lecture des paramètres avec secrets masqués et écriture atomique de `.env` pour l'éditeur d'environnement. |
| [runner.py](../src/rag_gateway/runner.py), [\_\_main\_\_.py](../src/rag_gateway/__main__.py) | Lancent Uvicorn avec `GATEWAY_BIND_ADDRESS` et `GATEWAY_PORT` (`python -m rag_gateway`). |
| [store.py](../src/rag_gateway/store.py), [voyage.py](../src/rag_gateway/voyage.py) | Simples modules de compatibilité qui réexportent `AtlasStore` et `VoyageEmbedder` depuis le paquet `pipelines`. |
| [pipelines/base.py](../src/rag_gateway/pipelines/base.py) | Interface `RagPipeline` (indexer, rechercher, supprimer, lister, santé), capacités (hybride, reranking, type de score) et erreurs de pipeline. |
| [pipelines/registry.py](../src/rag_gateway/pipelines/registry.py) | `PipelineRouter` : choisit le pipeline (requête > tenant > défaut) et construit les pipelines à la demande. |
| [pipelines/atlas/pipeline.py](../src/rag_gateway/pipelines/atlas/pipeline.py), [pipelines/atlas/store.py](../src/rag_gateway/pipelines/atlas/store.py) | Pipeline Atlas : embeddings Voyage, puis `AtlasStore` écrit, remplace, supprime et recherche les chunks avec Vector Search, l'hybride Atlas Search et `$rerank`. |
| [pipelines/qdrant/pipeline.py](../src/rag_gateway/pipelines/qdrant/pipeline.py) | Pipeline Qdrant : création de la collection, recherche dense et hybride filtrée par tenant, fusion RRF, reranking optionnel et contrôles de santé. |
| [pipelines/qdrant/sparse.py](../src/rag_gateway/pipelines/qdrant/sparse.py) | Encodeur de vecteurs creux BM25 utilisé pour la recherche par mots-clés Qdrant. |
| [pipelines/embedders/voyage.py](../src/rag_gateway/pipelines/embedders/voyage.py) | Appelle le point d'accès du modèle AI MongoDB, groupe les textes en lots et réessaie certaines erreurs temporaires. |
| [pipelines/embedders/ollama.py](../src/rag_gateway/pipelines/embedders/ollama.py) | Appelle `/api/embed` d'Ollama pour les pipelines Qdrant, par lots et avec des préfixes question/document optionnels. |
| [pipelines/rerankers/ollama.py](../src/rag_gateway/pipelines/rerankers/ollama.py) | Note les paires (question, passage) avec un modèle de reranking hébergé par Ollama. |
| [static/](../src/rag_gateway/static/) | Outils web (accueil, playground, évaluation, chargeur de documents, chunks, monitoring, environnement, Ollama) ; `pipelines.js` est le sélecteur de pipeline partagé. |
| [scripts/ingest_folder.py](../scripts/ingest_folder.py) | Parcourt un dossier local et envoie les fichiers texte/Markdown à l'API. |
| [scripts/document_loader.py](../scripts/document_loader.py) | Interface CLI du chargeur multi-format Ollama. |
| [infra/atlas-vector-index.json](../infra/atlas-vector-index.json) | Exemple de définition de l'index Vector Search à créer dans Atlas (pipeline Atlas uniquement). |
| [compose.yaml](../compose.yaml) | Décrit le lancement optionnel de la gateway dans Docker Compose ; l'image inclut les extras `loader` et `qdrant`. |

### Routes HTTP principales

Les routes `/v1/*` demandent un bearer token. Avec `API_KEY_REGISTRY` vide, il doit correspondre à `GATEWAY_API_KEY`. Si le registre est configuré, les requêtes API standard exigent une clé inscrite et autorisée pour le tenant demandé. Les outils web acceptent soit la clé administrateur `GATEWAY_API_KEY` (tous les tenants), soit une clé inscrite limitée à ses tenants autorisés.

| Route | Utilité |
| --- | --- |
| `GET /v1/models` | Annonce le nom de modèle exposé par la gateway, par défaut `rag-local`. |
| `GET /v1/status` | Retourne l'état non sensible d'Ollama, de l'authentification et de chaque pipeline configuré (embedding, base vectorielle, recherche par mots-clés, reranker, capacités, santé) ; pour Atlas, cela inclut l'index vectoriel et l'API MongoDB AI. |
| `GET /v1/pipelines` | Liste les pipelines configurés, le pipeline par défaut et les associations de tenants visibles par la clé ; utilisée par le sélecteur de pipeline des outils web. |
| `GET /tools/playground` | Ouvre le playground pour tester la recherche, le chat RAG et le benchmark à huit combinaisons. |
| `GET /tools/evaluation` | Ouvre l'outil d'évaluation annotée (recherche et qualité des réponses) et de comparaison des baselines enregistrées. |
| `GET /tools/ollama` | Gère les modèles Ollama et affiche leurs détails et options de raisonnement rapportées. |
| `GET /v1` | Retourne l'état authentifié de la gateway et ses routes de compatibilité. |
| `GET /v1/api/tags` | Retourne une liste de modèles compatible Ollama contenant le modèle de la gateway. |
| `GET /v1/api/ps` | Retourne une réponse compatible Ollama avec une liste vide ; l'état mémoire du modèle backend n'est pas exposé. |
| `GET /v1/api/version` | Retourne une version compatible Ollama contenant la version de l'application gateway. |
| `POST /v1/api/chat` | Accepte les requêtes de chat Ollama et les adapte au même flux RAG de chat. |
| `POST /v1/ingest` | Reçoit un document, le découpe, crée ses embeddings et enregistre ses chunks dans le pipeline choisi. |
| `DELETE /v1/documents/{document_id}` | Supprime un document pour le tenant sélectionné. |
| `GET /v1/chunks/tenants` | Affiche le nombre de documents et de chunks pour les tenants autorisés à cette clé. |
| `GET /v1/chunks/documents?tenant_id=...` | Liste les documents source et leur nombre de chunks pour un tenant. |
| `DELETE /v1/chunks/documents/{document_id}?tenant_id=...` | Supprime un document source. |
| `DELETE /v1/chunks/tenant?tenant_id=...` | Supprime tous les documents d'un tenant. |
| `GET /v1/admin/environment` | Lecture administrateur des paramètres, avec secrets masqués. |
| `PUT /v1/admin/environment` | Mise à jour persistante des paramètres, réservée à l'administrateur. |
| `POST /v1/admin/environment/gateway-api-key` | Génère une nouvelle clé, retournée une fois et non persistée avant enregistrement. |
| `POST /v1/retrieve` | Recherche et retourne les passages correspondant à une question, sans génération de réponse. |
| `POST /v1/evaluations/retrieval` | Évalue des cas annotés ; accepte `pipeline`, `rerank_enabled`, `hybrid_enabled` et `answer_quality`. |
| `GET /v1/evaluations/retrieval?tenant_id=...` | Liste les exécutions enregistrées, leurs options et métriques pour un tenant. |
| `GET /v1/evaluations/retrieval/{run_id}/compare/{baseline_id}` | Compare les exécutions compatibles, y compris avec des options de recherche différentes ; avertit si les pipelines diffèrent. |
| `POST /v1/chat/completions` | Effectue la recherche, enrichit la conversation et transmet la demande à Ollama. |
| `GET /healthz` et `GET /readyz` | Vérifient respectivement que le processus répond et que la configuration essentielle et le pipeline **par défaut** sont disponibles. |

`POST /v1/ingest`, `POST /v1/retrieve`, `POST /v1/chat/completions` ainsi que les requêtes d'évaluation et du chargeur de documents acceptent un champ optionnel `pipeline` dans leur corps ; les routes `/v1/chunks/*` et de suppression de document acceptent un paramètre de requête `pipeline`. Sans lui, c'est l'association du tenant ou le pipeline par défaut qui s'applique. Un identifiant de pipeline inconnu, ou une demande explicite de reranking ou de recherche hybride sur un pipeline qui ne les prend pas en charge, renvoie une erreur client.

La page `/tools/chunks` présente les mêmes statistiques par tenant et la liste des documents pour le pipeline sélectionné. Elle permet de supprimer un document ou tous ceux d'un tenant ; pour une suppression complète, il faut saisir l'identifiant du tenant afin de confirmer. Utilisez une clé autorisée pour le tenant concerné.

La page racine (`/`) donne accès aux outils et à la documentation API, affiche l'état en direct d'Ollama, de l'authentification et de chaque pipeline configuré (pour Atlas : le cluster, l'index vectoriel et l'API MongoDB AI Models ; pour Qdrant : la collection, le modèle d'embedding et le modèle de reranking), et montre le flux d'architecture en direct décrit dans la [vue d'ensemble](#2-vue-densemble). Un pipeline Qdrant est signalé indisponible si son modèle d'embedding Ollama n'est pas installé, et dégradé si son modèle de reranking configuré manque. `/tools/environment` permet de modifier tous les paramètres, y compris ceux des pipelines, et les enregistre dans `.env` ; les secrets existants sont masqués. Le bouton **Generate new GATEWAY_API_KEY** crée une clé aléatoire cryptographique affichée une seule fois pour être copiée. Copiez-la avant l'enregistrement, puis redémarrez la gateway et mettez à jour les clients. Cette page d'administration exige le `GATEWAY_API_KEY` courant et doit être utilisée uniquement sur localhost ou en HTTPS de confiance. Dans le gestionnaire Ollama, **Show** affiche les métadonnées du modèle et les niveaux de raisonnement éventuellement rapportés ; c'est aussi un endroit pratique pour télécharger les modèles d'embedding et de reranking d'un pipeline Qdrant.

## 4. Comment un document est ingéré

L'ingestion prépare les données pour les futures recherches. Elle ne demande pas encore au modèle de chat de rédiger une réponse. Le script historique `scripts/ingest_folder.py` prend seulement les fichiers UTF-8 `.txt` et `.md`.

1. `scripts/ingest_folder.py` parcourt récursivement le dossier et sélectionne les fichiers `.txt` et `.md` encodés en UTF-8.
2. Pour chaque fichier, le script envoie son texte, son chemin relatif comme `document_id`, un `tenant_id` et des métadonnées à `POST /v1/ingest`. Le script n'a pas d'option de pipeline : ses documents vont au pipeline associé au tenant dans `TENANT_PIPELINES`, ou au pipeline par défaut. Un appel direct à l'API peut ajouter `"pipeline": "open"` au corps.
3. FastAPI valide le corps de la requête, vérifie la limite `MAX_DOCUMENT_CHARS`, choisit le pipeline, puis demande au module de chunking de découper le texte en chunks par section.
4. Le pipeline crée les embeddings du document et enregistre les chunks :
   - **Atlas :** `VoyageEmbedder` envoie les chunks au point d'accès du modèle AI MongoDB configuré avec `input_type=document`. Les requêtes sont limitées par `EMBEDDING_BATCH_SIZE` et un budget de tokens estimé ; les erreurs temporaires sélectionnées font l'objet de tentatives avec délai progressif. `AtlasStore` enregistre ensuite chaque chunk dans la collection Atlas.
   - **Qdrant :** `OllamaEmbedder` envoie les chunks (avec le préfixe document optionnel) à `/api/embed` d'Ollama, par lots de `EMBEDDING_BATCH_SIZE`. Le pipeline calcule aussi un vecteur creux BM25 par chunk, crée la collection à la première utilisation si `QDRANT_AUTO_CREATE=true`, puis enregistre un point Qdrant par chunk avec un vecteur dense nommé `dense` et un vecteur creux `bm25`.
5. Dans les deux cas, chaque chunk est enregistré avec son tenant, son document, son numéro d'ordre, ses métadonnées, le modèle et la dimension d'embedding, la politique de chunking et un hash SHA-256 du texte. Les pipelines Qdrant partagent une collection entre tenants et s'appuient sur un champ `tenant_id` indexé ; chaque requête filtre sur le tenant et le modèle d'embedding.

```mermaid
sequenceDiagram
    autonumber
    actor Opérateur
    participant Script as ingest_folder.py
    participant API as FastAPI / Gateway
    participant Chunker as chunking.py
    participant Emb as Embedder (Voyage ou Ollama)
    participant Store as Stockage (Atlas ou Qdrant)

    Opérateur->>Script: Dossier, tenant, URL de la gateway
    loop Pour chaque fichier .txt ou .md
        Script->>Script: Lire le fichier et calculer son chemin relatif
        Script->>API: POST /v1/ingest + bearer + texte/métadonnées
        API->>API: Valider le document et sa taille, choisir le pipeline
        API->>Chunker: chunk_text(texte, taille, chevauchement)
        Chunker-->>API: Chunks par section
        alt Pipeline Atlas
            API->>Emb: API AI Models MongoDB (input_type=document)
            Emb-->>API: Vecteurs Voyage
            API->>Store: AtlasStore.replace_document : bulk upsert, suppression des chunks excédentaires
        else Pipeline Qdrant
            API->>Emb: Ollama /api/embed (préfixe document)
            Emb-->>API: Vecteurs denses
            API->>API: Calculer les vecteurs creux BM25
            API->>Store: Upsert des points (dense + bm25), suppression des chunks excédentaires
        end
        Store-->>API: Résultat d'enregistrement
        API-->>Script: Nombre de chunks enregistrés et pipeline
    end
    Script-->>Opérateur: Résumé des fichiers traités et échecs
```

Les identifiants de chunks sont déterministes pour un tenant, un document et un numéro de chunk (dans Qdrant, un UUID dérivé de ces trois valeurs). Réingérer un fichier remplace ses chunks et supprime ceux qui dépassent si le nouveau document est plus court. En revanche, le script ne synchronise pas les suppressions de fichiers : si un fichier disparaît du dossier, son document reste dans le stockage du pipeline jusqu'à une suppression explicite.

Une ingestion directe est aussi possible en appelant `POST /v1/ingest` avec un corps JSON contenant `tenant_id`, `document_id`, `text` et éventuellement `metadata` et `pipeline`.

### Chargeur multi-format Ollama

Le chargeur partage le moteur `document_loader.py` entre un CLI et l'interface web locale. Le modèle OCR par défaut est `glm-ocr:latest` : les pages PDF sont rendues localement en images puis envoyées via l'API locale d'Ollama ; les fichiers PNG/JPEG sont envoyés directement à Ollama, tandis que les fichiers TIFF/BMP sont d'abord convertis localement. Pillow n'est requis que pour convertir TIFF/BMP, pas pour l'OCR PNG/JPEG. Les formats texte, CSV, HTML, JSON, XML/YAML, DOCX, XLSX/XLSM et PPTX utilisent des extracteurs locaux. Pour DOCX et PPTX, les textes et tableaux sont lus, mais les images incorporées ne sont pas analysées par cette version. Lorsque le chargeur web est activé, l'application journalise les modèles détectés par Ollama au démarrage.

Installez les bibliothèques optionnelles et vérifiez que le modèle configuré est disponible dans Ollama :

```bash
python -m pip install -e ".[dev,loader]"
```

La fiche NVIDIA documente Transformers et vLLM, pas une distribution officielle Ollama. Utilisez un paquet/build Ollama local compatible et vérifiez qu'il accepte des requêtes image avant de traiter un grand corpus. Le chargeur vérifie que le tag configuré apparaît dans la liste des modèles Ollama, mais sa présence ne garantit pas à elle seule la compatibilité de l'architecture.

Exemple CLI, avec inclusion et exclusion explicites :

```bash
export GATEWAY_API_KEY="your-local-key"
python scripts/document_loader.py ./sample-docs --tenant default \
    --include .pdf,.txt,.md,.docx,.xlsx,.pptx,.csv,.html \
    --exclude .log
```

La recherche est récursive par défaut. Le CLI affiche l'étape et le nom du fichier courant, continue après un échec individuel et termine avec un bilan général.

Pour l'interface web, autorisez explicitement les dossiers lisibles depuis l'hôte de la gateway. La fonction est désactivée par défaut, car elle donne accès à des fichiers locaux :

```dotenv
DOCUMENT_LOADER_ENABLED=true
DOCUMENT_LOADER_ROOTS=["/data/policies","/data/handbooks"]
DOCUMENT_PARSER_MODEL=glm-ocr:latest
```

Après redémarrage du service, ouvrez `http://127.0.0.1:8000/tools/document-loader` et saisissez `GATEWAY_API_KEY` ou une clé de tenant inscrite. Choisissez le pipeline cible (ou gardez celui du tenant) ; la page indique quel modèle d'embedding et quel stockage recevront les documents. Vous pouvez sélectionner ou glisser-déposer des fichiers et des dossiers depuis votre appareil ; les chemins relatifs des dossiers sont conservés comme identifiants de document. Un hash des octets source permet d'ignorer les fichiers inchangés avant extraction/OCR, embedding et écriture dans le stockage ; cette vérification se fait dans le pipeline choisi, et un fichier est retraité si sa politique de chunking, son modèle d'embedding ou son modèle de parsing enregistrés diffèrent. Pour un dossier sélectionné, la case optionnelle **Remove indexed documents missing from this folder** synchronise uniquement le préfixe de ce dossier pour le tenant et le pipeline sélectionnés, et seulement si tous les fichiers éligibles réussissent. Un échec ou une annulation empêche toute suppression. Les envois de fichiers individuels, les scans de répertoires de l'hôte et les reprises ne suppriment jamais de documents indexés. L'interface permet aussi de parcourir les répertoires du serveur autorisés par `DOCUMENT_LOADER_ROOTS`. Les envois sont limités à 500 fichiers, 50 MiB par fichier et 200 MiB par job. La page affiche le fichier courant, les fichiers inchangés ou ignorés, les suppressions et l'avancement. L'historique des imports est enregistré dans la base SQLite configurée par `OPERATIONS_DB_PATH` et reste accessible après redémarrage si la base est conservée. Les imports encore en cours au redémarrage passent au statut `interrupted` et doivent être relancés. Une clé inscrite doit autoriser le tenant sélectionné ; la clé administrateur donne accès à tous les tenants. Le texte extrait doit respecter `MAX_DOCUMENT_CHARS`.

### Tester les documents envoyés dans le playground

Une fois l'ingestion terminée avec succès dans le chargeur de documents, ouvrez `http://127.0.0.1:8000/tools/playground`, indiquez le même tenant et un bearer token autorisé, sélectionnez **le même pipeline** que pour l'ingestion, puis choisissez **Retrieve sources only**. Posez une question sur le contenu envoyé pour afficher les chunks correspondants, leurs identifiants de document et leurs scores de recherche. Ce mode teste l'extraction et la recherche sans appeler le modèle de chat. En mode **Answer with RAG**, le playground affiche la durée, les tokens rapportés par Ollama, les scores des sources et, en option, leur correspondance avec des documents attendus. **Benchmark all 8 combinations** compare reranking, recherche hybride et raisonnement activés/désactivés ; les réponses et scores sont affichés, et le tableau peut être exporté en Markdown vers le presse-papiers. Les options que le pipeline choisi ne peut pas honorer (par exemple le reranking sur un pipeline Qdrant sans `QDRANT_RERANK_MODEL`) sont désactivées.

La recherche nécessite toutefois les services du pipeline choisi : pour Atlas, le service d'embedding MongoDB AI et MongoDB Atlas avec un index Vector Search opérationnel ; pour Qdrant, le modèle d'embedding Ollama et un serveur Qdrant joignable. L'OCR des PDF et images peut aussi nécessiter le parseur Ollama configuré pendant l'ingestion. Le mode **Answer with RAG** appelle en plus le modèle de chat Ollama configuré. Un simple aperçu ne réalise pas l'ingestion : attendez la fin du job du chargeur avant de tester le document dans le playground.

## 5. Comment une question devient une réponse

Un utilisateur écrit dans Open WebUI ou envoie une demande depuis Hermes. Ces applications n'interrogent pas elles-mêmes Atlas ou Qdrant : elles appellent la gateway, qui applique la même logique de recherche quel que soit le client.

1. Le client envoie une requête OpenAI-compatible à `POST /v1/chat/completions`, avec `messages`, un bearer token et éventuellement `X-Tenant-ID` et un champ `pipeline`.
2. La gateway choisit le pipeline (`pipeline` de la requête > `TENANT_PIPELINES` > `DEFAULT_RAG_PIPELINE`), puis extrait les trois derniers messages utilisateur non vides et les combine pour fournir un peu de contexte aux questions de suivi, par exemple « et pour les sauvegardes ? ».
3. La question combinée est transformée en vecteur par l'embedder du pipeline : le point d'accès du modèle AI MongoDB avec `input_type=query` pour Atlas, ou `/api/embed` d'Ollama avec le préfixe de requête optionnel pour Qdrant.
4. Le pipeline recherche dans le tenant autorisé et pour le modèle d'embedding configuré :
   - **Atlas :** `$vectorSearch`, plus la recherche textuelle Atlas Search si la recherche hybride est activée. Les résultats vectoriels sont filtrés par `RETRIEVAL_MIN_SCORE` (échelle 0..1).
   - **Qdrant :** recherche dense sur le vecteur `dense`, plus une recherche BM25 sur le vecteur creux `bm25` si la recherche hybride est activée. Les résultats denses sont filtrés par `QDRANT_RETRIEVAL_MIN_SCORE` (échelle cosinus brute).
   En mode hybride, la gateway fusionne les deux classements avec reciprocal-rank fusion ; le score fusionné utilise une autre échelle et n'est pas filtré par le seuil vectoriel. Le reranking optionnel réordonne ensuite les candidats vectoriels ou le pool fusionné, avec `$rerank` d'Atlas ou le reranker hébergé par Ollama.
5. La gateway ajoute les extraits trouvés à un message système. Les sources sont identifiées `[S1]`, `[S2]`, etc. Les textes des documents sont des données non fiables : certains marqueurs de prompt et de citation sont neutralisés, et le bloc d'évidence utilise un délimiteur aléatoire.
6. La requête enrichie est envoyée à l'API de chat locale d'Ollama.
7. La réponse est renvoyée au client. En mode non-streaming, les sources sont dans le champ `sources` de la réponse. En streaming, elles apparaissent dans un premier événement SSE utilisant une extension non standard `sources` ; certains clients peuvent l'ignorer.

```mermaid
sequenceDiagram
    autonumber
    actor Personne
    participant Client as Open WebUI / Hermes / autre client
    participant GW as RAG Gateway
    participant Emb as Embedder (Voyage ou Ollama)
    participant Store as Atlas ou Qdrant
    participant Rerank as Reranker (optionnel)
    participant Ollama as Chat Ollama local

    Personne->>Client: Pose une question
    Client->>GW: POST /v1/chat/completions + bearer + tenant
    GW->>GW: Choisir le pipeline, lire les derniers tours utilisateur
    GW->>Emb: Embedding de la question (mode requête)
    Emb-->>GW: Vecteur de requête
    alt Pipeline Atlas
        GW->>Store: $vectorSearch (+ Atlas Search si hybride), filtre tenant
    else Pipeline Qdrant
        GW->>Store: Recherche dense (+ BM25 creux si hybride), filtre tenant
    end
    Store-->>GW: Chunks candidats et scores
    GW->>GW: Écarter les scores vectoriels sous le seuil, fusion RRF si hybride
    opt Reranking activé
        GW->>Rerank: Question + candidats ($rerank Atlas ou reranker Ollama)
        Rerank-->>GW: Scores de pertinence
    end
    GW->>GW: Ajouter les preuves au prompt avec citations [S1], [S2]
    GW->>Ollama: Conversation enrichie
    Ollama-->>GW: Réponse, éventuellement en SSE
    GW-->>Client: Réponse et métadonnées de sources
    Client-->>Personne: Afficher la réponse
```

Quand aucune source ne dépasse le seuil, la gateway indique au modèle qu'aucune preuve pertinente n'a été retrouvée et lui demande de ne pas inventer de faits sourcés. Ce mécanisme réduit le risque d'hallucination, mais ne garantit pas à lui seul la justesse de chaque réponse.

## 6. Configurer Open WebUI et Hermes

Les deux clients doivent se connecter à la **gateway RAG**, et non directement à Ollama, à Qdrant ou à l'API AI Models de MongoDB. La gateway recherche le contexte filtré par tenant dans le pipeline choisi, l'ajoute à la conversation, puis appelle Ollama.

### Avant la connexion

1. Démarrez la gateway et vérifiez qu'elle est prête avec `GET /readyz`.
2. Ingérez quelques documents de test avec le tenant souhaité. L'ingestion reçoit `tenant_id` dans le corps ; le chat sélectionne le même tenant avec `X-Tenant-ID`. Les clients de chat ne peuvent généralement pas ajouter de champ `pipeline` : assurez-vous donc que les documents ont été ingérés dans le pipeline qui sert ce tenant, en associant le tenant dans `TENANT_PIPELINES` ou en vous appuyant sur `DEFAULT_RAG_PIPELINE`.
3. Vérifiez que la clé API est acceptée :

   ```bash
   curl -H "Authorization: Bearer VOTRE_CLE_GATEWAY" \
     http://127.0.0.1:8000/v1/models
   ```

4. Choisissez l'URL de gateway accessible depuis le client :
   - Client sur le même hôte : `http://localhost:8000/v1`
   - Open WebUI dans Docker et gateway sur l'hôte : `http://host.docker.internal:8000/v1` (le conteneur doit pouvoir résoudre et joindre l'hôte)
   - Les deux dans Docker sur le même réseau : utilisez le nom du service gateway, par exemple `http://rag-gateway:8000/v1`

Le client doit utiliser la clé bearer brute de la gateway. N'utilisez pas `MONGODB_API_KEY` ni `QDRANT_API_KEY` ici : ces clés servent uniquement aux appels de la gateway vers les services de ses pipelines. Si `API_KEY_REGISTRY` n'est pas vide, choisissez une clé brute enregistrée et autorisée pour le tenant.

### Open WebUI

1. Ouvrez **Admin Panel → Settings → Connections** et ajoutez une connexion **OpenAI-compatible** (les libellés peuvent varier selon la version).
2. Renseignez l'**API Base URL** avec l'URL de la gateway, suffixe `/v1` inclus.
3. Renseignez l'**API key** avec la valeur brute de `GATEWAY_API_KEY`, ou avec la clé brute enregistrée si `API_KEY_REGISTRY` est utilisé. Ne préfixez pas la clé par `Bearer`.
4. Enregistrez la connexion, actualisez ou récupérez la liste des modèles, puis sélectionnez **`rag-local`**. C'est l'identifiant public de la gateway ; celle-ci transmet ensuite la génération à `OLLAMA_MODEL`.
5. Pour un tenant autre que celui par défaut, configurez l'envoi de `X-Tenant-ID: votre-tenant`. Si votre version d'Open WebUI ne permet pas de définir des headers personnalisés pour cette connexion, utilisez `DEFAULT_TENANT_ID` pour cette connexion ou un autre client permettant de définir ce header.
6. Posez une question dont la réponse se trouve dans les documents ingérés. Vérifiez les citations comme `[S1]`. Si le contexte attendu n'est pas utilisé, testez la même requête avec `curl` pour distinguer un problème client d'un problème de retrieval.

### Hermes

1. Ajoutez un fournisseur/modèle qui prend en charge une **URL de base d'API personnalisée compatible OpenAI**.
2. Configurez l'URL de base avec l'URL de gateway ci-dessus, suffixe `/v1` inclus, puis utilisez la clé brute partagée ou enregistrée de la gateway (sans préfixe `Bearer `).
3. Choisissez l'identifiant de modèle **`rag-local`**. Ne configurez pas Hermes pour appeler le modèle d'embedding : les embeddings et la recherche sont réalisés par le pipeline de la gateway.
4. Si le fournisseur permet des headers personnalisés, ajoutez `X-Tenant-ID: votre-tenant` pour un tenant non défini par défaut. Avec `API_KEY_REGISTRY`, la clé choisie doit être autorisée pour ce tenant.
5. Si votre version de Hermes ou son fournisseur ne permet pas d'utiliser une URL OpenAI-compatible personnalisée, appelez `POST /v1/chat/completions` via son outil HTTP/API. Envoyez la clé dans `Authorization: Bearer ...`, le tenant dans `X-Tenant-ID` et un corps compatible OpenAI ; un champ optionnel `"pipeline"` permet de choisir un pipeline précis. Par exemple :

   ```json
   {
     "model": "rag-local",
     "messages": [{"role": "user", "content": "Que dit le guide sur les congés ?"}],
     "stream": false
   }
   ```

Conservez la clé gateway dans le gestionnaire de secrets ou l'environnement du client, jamais dans les prompts, une configuration partagée ou le dépôt Git. En streaming, les métadonnées de source sont envoyées dans un événement SSE initial avec l'extension non standard `sources` ; le client peut afficher la réponse sans présenter ces métadonnées.

Toutes les routes de compatibilité `/v1` demandent le même bearer token de la gateway. `GET /v1` décrit les routes disponibles ; `GET /v1/api/tags` permet la découverte de modèle pour les clients qui ajoutent le chemin Ollama `/api/tags` ; `GET /v1/api/ps` retourne `{"models":[]}`, car la gateway ne suit pas l'état mémoire du modèle backend ; et `GET /v1/api/version` retourne la version de l'application gateway. Le chat fonctionne par `POST /v1/chat/completions` au format OpenAI ou par `POST /v1/api/chat` au format Ollama ; les deux utilisent la même recherche filtrée par tenant et la même génération.

## 7. Configuration et limites à connaître

Les réglages se trouvent dans `.env` ; `.env.example` donne les noms et valeurs de départ. Le déploiement `infra/rag-gateway-compose.yaml` donne la priorité aux paramètres enregistrés dans `.env` afin qu'ils persistent après un redémarrage du conteneur ; les variables d'environnement Compose servent de valeurs initiales. Le chargeur web est contrôlé par `DOCUMENT_LOADER_ENABLED`, `DOCUMENT_LOADER_ROOTS` et `DOCUMENT_LOADER_MAX_ACTIVE_JOBS`. `DOCUMENT_PARSER_MODEL` et `DOCUMENT_PARSER_TIMEOUT_SECONDS` règlent le parseur Ollama. Parmi les autres paramètres importants :

| Paramètre | Rôle |
| --- | --- |
| `MONGODB_URI`, `MONGODB_DATABASE`, `MONGODB_COLLECTION` | Pipeline Atlas : connexion et emplacement des chunks dans Atlas. |
| `MONGODB_API_MODEL_ENDPOINT` | Pipeline Atlas : nom d'hôte du service API Model de MongoDB ; valeur par défaut : `ai.mongodb.com`. |
| `MONGODB_API_KEY` | Pipeline Atlas : requise pour les requêtes d'embedding ; elle sert aussi à la vérification du modèle au démarrage. |
| `ATLAS_VECTOR_INDEX` | Pipeline Atlas : nom de l'index Vector Search déjà créé dans Atlas. |
| `ATLAS_SEARCH_INDEX` | Pipeline Atlas : nom de l'index Atlas Search utilisé par la recherche hybride. |
| `MONGODB_API_KEY`, `VOYAGE_EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | Pipeline Atlas : service MongoDB AI pour les embeddings et format des vecteurs. |
| `GATEWAY_API_KEY` ou `API_KEY_REGISTRY` | Authentification partagée ou autorisations statiques clé-vers-tenant. |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_REASONING_EFFORT` | Service local, modèle et niveau de raisonnement optionnel pris en charge par le modèle. Vide, le niveau par défaut du modèle est conservé. |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | Découpage caractère des documents, par section (tous les pipelines). |
| `EMBEDDING_BATCH_SIZE` | Nombre maximal de textes par requête d'embedding (MongoDB AI ou Ollama) ; Atlas applique en plus un budget de tokens estimé. |
| `RETRIEVAL_TOP_K`, `RETRIEVAL_MIN_SCORE` | Nombre maximal de résultats et, pour Atlas, score vectoriel d'origine minimal (0..1). |
| `RETRIEVAL_RERANK_ENABLED`, `RETRIEVAL_RERANK_CANDIDATES` | Active par défaut le reranking sur les pipelines qui disposent d'un reranker, et fixe la taille du pool de candidats. |
| `RETRIEVAL_RERANK_MODEL` | Modèle de Native Reranking Atlas. Nécessite MongoDB 9.0+ et l'activation dans le projet. |
| `RETRIEVAL_HYBRID_ENABLED`, `RETRIEVAL_HYBRID_CANDIDATES` | Fusion optionnelle des classements vectoriel et par mots-clés (Atlas Search ou BM25 Qdrant), et nombre maximal de candidats par branche. |

La sélection des pipelines et le pipeline Qdrant utilisent les paramètres suivants :

| Paramètre | Rôle |
| --- | --- |
| `RAG_PIPELINES` | Objet JSON associant un identifiant de pipeline à `{"type":"atlas"\|"qdrant", ...}`. Vide, il correspond à un unique pipeline Atlas. Au plus un pipeline Atlas. Toute entrée peut définir un libellé `label`. Une entrée Qdrant peut aussi surcharger `qdrant_url`, `qdrant_collection`, `embedding_model`, `embedding_dimensions`, `embedding_query_prefix`, `embedding_document_prefix`, `retrieval_min_score` et `rerank_model` ; l'entrée Atlas utilise les paramètres `MONGODB_*`, `ATLAS_*` et `VOYAGE_*` et refuse ces champs propres à Qdrant. |
| `DEFAULT_RAG_PIPELINE` | Pipeline utilisé quand ni la requête ni le tenant n'en choisissent un ; vide, c'est le premier pipeline configuré. |
| `TENANT_PIPELINES` | Objet JSON associant un tenant à un pipeline, par exemple `{"tenant-a":"open"}`. |
| `QDRANT_URL`, `QDRANT_API_KEY` | Adresse de Qdrant (par défaut `http://localhost:6333`) et clé optionnelle. |
| `QDRANT_COLLECTION`, `QDRANT_AUTO_CREATE` | Nom de la collection (par défaut `rag_chunks`) et création automatique à la première utilisation (par défaut `true`). Utilisez une collection par pipeline Qdrant. |
| `QDRANT_RETRIEVAL_MIN_SCORE` | Score cosinus brut minimal des résultats denses (par défaut `0.4`) ; non comparable à `RETRIEVAL_MIN_SCORE`. |
| `OLLAMA_EMBEDDING_MODEL`, `OLLAMA_EMBEDDING_DIMENSIONS` | Modèle d'embedding Ollama (par défaut `bge-m3`) et taille de ses vecteurs (par défaut `1024`) ; doivent correspondre à la collection Qdrant. |
| `OLLAMA_EMBEDDING_BASE_URL` | URL d'Ollama pour les embeddings ; vide, `OLLAMA_BASE_URL` est réutilisée. |
| `OLLAMA_EMBEDDING_QUERY_PREFIX`, `OLLAMA_EMBEDDING_DOCUMENT_PREFIX` | Préfixes d'instruction optionnels pour les modèles d'embedding qui en ont besoin. |
| `QDRANT_RERANK_MODEL` | Reranker hébergé par Ollama pour les pipelines Qdrant, par exemple `dengcao/Qwen3-Reranker-0.6B:Q8_0` ; vide, le reranking est désactivé. Nécessite Ollama 0.12.11+. Atlas utilise `RETRIEVAL_RERANK_MODEL` à la place. |
| `OLLAMA_RERANK_BASE_URL` | URL d'Ollama pour le reranking ; vide, l'URL d'embedding est réutilisée. |
| `OLLAMA_RERANK_CONCURRENCY` | Nombre de paires (question, passage) évaluées en parallèle (par défaut `4`) ; à aligner sur `OLLAMA_NUM_PARALLEL` d'Ollama. |

Par exemple, pour faire tourner les deux pipelines et envoyer un tenant vers le pipeline local :

```dotenv
RAG_PIPELINES={"atlas":{"type":"atlas"},"open":{"type":"qdrant","label":"Entièrement local"}}
DEFAULT_RAG_PIPELINE=atlas
TENANT_PIPELINES={"tenant-a":"open"}
```

`API_KEY_REGISTRY` est un objet JSON dont les clés sont les empreintes SHA-256 en hexadécimal minuscule des secrets bearer bruts, et dont les valeurs sont des tableaux d'identifiants de tenant. Exemple :

```json
{
  "<sha256-hex-de-la-cle-client>": ["default", "tenant-a"],
  "<sha256-hex-d-une-autre-cle>": ["tenant-b"]
}
```

Calculez chaque clé de propriété avec `hashlib.sha256(secret_brut.encode()).hexdigest()`. Stockez uniquement l'empreinte dans le registre et transmettez le secret brut au client. Lorsque le registre n'est pas vide, les requêtes API standard utilisent uniquement les clés inscrites : chacune accède seulement aux tenants de sa liste et le tenant demandé doit correspondre. Les outils web acceptent aussi `GATEWAY_API_KEY` comme clé administrateur avec accès à tous les tenants ; les clés du registre restent limitées. Si le registre est vide, les requêtes API utilisent `GATEWAY_API_KEY`. L'éditeur d'environnement exige `GATEWAY_API_KEY` ; les clés limitées par registre ne peuvent pas administrer les paramètres.

La frontière des données dépend du pipeline. Avec le pipeline Atlas, les embeddings et le stockage sont des services cloud : le texte source et les questions partent vers le point d'accès du modèle AI MongoDB configuré, et les chunks ainsi que leurs vecteurs résident dans Atlas. Lorsque le reranking est activé, le texte des chunks candidats et la question sont également traités par le service de reranking MongoDB. Avec un pipeline Qdrant, le texte n'est envoyé qu'à vos hôtes Ollama et Qdrant, sans aucun service cloud. Vérifiez la classification des données et les règles de votre organisation avant d'utiliser des documents réels, et associez si besoin les tenants sensibles à un pipeline local avec `TENANT_PIPELINES`.

Au démarrage, la gateway journalise les modèles Ollama détectés. Si un pipeline Atlas est configuré, elle envoie aussi un ping à Atlas sans exposer les identifiants de l'URI, vérifie que l'index Vector Search configuré existe et est interrogeable, et liste les identifiants de tenant présents dans la collection ; si `MONGODB_API_KEY` est configurée, elle envoie également une petite requête d'embedding au point d'accès MongoDB AI, susceptible de compter dans l'utilisation de l'API (sinon, cette vérification est journalisée comme ignorée). Sans pipeline Atlas, ces vérifications Atlas sont ignorées. Chaque pipeline Qdrant est également vérifié (collection, modèle d'embedding, modèle de reranking). `/readyz` vérifie le pipeline par défaut : pour Atlas, sa configuration et sa connectivité ; pour Qdrant, la collection ainsi que les modèles d'embedding et de reranking Ollama doivent être disponibles.

L'application stocke des informations de provenance sur les embeddings et les chunks, mais ne sait pas encore effectuer une migration automatisée de modèle ni copier des documents d'un pipeline à un autre ; il faut les réingérer. Le script de base `ingest_folder.py` n'ignore pas les fichiers inchangés et ne synchronise pas la disparition de fichiers du dossier ; le chargeur de documents fait les deux. L'outil d'évaluation conserve le pipeline et les options de reranking et de recherche hybride, et permet de comparer des exécutions annotées ; son évaluation optionnelle de la qualité des réponses fournit des estimations, pas une vérité absolue. Les scores des pipelines Atlas et Qdrant utilisent des échelles différentes et ne doivent pas être comparés directement. La recherche hybride sur Atlas nécessite un index Atlas Search en plus de l'index Vector Search. Le reranking des pipelines Qdrant effectue un appel Ollama par candidat : un grand pool de candidats ajoute de la latence. Le filtrage ACL au niveau document n'est pas implémenté. Le seuil de score et les paramètres de chunking de chaque pipeline doivent être évalués avec des questions représentatives avant un déploiement large.

## 8. Démarrage rapide

Après avoir installé les dépendances et configuré `.env`, on peut démarrer l'API ainsi :

```bash
python -m rag_gateway
```

Le démarrage natif lit `GATEWAY_BIND_ADDRESS` et `GATEWAY_PORT` depuis `.env` ; utilisez `python -m rag_gateway` (ou `rag-gateway`) plutôt que de lancer directement l'application ASGI avec Uvicorn. Avec Docker Compose, ces valeurs configurent l'adresse et le port publiés sur l'hôte ; le conteneur écoute sur `0.0.0.0:8000`.

Avant la première recherche avec le pipeline Atlas par défaut, il faut que MongoDB Atlas soit accessible, que l'index Vector Search configuré soit à l'état `READY`, que `MONGODB_API_KEY` soit configurée et qu'Ollama serve le modèle de chat choisi. Pour les instructions d'installation par plateforme, voir le [README du projet](../README.md).

### Optionnel : un pipeline Qdrant entièrement local

Pour garder les embeddings, la recherche et le reranking sur votre propre machine, ajoutez un pipeline Qdrant. Les paramètres MongoDB deviennent inutiles si Qdrant est le seul pipeline.

1. Installez le client Qdrant optionnel :

   ```bash
   python -m pip install -e ".[qdrant]"
   ```

2. Lancez un serveur Qdrant, par exemple avec Docker :

   ```bash
   docker run -d --name qdrant -p 127.0.0.1:6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant
   ```

3. Téléchargez dans Ollama le modèle d'embedding et, en option, le modèle de reranking (le reranking nécessite Ollama 0.12.11 ou plus récent) :

   ```bash
   ollama pull bge-m3
   ollama pull dengcao/Qwen3-Reranker-0.6B:Q8_0
   ```

4. Déclarez le pipeline dans `.env` (ou dans `/tools/environment`) puis redémarrez la gateway :

   ```dotenv
   RAG_PIPELINES={"open":{"type":"qdrant","label":"Entièrement local"}}
   QDRANT_URL=http://localhost:6333
   OLLAMA_EMBEDDING_MODEL=bge-m3
   OLLAMA_EMBEDDING_DIMENSIONS=1024
   QDRANT_RERANK_MODEL=dengcao/Qwen3-Reranker-0.6B:Q8_0
   ```

   Pour conserver aussi Atlas, utilisez `{"atlas":{"type":"atlas"},"open":{"type":"qdrant"}}` et choisissez le pipeline par défaut avec `DEFAULT_RAG_PIPELINE`.

5. Ouvrez `/` et vérifiez que la bande Qdrant de l'architecture en direct est verte, puis ingérez quelques documents et testez-les dans le playground avec le pipeline `open` sélectionné. La collection est créée automatiquement à la première utilisation.

Les tests automatisés du dépôt se lancent avec :

```bash
python -m pytest -q
```