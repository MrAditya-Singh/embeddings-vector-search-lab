# Embedding Search Lab

**A small, interactive Generative AI project for learning text embeddings, vector persistence, and nearest-neighbor retrieval.**

[Open the public repository](https://github.com/MrAditya-Singh/embeddings-vector-search-lab)

## What it does

Add a note or search question, embed the text, persist its vector and metadata in SQLite, and rank matching notes by cosine similarity. The browser shows the ranked passages and similarity scores; it does not pretend that retrieval itself generates or verifies an answer.

### Scope and acceptance checklist

- [x] **Problem:** make embedding-based retrieval tangible without requiring a hosted database.
- [x] **Target user:** learners exploring embeddings, similarity search, and the retrieval step in RAG.
- [x] Add, list, search, and remove notes through a responsive web interface.
- [x] Persist document vectors and metadata in a local SQLite index.
- [x] Run offline with a clearly named hashing baseline and preloaded learning notes.
- [x] Optionally call an OpenAI-compatible embeddings API; keep API credentials on the server.
- [x] Validate inputs, bound result counts, and report provider errors rather than silently switching providers.
- [x] Cover embedding, API, validation, ranking, and deletion behavior with automated tests.
- [x] Document setup, architecture, validation, privacy, and known limitations.

## Run locally

Requires Python 3.10+ and uses only the Python standard library. No API key, package install, hosted vector database, or network access is needed for the offline mode.

```powershell
git clone https://github.com/MrAditya-Singh/embeddings-vector-search-lab.git
cd embeddings-vector-search-lab
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The first launch seeds six educational notes into `data/vectors.sqlite3`. The local index persists across restarts. To use another port or database file:

```powershell
$env:PROMPT_LAB_PORT = "8010"
$env:VECTOR_DB_PATH = "C:\path\to\vectors.sqlite3"
python app.py
```

### Use a real embedding model (optional)

Set an OpenAI-compatible provider before starting the server. Provider calls send document text when indexing and search queries at search time. This sends that text to the configured service; do not use confidential content unless your provider and policies allow it.

```powershell
$env:EMBEDDING_PROVIDER = "openai-compatible"
$env:EMBEDDING_MODEL = "text-embedding-3-small"
$env:EMBEDDING_API_KEY = "your-api-key"
# Optional; defaults to https://api.openai.com/v1
$env:EMBEDDING_BASE_URL = "https://api.openai.com/v1"
python app.py
```

The adapter calls `POST {EMBEDDING_BASE_URL}/embeddings`. A provider must accept the OpenAI-compatible `{ "model": "...", "input": [...] }` request and return indexed vectors in `data`. The key stays in the server process, never in the browser or API response. Configure a compatible endpoint only if it implements this contract. The first run with this provider starts with an empty index; add notes while the provider is configured.

### Run tests

```powershell
python -m unittest discover -s tests -v
```

## Example workflow

1. Start in offline mode and search **“How can AI find useful passages in my knowledge base?”**
2. Inspect the result titles, passage text, and cosine-similarity scores.
3. Add a note titled **“Grounding answers with RAG”** with content such as *“Retrieval-augmented generation searches for relevant passages and provides them to a language model as context before generation.”*
4. Search **“Give a model relevant context before it answers.”** The baseline can find overlapping terms and character patterns; for genuine semantic similarity across different wording, configure a pretrained embedding API.
5. Remove the note and confirm it disappears from the collection and search results.

## Architecture

```text
Browser
  ├─ POST /api/documents ──> embedding provider ──> SQLite document + vector
  ├─ POST /api/search ─────> query embedding ──> cosine ranking ──> top-k passages
  └─ GET /api/documents ─────────────────────────> document metadata
```

- `embeddings.py` exposes an offline deterministic baseline and an optional OpenAI-compatible provider.
- `vector_store.py` stores text, metadata, model-space identifier, and embedding as SQLite rows. Search scans vectors in the selected embedding space and ranks exact cosine similarity.
- `app.py` provides a standard-library HTTP API and serves the static UI.
- `static/` contains the responsive browser interface; `tests/` exercises the embedding and API workflows.

## Validation evidence

Reproducible checks run locally on Python 3.12:

```text
python -m unittest discover -s tests -v
Ran 10 tests
OK
```

The test suite checks deterministic normalized offline vectors; OpenAI-compatible request formatting, response ordering, and malformed-vector rejection; configuration validation; persistence across database reopen; add → search → delete through HTTP; similarity-score bounds; invalid input and route handling; and index-health/document-list output. It uses a local mock provider and makes no live API call.

Manual HTTP smoke test in offline mode:

```text
GET /api/health
200 {"mode":"offline","provider":"Offline hashing baseline","indexed_documents":6}

POST /api/search {"query":"cosine similarity between vectors","top_k":3}
200 {"query":"cosine similarity between vectors","provider":"Offline hashing baseline",
     "results":[{"title":"Cosine similarity","score":0.7353,...}]}
```

For the seeded sample and exact query shown, the next matches are **What are embeddings?** (0.2616) and **Vector databases** (0.2561). These rounded cosine scores are reproducible in offline mode. The offline provider is deliberately identified as a **baseline**, not represented as a pretrained semantic model.

## Design choices and limitations

- **SQLite rather than an external vector service:** a portable, dependency-free project that makes the persistence and retrieval path easy to inspect. The current exact scan is appropriate for a small learning corpus; large collections need an ANN index or managed vector database.
- **Provider boundary:** use the same configured embedding space for documents and queries. Switching providers/models does not re-embed prior rows; old rows are retained but are not included in searches from a different space. Index the desired notes with the selected provider.
- **Honest offline behavior:** the built-in feature-hashing baseline captures lexical and character n-gram overlap, not the semantic understanding of a trained model. It is for local demonstration and deterministic tests. Use an actual embedding endpoint for semantic retrieval.
- **Retrieval is not generation:** the project returns passages only. It has no LLM answer-generation stage, reranker, citations, or factuality guarantee.
- **Similarity is not confidence:** cosine similarity is a ranking signal, not a probability that a passage is relevant or correct.
- **Small documents only:** each note is a single passage. There is no automatic parsing, chunking, deduplication, authentication, or multi-user access control.
- **API costs and privacy:** hosted embeddings may incur provider charges and receive the submitted text. API usage is opt-in and credentials are only read by the backend.

## Submission

**Project / Repository URL:** <https://github.com/MrAditya-Singh/embeddings-vector-search-lab>
