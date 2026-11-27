# Validation record

The project has been validated locally with Python 3.12. This record is reproducible and does not rely on a hosted model or API key.

## Automated tests

Command:

```powershell
python -m unittest discover -s tests -v
```

Expected result: 10 tests pass. Tests cover local vector normalization and determinism, remote-provider request/response parsing (mocked), malformed embeddings, safe provider configuration, database persistence across reopen, HTTP document ingestion and deletion, similarity-ranked search, invalid input and routes, and index status.

## Manual API smoke test

Start `python app.py` in offline mode. The server seeds six example notes and reports:

```json
{"mode":"offline","provider":"Offline hashing baseline","indexed_documents":6}
```

Submit a search request:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/search -Method Post `
  -ContentType 'application/json' `
  -Body '{"query":"cosine similarity between vectors","top_k":3}'
```

Expected: HTTP 200, a provider label, and up to three notes ranked by cosine similarity, including **Cosine similarity**. Add and remove notes from the UI to confirm the SQLite index changes.

## Interpretation

The checks confirm deterministic offline vectors, persistence and exact cosine ranking for a small local collection, input/error handling, and provider contract parsing. The offline hash baseline is not a pretrained semantic embedding model. The real embedding API integration is verified against a mock provider; no live provider call was made.
