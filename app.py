import json
import os
import re
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from embeddings import EmbeddingError, create_embedder
from vector_store import VectorStore


ROOT = Path(__file__).parent
MAX_REQUEST_BYTES = 65_536
MAX_TITLE_LENGTH = 160
MAX_CONTENT_LENGTH = 12_000
MAX_QUERY_LENGTH = 2_000
MAX_RESULTS = 10
DEMO_DOCUMENTS = [
    (
        "What are embeddings?",
        "An embedding is a list of numbers that represents the meaning or features of text. "
        "Texts with similar representations can be found using vector similarity.",
    ),
    (
        "Cosine similarity",
        "Cosine similarity compares the angle between two vectors. A score closer to one "
        "means the vectors point in a more similar direction.",
    ),
    (
        "Chunking documents",
        "Chunking splits long documents into smaller passages before embedding. Retrieval can "
        "then return the most relevant passages instead of an entire book.",
    ),
    (
        "Retrieval-augmented generation",
        "RAG searches a knowledge base for relevant passages and gives them to a language "
        "model as context before it generates an answer.",
    ),
    (
        "Vector databases",
        "A vector database stores embedding vectors alongside document metadata and retrieves "
        "nearest neighbors for a query. Larger collections often use approximate indexes.",
    ),
    (
        "Choosing an embedding model",
        "An embedding model maps text into a numeric vector space. Use the same model for "
        "documents and queries so their vectors can be compared consistently.",
    ),
]


class InputError(ValueError):
    pass


def validate_document(payload):
    if not isinstance(payload, dict):
        raise InputError("Request body must be a JSON object.")
    title = payload.get("title", "")
    content = payload.get("content", "")
    if not isinstance(title, str) or not title.strip():
        raise InputError("Add a document title.")
    if len(title) > MAX_TITLE_LENGTH:
        raise InputError(f"Title must be {MAX_TITLE_LENGTH} characters or fewer.")
    if not isinstance(content, str) or not content.strip():
        raise InputError("Add document content.")
    if len(content) > MAX_CONTENT_LENGTH:
        raise InputError(f"Content must be {MAX_CONTENT_LENGTH} characters or fewer.")
    return title.strip(), content.strip()


def validate_search(payload):
    if not isinstance(payload, dict):
        raise InputError("Request body must be a JSON object.")
    query = payload.get("query", "")
    limit = payload.get("top_k", 5)
    if not isinstance(query, str) or not query.strip():
        raise InputError("Enter a search query.")
    if len(query) > MAX_QUERY_LENGTH:
        raise InputError(f"Query must be {MAX_QUERY_LENGTH} characters or fewer.")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_RESULTS:
        raise InputError(f"top_k must be an integer between 1 and {MAX_RESULTS}.")
    return query.strip(), limit


def make_handler(store, embedder):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def read_json(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise InputError("Content-Length must be a valid integer.") from exc
            if length < 1 or length > MAX_REQUEST_BYTES:
                raise InputError(
                    f"Request body must be between 1 and {MAX_REQUEST_BYTES:,} bytes."
                )
            try:
                return json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise InputError("Request body must be valid JSON.") from exc

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/health":
                self.send_json(
                    200,
                    {
                        "mode": "offline" if embedder.space_id == "hashing-v1" else "api",
                        "provider": embedder.label,
                        "indexed_documents": store.count(embedder.space_id),
                    },
                )
                return
            if path == "/api/documents":
                documents = store.list_documents()
                self.send_json(
                    200,
                    {
                        "documents": [
                            {**document, "preview": document["content"][:220]}
                            for document in documents
                        ],
                        "count": len(documents),
                    },
                )
                return
            static_files = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                "/styles.css": ("styles.css", "text/css; charset=utf-8"),
            }
            if path in static_files:
                filename, content_type = static_files[path]
                content = (ROOT / "static" / filename).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(content)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(content)
                return
            self.send_json(404, {"error": "Not found."})

        def do_POST(self):
            path = urlparse(self.path).path
            if path not in ("/api/documents", "/api/search"):
                self.send_json(404, {"error": "Not found."})
                return
            try:
                payload = self.read_json()
                if path == "/api/documents":
                    title, content = validate_document(payload)
                    embedding = embedder.embed([f"{title}\n{content}"])[0]
                    document_id = str(uuid.uuid4())
                    store.add(document_id, title, content, embedding, embedder.space_id)
                    self.send_json(
                        201,
                        {
                            "id": document_id,
                            "title": title,
                            "provider": embedder.label,
                        },
                    )
                    return

                if path == "/api/search":
                    query, limit = validate_search(payload)
                    query_embedding = embedder.embed([query])[0]
                    matches = store.search(query_embedding, embedder.space_id, limit)
                    self.send_json(
                        200,
                        {
                            "query": query,
                            "provider": embedder.label,
                            "results": matches,
                        },
                    )
                    return

            except InputError as exc:
                self.send_json(400, {"error": str(exc)})
            except EmbeddingError as exc:
                self.send_json(502, {"error": str(exc)})
            except (IndexError, TypeError) as exc:
                self.send_json(
                    502, {"error": f"Embedding provider returned invalid data: {exc}"}
                )

        def do_DELETE(self):
            match = re.fullmatch(r"/api/documents/([^/]+)", urlparse(self.path).path)
            if not match:
                self.send_json(404, {"error": "Not found."})
                return
            document_id = unquote(match.group(1))
            if store.delete(document_id):
                self.send_json(200, {"deleted": True})
            else:
                self.send_json(404, {"error": "Document not found."})

        def log_message(self, format_string, *args):
            print(f"{self.address_string()} - {format_string % args}")

    return Handler


def seed_demo_documents(store, embedder):
    if embedder.space_id != "hashing-v1" or store.count():
        return
    vectors = embedder.embed([f"{title}\n{content}" for title, content in DEMO_DOCUMENTS])
    for (title, content), vector in zip(DEMO_DOCUMENTS, vectors):
        store.add(str(uuid.uuid4()), title, content, vector, embedder.space_id)


def main():
    embedder = create_embedder(os.environ)
    database_path = os.environ.get(
        "VECTOR_DB_PATH", str(ROOT / "data" / "vectors.sqlite3")
    )
    Path(database_path).parent.mkdir(parents=True, exist_ok=True)
    store = VectorStore(database_path)
    seed_demo_documents(store, embedder)

    host = os.environ.get("PROMPT_LAB_HOST", "127.0.0.1")
    port = int(os.environ.get("PROMPT_LAB_PORT", "8000"))
    server = ThreadingHTTPServer((host, port), make_handler(store, embedder))
    print(
        f"Embedding Search Lab running at http://{host}:{port} "
        f"({embedder.label}; {store.count(embedder.space_id)} indexed documents)"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Embedding Search Lab.")
    finally:
        server.server_close()
        store.close()


if __name__ == "__main__":
    main()
