import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app import make_handler
from embeddings import HashingEmbedder
from vector_store import VectorStore


class VectorSearchApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.store = VectorStore(f"{self.temporary_directory.name}/vectors.sqlite3")
        self.addCleanup(self.store.close)
        self.embedder = HashingEmbedder()
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(self.store, self.embedder)
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_server)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def stop_server(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def request(self, path, payload=None, method=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"} if data else {},
            method=method,
        )
        try:
            with urlopen(request, timeout=3) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_document_is_persisted_searched_ranked_and_deleted(self):
        status, created = self.request(
            "/api/documents",
            {
                "title": "Solar energy",
                "content": "Solar panels turn sunlight into renewable electricity.",
            },
            "POST",
        )
        self.assertEqual(status, 201)
        self.assertEqual(created["provider"], "Offline hashing baseline")

        status, result = self.request(
            "/api/search",
            {"query": "solar panels generate electricity", "top_k": 3},
            "POST",
        )
        self.assertEqual(status, 200)
        self.assertEqual(result["results"][0]["title"], "Solar energy")
        self.assertGreaterEqual(result["results"][0]["score"], -1.0)
        self.assertLessEqual(result["results"][0]["score"], 1.0)

        status, removed = self.request(f"/api/documents/{created['id']}", method="DELETE")
        self.assertEqual((status, removed["deleted"]), (200, True))
        self.assertEqual(self.store.count(), 0)

    def test_invalid_queries_and_documents_return_actionable_errors(self):
        status, response = self.request("/api/search", {"query": "  "}, "POST")
        self.assertEqual(status, 400)
        self.assertIn("search query", response["error"])

        status, response = self.request(
            "/api/documents", {"title": "No body"}, "POST"
        )
        self.assertEqual(status, 400)
        self.assertIn("document content", response["error"])

        status, response = self.request(
            "/api/search", {"query": "test", "top_k": True}, "POST"
        )
        self.assertEqual(status, 400)
        self.assertIn("top_k", response["error"])

    def test_unknown_post_route_returns_not_found_without_a_body(self):
        status, response = self.request("/api/missing", method="POST")
        self.assertEqual(status, 404)
        self.assertEqual(response["error"], "Not found.")

    def test_health_and_document_list_expose_index_state(self):
        status, health = self.request("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["mode"], "offline")
        self.assertEqual(health["indexed_documents"], 0)

        self.request(
            "/api/documents",
            {"title": "Vector index", "content": "Stores embeddings for retrieval."},
            "POST",
        )
        status, listing = self.request("/api/documents")
        self.assertEqual(status, 200)
        self.assertEqual(listing["count"], 1)
        self.assertIn("preview", listing["documents"][0])


if __name__ == "__main__":
    unittest.main()
