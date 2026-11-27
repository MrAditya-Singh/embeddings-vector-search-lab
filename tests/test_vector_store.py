import tempfile
import unittest
from pathlib import Path

from embeddings import HashingEmbedder
from vector_store import VectorStore


class VectorStoreTests(unittest.TestCase):
    def test_documents_and_embeddings_survive_database_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "vectors.sqlite3"
            embedder = HashingEmbedder()
            vector = embedder.embed(["persistent vector storage"])[0]
            store = VectorStore(database)
            store.add(
                "document-1",
                "Persistence",
                "Vector rows remain available after restart.",
                vector,
                embedder.space_id,
            )
            store.close()

            reopened = VectorStore(database)
            try:
                self.assertEqual(reopened.count(embedder.space_id), 1)
                result = reopened.search(vector, embedder.space_id, 1)
                self.assertEqual(result[0]["title"], "Persistence")
                self.assertAlmostEqual(result[0]["score"], 1.0)
            finally:
                reopened.close()


if __name__ == "__main__":
    unittest.main()
