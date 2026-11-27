import json
import unittest
from unittest.mock import Mock, patch

from embeddings import EmbeddingError, HashingEmbedder, OpenAICompatibleEmbedder, create_embedder


class EmbeddingTests(unittest.TestCase):
    def test_hashing_embeddings_are_deterministic_and_normalized(self):
        embedder = HashingEmbedder()
        first, second = embedder.embed(["solar power", "solar power"])
        self.assertEqual(first, second)
        self.assertEqual(len(first), embedder.dimensions)
        self.assertAlmostEqual(sum(value * value for value in first), 1.0)
        self.assertEqual(embedder.embed([""])[0], [0.0] * embedder.dimensions)

    def test_openai_compatible_provider_sends_text_and_returns_vectors(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = json.dumps(
            {
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            }
        ).encode()
        with patch("embeddings.urlopen", return_value=response) as urlopen:
            embedder = OpenAICompatibleEmbedder(
                "https://provider.test/v1", "test-model", "test-key"
            )
            vectors = embedder.embed(["first", "second"])

        self.assertEqual(vectors, [[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(embedder.dimensions, 2)
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://provider.test/v1/embeddings")
        self.assertEqual(request.headers["Authorization"], "Bearer test-key")
        self.assertEqual(json.loads(request.data)["input"], ["first", "second"])

    def test_openai_compatible_provider_rejects_malformed_vectors(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = json.dumps(
            {"data": [{"index": 0, "embedding": [1.0, float("inf")]}]}
        ).encode()
        with patch("embeddings.urlopen", return_value=response):
            with self.assertRaisesRegex(EmbeddingError, "invalid embedding vector"):
                OpenAICompatibleEmbedder("https://provider.test/v1", "model").embed(["text"])

    def test_provider_configuration_rejects_unknown_mode(self):
        with self.assertRaisesRegex(ValueError, "EMBEDDING_PROVIDER"):
            create_embedder({"EMBEDDING_PROVIDER": "unknown"})

    def test_provider_configuration_rejects_credentials_in_base_url(self):
        with self.assertRaisesRegex(ValueError, "without embedded credentials"):
            create_embedder(
                {
                    "EMBEDDING_PROVIDER": "openai-compatible",
                    "EMBEDDING_BASE_URL": "https://user:secret@provider.test/v1",
                }
            )


if __name__ == "__main__":
    unittest.main()
