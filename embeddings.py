import hashlib
import json
import math
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


class EmbeddingError(RuntimeError):
    pass


class HashingEmbedder:
    """A deterministic, offline lexical baseline; not a pretrained language model."""

    dimensions = 384
    space_id = "hashing-v1"
    label = "Offline hashing baseline"

    def embed(self, texts):
        vectors = []
        for text in texts:
            features = []
            tokens = TOKEN_PATTERN.findall(text.casefold())
            features.extend(f"word:{token}" for token in tokens)
            for token in tokens:
                padded = f"^{token}$"
                features.extend(
                    f"char:{padded[index:index + width]}"
                    for width in (3, 4)
                    for index in range(max(0, len(padded) - width + 1))
                )

            vector = [0.0] * self.dimensions
            for feature in features:
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                index = int.from_bytes(digest[:4], "little") % self.dimensions
                sign = 1.0 if digest[4] & 1 else -1.0
                vector[index] += sign

            norm = math.sqrt(sum(value * value for value in vector))
            if norm:
                vector = [value / norm for value in vector]
            vectors.append(vector)
        return vectors


class OpenAICompatibleEmbedder:
    """Calls a provider implementing the OpenAI-compatible embeddings endpoint."""

    def __init__(self, base_url, model, api_key="", timeout=45):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.space_id = f"openai-compatible:{self.base_url}:{self.model}"
        self.label = f"API · {self.model}"
        self.dimensions = None

    def embed(self, texts):
        body = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            f"{self.base_url}/embeddings",
            data=body,
            headers=headers,
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise EmbeddingError(
                f"Embedding provider returned HTTP {exc.code}: {detail}"
            ) from exc
        except (URLError, TimeoutError) as exc:
            raise EmbeddingError(f"Could not reach the embedding provider: {exc}") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EmbeddingError("Embedding provider returned invalid JSON.") from exc

        try:
            items = sorted(payload["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in items]
        except (KeyError, IndexError, TypeError) as exc:
            raise EmbeddingError("Provider response is missing embeddings.") from exc

        if len(vectors) != len(texts):
            raise EmbeddingError("Provider returned a different number of embeddings.")
        if not vectors:
            return []

        dimension = len(vectors[0]) if isinstance(vectors[0], list) else 0
        if not dimension:
            raise EmbeddingError("Provider returned an empty embedding.")
        for vector in vectors:
            if (
                not isinstance(vector, list)
                or len(vector) != dimension
                or any(
                    not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for value in vector
                )
            ):
                raise EmbeddingError("Provider returned an invalid embedding vector.")

        if self.dimensions is not None and self.dimensions != dimension:
            raise EmbeddingError("Provider changed embedding dimensions unexpectedly.")
        self.dimensions = dimension
        return [[float(value) for value in vector] for vector in vectors]


def create_embedder(environ):
    provider = environ.get("EMBEDDING_PROVIDER", "local").strip().lower()
    if provider == "local":
        return HashingEmbedder()
    if provider == "openai-compatible":
        model = environ.get("EMBEDDING_MODEL", "text-embedding-3-small").strip()
        base_url = environ.get("EMBEDDING_BASE_URL", "https://api.openai.com/v1").strip()
        api_key = environ.get("EMBEDDING_API_KEY", "").strip()
        try:
            parts = urlsplit(base_url)
            valid_url = (
                parts.scheme in ("http", "https")
                and bool(parts.hostname)
                and parts.username is None
                and parts.password is None
                and not parts.query
                and not parts.fragment
            )
            parts.port
        except ValueError:
            valid_url = False
        if not model or not valid_url:
            raise ValueError(
                "EMBEDDING_MODEL must be set and EMBEDDING_BASE_URL must be an HTTP(S) "
                "URL without embedded credentials or query parameters."
            )
        return OpenAICompatibleEmbedder(base_url, model, api_key)
    raise ValueError("EMBEDDING_PROVIDER must be 'local' or 'openai-compatible'.")
