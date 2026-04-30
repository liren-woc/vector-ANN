from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9_]+")


class Embedder(Protocol):
    dim: int
    backend_name: str

    def fit_texts(self, texts: list[str]) -> None: ...

    def embed_text(self, text: str) -> np.ndarray: ...

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


@dataclass(slots=True)
class HashingEmbedder:
    dim: int = 128
    backend_name: str = "hashing"

    def fit_texts(self, texts: list[str]) -> None:
        return None

    def embed_text(self, text: str) -> np.ndarray:
        tokens = TOKEN_PATTERN.findall(text.lower())
        if not tokens:
            return np.zeros(self.dim, dtype=np.float32)

        vector = np.zeros(self.dim, dtype=np.float32)
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            seed = int.from_bytes(digest[:8], "little", signed=False)
            rng = np.random.default_rng(seed)
            token_vector = rng.standard_normal(self.dim, dtype=np.float32)
            vector += token_vector

        return _normalize(vector)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed_text(text) for text in texts]).astype(np.float32)


@dataclass(slots=True)
class FastEmbedProjector:
    dim: int = 128
    model_name: str = "BAAI/bge-small-en-v1.5"
    cache_dir: str | None = None
    backend_name: str = "fastembed"
    _model: object = field(init=False, repr=False)
    _projection: np.ndarray | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=self.model_name, cache_dir=self.cache_dir)
        self._projection = None

    def fit_texts(self, texts: list[str]) -> None:
        return None

    def _get_projection(self, source_dim: int) -> np.ndarray:
        if self._projection is None:
            digest = hashlib.sha256(f"{self.model_name}:{self.dim}".encode("utf-8")).digest()
            seed = int.from_bytes(digest[:8], "little", signed=False)
            rng = np.random.default_rng(seed)
            matrix = rng.standard_normal((source_dim, self.dim), dtype=np.float32)
            matrix /= np.sqrt(source_dim, dtype=np.float32)
            self._projection = matrix.astype(np.float32)
        return self._projection

    def _project(self, vector: np.ndarray) -> np.ndarray:
        if vector.shape[0] == self.dim:
            return _normalize(vector)
        projection = self._get_projection(int(vector.shape[0]))
        return _normalize(vector @ projection)

    def embed_text(self, text: str) -> np.ndarray:
        vectors = list(self._model.embed([text]))
        if not vectors:
            return np.zeros(self.dim, dtype=np.float32)
        vector = np.asarray(vectors[0], dtype=np.float32)
        return self._project(vector)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors = [np.asarray(item, dtype=np.float32) for item in self._model.embed(texts)]
        if not vectors:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._project(vector) for vector in vectors]).astype(np.float32)


@dataclass(slots=True)
class LocalSentenceTransformerEmbedder:
    dim: int = 128
    model_path: str = ""
    backend_name: str = "local_sentence_transformer"
    _model: object = field(init=False, repr=False)
    _projection: np.ndarray | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_path, device="cpu", local_files_only=True)

    def fit_texts(self, texts: list[str]) -> None:
        return None

    def _get_projection(self, source_dim: int) -> np.ndarray:
        if self._projection is None:
            digest = hashlib.sha256(f"{self.model_path}:{self.dim}".encode("utf-8")).digest()
            seed = int.from_bytes(digest[:8], "little", signed=False)
            rng = np.random.default_rng(seed)
            matrix = rng.standard_normal((source_dim, self.dim), dtype=np.float32)
            matrix /= np.sqrt(source_dim, dtype=np.float32)
            self._projection = matrix.astype(np.float32)
        return self._projection

    def _project(self, vector: np.ndarray) -> np.ndarray:
        if vector.shape[0] == self.dim:
            return _normalize(vector)
        projection = self._get_projection(int(vector.shape[0]))
        return _normalize(vector @ projection)

    def embed_text(self, text: str) -> np.ndarray:
        vector = np.asarray(self._model.encode([text], normalize_embeddings=True)[0], dtype=np.float32)
        return self._project(vector)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)
        return np.vstack([self._project(vector) for vector in vectors]).astype(np.float32)


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return vector.astype(np.float32)


@dataclass(slots=True)
class TfidfSvdEmbedder:
    dim: int = 128
    backend_name: str = "tfidf_svd"
    max_features: int = 20000
    _vectorizer: object = field(init=False, repr=False)
    _svd_cls: object = field(init=False, repr=False)
    _svd: object | None = field(init=False, default=None, repr=False)
    _fitted: bool = field(init=False, default=False, repr=False)

    def __post_init__(self) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=self.max_features,
        )
        self._svd_cls = TruncatedSVD
        self._svd = None
        self._fitted = False

    def fit_texts(self, texts: list[str]) -> None:
        if not texts:
            self._fitted = False
            self._svd = None
            return

        matrix = self._vectorizer.fit_transform(texts)
        source_dim = int(matrix.shape[1])
        if source_dim == 0:
            self._fitted = False
            self._svd = None
            return
        target_dim = max(2, min(self.dim, source_dim - 1 if source_dim > 1 else 1))
        self._svd = self._svd_cls(n_components=target_dim, random_state=42)
        self._svd.fit(matrix)
        self._fitted = True

    def _transform(self, texts: list[str]) -> np.ndarray:
        if not self._fitted or self._svd is None:
            self.fit_texts(texts)
        if not self._fitted or self._svd is None:
            return np.zeros((len(texts), self.dim), dtype=np.float32)

        matrix = self._vectorizer.transform(texts)
        reduced = self._svd.transform(matrix).astype(np.float32)
        if reduced.shape[1] < self.dim:
            padded = np.zeros((reduced.shape[0], self.dim), dtype=np.float32)
            padded[:, : reduced.shape[1]] = reduced
            reduced = padded
        return np.vstack([_normalize(row) for row in reduced]).astype(np.float32)

    def embed_text(self, text: str) -> np.ndarray:
        return self._transform([text])[0]

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return self._transform(texts)


def build_embedder(
    dim: int,
    preferred_backend: str = "fastembed",
    model_name: str = "BAAI/bge-small-en-v1.5",
    cache_dir: str | None = None,
) -> Embedder:
    if preferred_backend == "local_sentence_transformer":
        return LocalSentenceTransformerEmbedder(dim=dim, model_path=model_name)
    if preferred_backend == "fastembed":
        try:
            return FastEmbedProjector(dim=dim, model_name=model_name, cache_dir=cache_dir)
        except Exception:
            return TfidfSvdEmbedder(dim=dim)
    if preferred_backend == "tfidf_svd":
        return TfidfSvdEmbedder(dim=dim)
    return HashingEmbedder(dim=dim)
