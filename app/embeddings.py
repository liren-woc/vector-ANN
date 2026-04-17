from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np


TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9_]+")


@dataclass(slots=True)
class HashingEmbedder:
    dim: int = 128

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

        norm = np.linalg.norm(vector)
        if norm > 0:
            vector /= norm
        return vector.astype(np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed_text(text) for text in texts]).astype(np.float32)
