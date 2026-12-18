"""Embedders: sentence-transformers (default) and a model-free hashing fallback.

``SentenceTransformerEmbedder`` runs fully offline once the model is cached
(first use downloads it from the Hugging Face hub; set ``HF_HUB_OFFLINE=1``
afterwards). BGE-family models are trained with an instruction prefix on the
*query* side only, which :meth:`embed_query` adds.

``HashingEmbedder`` is a deterministic bag-of-features embedding (word tokens
plus character trigrams, signed feature hashing). It has no semantic
knowledge, but it is instant, dependency-free and good enough for tests,
CI and an ``--embedding hashing`` mode on machines without torch.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np

from sqlsage.core.config import SQLSageConfig
from sqlsage.core.errors import SQLSageError
from sqlsage.core.interfaces import Embedder
from sqlsage.core.logging import get_logger
from sqlsage.index.tokenize import tokenize

log = get_logger(__name__)

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


#: Loaded models shared by every embedder in the process, keyed by (model, device).
#: Models are large and read-only, and an evaluation run builds one pipeline per
#: database and ablation; without this cache each would load the model again.
_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_MODEL_LOCK = threading.Lock()


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model: str, *, device: str = "cpu", batch_size: int = 64) -> None:
        self._model_name = model
        self.device = device
        self.batch_size = batch_size
        self._model: Any = None

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> SentenceTransformerEmbedder:
        emb = config.embedding
        return cls(emb.model, device=emb.device, batch_size=emb.batch_size)

    @property
    def model_name(self) -> str:
        return self._model_name

    def _load(self) -> Any:
        if self._model is None:
            with _MODEL_LOCK:
                key = (self._model_name, self.device)
                if key not in _MODEL_CACHE:
                    _MODEL_CACHE[key] = self._load_uncached()
                self._model = _MODEL_CACHE[key]
        return self._model

    def _load_uncached(self) -> Any:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise SQLSageError(
                "sentence-transformers is not installed. Run: pip install 'sqlsage[ml]' "
                "(or set embedding.provider: hashing)"
            ) from exc
        log.info("embedding.load_model", model=self._model_name, device=self.device)
        try:
            return SentenceTransformer(self._model_name, device=self.device)
        except Exception as exc:  # hub / IO / torch errors share no common base class
            raise SQLSageError(
                f"Could not load embedding model {self._model_name!r}: {exc}. "
                "First use downloads it from the Hugging Face hub; afterwards it runs "
                "offline (HF_HUB_OFFLINE=1). If a stored Hugging Face token is expired, "
                "run `huggingface-cli logout` or set HF_HUB_DISABLE_IMPLICIT_TOKEN=1. "
                "Without network access, use embedding.provider: hashing."
            ) from exc

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load().encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vectors.astype(np.float32).tolist()

    def embed_query(self, text: str) -> list[float]:
        prefix = _BGE_QUERY_PREFIX if "bge" in self._model_name.lower() else ""
        return self.embed([prefix + text])[0]


class HashingEmbedder(Embedder):
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> HashingEmbedder:
        return cls()

    @property
    def model_name(self) -> str:
        return f"hashing-{self.dim}"

    def _features(self, text: str) -> list[str]:
        tokens = tokenize(text)
        feats = [f"w:{t}" for t in tokens]
        for t in tokens:
            padded = f"#{t}#"
            feats += [f"c:{padded[i : i + 3]}" for i in range(len(padded) - 2)]
        return feats

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat in self._features(text):
            # md5 rather than hash(): Python's hash is salted per process.
            digest = hashlib.md5(feat.encode("utf-8"), usedforsecurity=False).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[index] += sign * (1.0 if feat.startswith("w:") else 0.5)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else vec

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t).tolist() for t in texts]
