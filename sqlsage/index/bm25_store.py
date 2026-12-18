"""Lexical index: Okapi BM25 over identifier-aware tokens.

Implemented directly (about 60 lines) rather than via ``rank_bm25`` so that
tokenisation, persistence and scoring are explicit and dependency-free. A
schema has at most a few thousand documents, so a dense postings scan with
numpy is more than fast enough.

Why BM25 at all, next to embeddings? Small embedding models are weak at exact
identifiers and literal values ("TrackId", "Germany", "AC/DC"); BM25 is
strong exactly there, and weak at paraphrase, where embeddings shine. Fusing
the two (see ``linking/fusion.py``) gets both.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from sqlsage.core.interfaces import SearchIndex
from sqlsage.core.types import SchemaDocument, ScoredDocument
from sqlsage.index.tokenize import query_tokens, tokenize

DocTokenizer = Callable[[SchemaDocument], list[str]]


def _default_doc_tokens(doc: SchemaDocument) -> list[str]:
    return tokenize(doc.text)


class BM25Scorer:
    """Okapi BM25 over pre-tokenised documents (shared by schema and example search)."""

    def __init__(
        self, corpus: Sequence[Sequence[str]], *, k1: float = 1.5, b: float = 0.75
    ) -> None:
        self.k1 = k1
        self.b = b
        self._tf = [Counter(t) for t in corpus]
        n = len(self._tf)
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        # BM25+ style non-negative idf (the "+1" inside the log).
        self._idf = {term: math.log((n - f + 0.5) / (f + 0.5) + 1.0) for term, f in df.items()}
        self._lengths = np.array([len(t) for t in corpus], dtype=float)
        self._avgdl = float(self._lengths.mean()) if n else 0.0

    def __len__(self) -> int:
        return len(self._tf)

    def scores(self, tokens: Sequence[str]) -> np.ndarray:
        result = np.zeros(len(self._tf))
        if not self._tf:
            return result
        norm = self.k1 * (1 - self.b + self.b * self._lengths / (self._avgdl or 1.0))
        for term in set(tokens):
            idf = self._idf.get(term)
            if idf is None:
                continue
            tf = np.array([d.get(term, 0) for d in self._tf], dtype=float)
            result += idf * tf * (self.k1 + 1) / (tf + norm)
        return result


class BM25Store(SearchIndex):
    FILE_NAME = "bm25.json"

    def __init__(
        self, *, k1: float = 1.5, b: float = 0.75, doc_tokenizer: DocTokenizer | None = None
    ) -> None:
        self.k1 = k1
        self._doc_tokenizer = doc_tokenizer or _default_doc_tokens
        self.b = b
        self._docs: list[SchemaDocument] = []
        self._tokens: list[list[str]] = []
        self._scorer = BM25Scorer([], k1=k1, b=b)

    def __len__(self) -> int:
        return len(self._docs)

    @property
    def documents(self) -> list[SchemaDocument]:
        return list(self._docs)

    def build(self, docs: Sequence[SchemaDocument]) -> None:
        self._docs = list(docs)
        self._tokens = [self._doc_tokenizer(d) for d in self._docs]
        self._prepare()

    def _prepare(self) -> None:
        self._scorer = BM25Scorer(self._tokens, k1=self.k1, b=self.b)

    def scores(self, tokens: Sequence[str]) -> np.ndarray:
        return self._scorer.scores(tokens)

    def search(self, query: str, k: int) -> list[ScoredDocument]:
        tokens = query_tokens(query)
        if not tokens or not self._docs:
            return []
        scores = self.scores(tokens)
        order = np.argsort(-scores, kind="stable")[:k]
        return [
            ScoredDocument(doc=self._docs[i], score=float(scores[i]), source="bm25")
            for i in order
            if scores[i] > 0
        ]

    # -- persistence ------------------------------------------------------

    def save(self, directory: Path) -> Path:
        path = directory / self.FILE_NAME
        payload = {
            "k1": self.k1,
            "b": self.b,
            "docs": [d.model_dump(mode="json") for d in self._docs],
            "tokens": self._tokens,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: Path) -> BM25Store:
        payload = json.loads((directory / cls.FILE_NAME).read_text(encoding="utf-8"))
        store = cls(k1=payload["k1"], b=payload["b"])
        store._docs = [SchemaDocument.model_validate(d) for d in payload["docs"]]
        store._tokens = payload["tokens"]
        store._prepare()
        return store
