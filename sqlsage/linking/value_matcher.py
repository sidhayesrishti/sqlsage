"""Find database values mentioned in a question.

"Which customers live in Germany?" never names a column, but ``Germany`` is a
known value of ``Customer.Country``. Matching question text against each
column's indexed value set (``known_values``: the full distinct set of
low-cardinality columns) recovers that link, and the stored spelling tells
the generator to write ``= 'Germany'`` rather than ``= 'germany'``.

Matching works on the same normalised tokens as BM25 (case, punctuation and
plural insensitive), so "AC/DC", "ac dc" and "Rock and roll" all match. A
value must appear as a contiguous token run in the question. Values that would
mostly produce noise are never matched: numbers (every "top 5" would match
an id), values shorter than ``min_chars`` and values made only of
stopwords. A match made *only* of words that also occur in table or column
names is dropped unless the value is quoted in the question. An album titled
"City" must not hijack "average total by billing city". Optionally, single long
words also match approximately (``"Brazill"`` -> ``Brazil``), scored below any
exact match.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from sqlsage.core.types import DocKind, SchemaDocument, ValueMatch
from sqlsage.index.tokenize import STOPWORDS, split_identifier, tokenize

_NUMERIC = re.compile(r"^[\d\s.,:/+%$-]*$")
_QUOTED = re.compile(
    r"[\"'\u2018\u2019\u201c\u201d`]([^\"'\u2018\u2019\u201c\u201d`]+)[\"'\u2018\u2019\u201c\u201d`]"
)
#: Longest value (in tokens) we try to match; longer ones are titles/notes.
MAX_VALUE_TOKENS = 8
#: Minimum token length for approximate matching.
FUZZY_MIN_LEN = 5
#: Score multiplier for approximate matches (always below an exact 1-token match).
FUZZY_WEIGHT = 0.75


@dataclass(frozen=True)
class _Entry:
    tokens: tuple[str, ...]
    table: str
    column: str
    value: str


def _matchable(value: str, tokens: Sequence[str], min_chars: int) -> bool:
    if not tokens or len(tokens) > MAX_VALUE_TOKENS:
        return False
    if _NUMERIC.match(value):
        return False
    if len("".join(tokens)) < min_chars:
        return False
    return not all(t in STOPWORDS for t in tokens)


class ValueMatcher:
    def __init__(
        self,
        documents: Iterable[SchemaDocument],
        *,
        min_chars: int = 3,
        fuzzy: bool = True,
        fuzzy_threshold: float = 0.88,
        max_matches: int = 20,
    ) -> None:
        self.min_chars = min_chars
        self.fuzzy = fuzzy
        self.fuzzy_threshold = fuzzy_threshold
        self.max_matches = max_matches
        self._by_first: dict[str, list[_Entry]] = {}
        self._single: dict[str, list[_Entry]] = {}  # single long-word values, for fuzzy
        self.schema_vocabulary: set[str] = set()
        count = 0
        for doc in documents:
            self.schema_vocabulary.update(tokenize(doc.table))
            if doc.kind is not DocKind.COLUMN or doc.column is None:
                continue
            self.schema_vocabulary.update(tokenize(doc.column))
            for value in doc.values:
                tokens = tuple(tokenize(value))
                if not _matchable(value, tokens, min_chars):
                    continue
                entry = _Entry(tokens, doc.table, doc.column, value)
                self._by_first.setdefault(tokens[0], []).append(entry)
                if len(tokens) == 1 and len(tokens[0]) >= FUZZY_MIN_LEN:
                    self._single.setdefault(tokens[0], []).append(entry)
                count += 1
        self.size = count

    def match(self, question: str) -> list[ValueMatch]:
        """All values mentioned in ``question``, best first.

        Score = number of matched tokens for exact matches (longer phrases are
        more specific), ``similarity * 0.75`` for approximate ones.
        """
        raw = split_identifier(question, lower=False)
        tokens = tokenize(question)
        quoted = {tuple(tokenize(q)) for q in _QUOTED.findall(question)}
        found: dict[tuple[str, str, str], ValueMatch] = {}
        covered: set[int] = set()

        for i, tok in enumerate(tokens):
            for entry in self._by_first.get(tok, ()):
                n = len(entry.tokens)
                if tuple(tokens[i : i + n]) != entry.tokens:
                    continue
                if self._is_schema_word(entry.tokens) and entry.tokens not in quoted:
                    continue
                covered.update(range(i, i + n))
                self._keep(
                    found,
                    ValueMatch(
                        table=entry.table,
                        column=entry.column,
                        value=entry.value,
                        matched_text=" ".join(raw[i : i + n]),
                        score=float(n),
                        exact=True,
                    ),
                )

        if self.fuzzy and self._single:
            for i, tok in enumerate(tokens):
                if i in covered or len(tok) < FUZZY_MIN_LEN or tok in STOPWORDS:
                    continue
                for candidate, entries in self._single.items():
                    if abs(len(candidate) - len(tok)) > 2 or candidate in self.schema_vocabulary:
                        continue
                    ratio = SequenceMatcher(None, tok, candidate).ratio()
                    if ratio < self.fuzzy_threshold:
                        continue
                    for entry in entries:
                        self._keep(
                            found,
                            ValueMatch(
                                table=entry.table,
                                column=entry.column,
                                value=entry.value,
                                matched_text=raw[i],
                                score=round(ratio * FUZZY_WEIGHT, 4),
                                exact=False,
                            ),
                        )

        ranked = sorted(found.values(), key=lambda m: (-m.score, m.table, m.column, m.value))
        return ranked[: self.max_matches]

    def _is_schema_word(self, tokens: Sequence[str]) -> bool:
        return all(t in self.schema_vocabulary for t in tokens)

    @staticmethod
    def _keep(found: dict[tuple[str, str, str], ValueMatch], match: ValueMatch) -> None:
        key = (match.table, match.column, match.value)
        if key not in found or found[key].score < match.score:
            found[key] = match
