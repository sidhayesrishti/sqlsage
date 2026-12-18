"""Few-shot example bank and similarity retrieval.

Examples are chosen by *question* similarity (as in DAIL-SQL): a question
shaped like "Which X has the most Y?" is best served by an example with the
same shape, whatever its tables. So retrieval is BM25 over question tokens,
where we keep the words that carry SQL structure ("most", "each", "never",
"average", "more than") and drop only function words. The schema-oriented
stopword list used for schema linking would remove exactly those words.

Banks are YAML or JSON lists of ``{question, sql, db_id?, dialect?}``. The
built-in bank covers common patterns over a generic schema. Database-specific
banks (``generation.examples_path``) are better when available. When the bank
has examples for the current ``db_id``, only those and db-agnostic ones are
used.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from importlib import resources
from pathlib import Path

import yaml
from pydantic import ValidationError

from sqlsage.core.config import GenerationConfig
from sqlsage.core.errors import ConfigError
from sqlsage.core.types import FewShotExample
from sqlsage.index.bm25_store import BM25Scorer
from sqlsage.index.tokenize import tokenize

#: Pure function words. Unlike the schema-linking stopwords, words such as
#: "most", "each", "not", "how", "many", "than" are kept: they shape the SQL.
_FUNCTION_WORDS = frozenset(
    """
    a an the of is are was were be been to in on at for from by with and or that this these
    those it its their there what which who whom whose do does did please me us our we you
    show list give find get tell display return all
    """.split()  # noqa: SIM905 - a word block is easier to maintain than a list literal
)


def question_tokens(text: str) -> list[str]:
    return ["<num>" if t.isdigit() else t for t in tokenize(text) if t not in _FUNCTION_WORDS]


def _normalise(text: str) -> str:
    return " ".join(tokenize(text))


class ExampleStore:
    def __init__(self, examples: Sequence[FewShotExample]) -> None:
        self.examples = list(examples)
        self._scorer = BM25Scorer([question_tokens(e.question) for e in self.examples])

    def __len__(self) -> int:
        return len(self.examples)

    # -- loading ----------------------------------------------------------------

    @classmethod
    def builtin(cls) -> ExampleStore:
        text = (
            resources.files("sqlsage.generation")
            .joinpath("builtin_examples.yaml")
            .read_text(encoding="utf-8")
        )
        return cls(_parse(yaml.safe_load(text), source="built-in examples"))

    @classmethod
    def from_file(cls, path: str | Path) -> ExampleStore:
        path = Path(path).expanduser()
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"Cannot read example bank {path}: {exc}") from exc
        try:
            data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
        except (json.JSONDecodeError, yaml.YAMLError) as exc:
            raise ConfigError(f"Example bank {path} is not valid JSON/YAML: {exc}") from exc
        return cls(_parse(data, source=str(path)))

    @classmethod
    def from_config(cls, config: GenerationConfig) -> ExampleStore | None:
        if not config.few_shot or config.few_shot_k == 0:
            return None
        if config.examples_path:
            return cls.from_file(config.examples_path)
        return cls.builtin()

    # -- retrieval ----------------------------------------------------------------

    def search(
        self,
        question: str,
        k: int,
        *,
        dialect: str | None = None,
        db_id: str | None = None,
    ) -> list[FewShotExample]:
        """The ``k`` most similar examples (positive score only), best first.

        An example whose question is identical to ``question`` is never
        returned, so evaluation on a bank that contains the test question
        cannot leak the answer.
        """
        if k <= 0 or not self.examples:
            return []
        scores = self._scorer.scores(question_tokens(question))
        same_db = db_id is not None and any(e.db_id == db_id for e in self.examples)
        target = _normalise(question)
        ranked: list[tuple[float, int]] = []
        for i, example in enumerate(self.examples):
            if scores[i] <= 0:
                continue
            if dialect and example.dialect and example.dialect != dialect:
                continue
            if same_db and example.db_id not in (None, db_id):
                continue
            if _normalise(example.question) == target:
                continue
            ranked.append((-float(scores[i]), i))
        ranked.sort()
        return [self.examples[i] for _, i in ranked[:k]]


def _parse(data: object, *, source: str) -> list[FewShotExample]:
    if not isinstance(data, list):
        raise ConfigError(f"{source}: expected a list of {{question, sql}} entries")
    try:
        return [FewShotExample.model_validate(item) for item in data]
    except ValidationError as exc:
        raise ConfigError(f"{source}: invalid example entry: {exc}") from exc
