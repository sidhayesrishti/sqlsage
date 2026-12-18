"""Benchmark loaders: Spider, BIRD and a simple custom format.

Nothing is downloaded: point ``--path`` at a local copy (see README, Evaluation).

* **Spider 1.0**: ``<root>/{dev.json | train_spider.json | test.json}`` plus
  ``<root>/database/<db_id>/<db_id>.sqlite`` (``test_database/`` for test).
* **BIRD**: ``<root>/<split>.json`` (or ``<root>/<split>/<split>.json``) plus
  ``<split>_databases/<db_id>/<db_id>.sqlite`` next to it. BIRD's ``evidence``
  (domain hints written by annotators) is appended to the question by default,
  which is the standard BIRD setting.
* **Custom**: a YAML/JSON file. Either a list of ``{question, sql, db_url |
  db_path, id?, difficulty?}``, or ``{db_url | db_path, examples: [...]}`` with
  a shared database. Relative ``db_path`` values resolve against the file's
  directory. ``examples/chinook_eval.yaml`` is a ready-made example.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from sqlsage.core.errors import ConfigError


class EvalExample(BaseModel):
    id: str
    question: str
    gold_sql: str
    db_id: str
    db_url: str
    difficulty: str | None = None
    #: The question as the user wrote it, before any evidence hint was appended.
    raw_question: str | None = None


def _sqlite_url(path: Path) -> str:
    return f"sqlite:///{path.resolve().as_posix()}"


def _read_structured(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
        return json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    except (OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read dataset file {path}: {exc}") from exc


def _db_file(databases: Path, db_id: str, dataset: str) -> Path:
    path = databases / db_id / f"{db_id}.sqlite"
    if not path.is_file():
        raise ConfigError(
            f"{dataset}: database file {path} not found. Check --path points at the dataset "
            "root and that the databases were extracted (see README, Evaluation)."
        )
    return path


SPIDER_FILES = {"dev": "dev.json", "train": "train_spider.json", "test": "test.json"}


def load_spider(root: str | Path, split: str = "dev") -> list[EvalExample]:
    root = Path(root)
    if split not in SPIDER_FILES:
        raise ConfigError(f"Spider split must be one of {sorted(SPIDER_FILES)}, got {split!r}")
    data_file = root / SPIDER_FILES[split]
    if not data_file.is_file():
        raise ConfigError(
            f"Spider: {data_file} not found. --path must be the Spider root directory "
            "(the one containing dev.json and database/)."
        )
    databases = root / ("test_database" if split == "test" else "database")
    out = []
    for i, item in enumerate(_read_structured(data_file)):
        out.append(
            EvalExample(
                id=f"spider-{split}-{i}",
                question=item["question"],
                gold_sql=item["query"],
                db_id=item["db_id"],
                db_url=_sqlite_url(_db_file(databases, item["db_id"], "Spider")),
            )
        )
    return out


def load_bird(
    root: str | Path, split: str = "dev", *, use_evidence: bool = True
) -> list[EvalExample]:
    root = Path(root)
    candidates = [root / f"{split}.json", root / split / f"{split}.json"]
    data_file = next((c for c in candidates if c.is_file()), None)
    if data_file is None:
        raise ConfigError(
            f"BIRD: none of {', '.join(str(c) for c in candidates)} exists. --path must be the "
            "BIRD directory containing dev.json (or its parent)."
        )
    databases = data_file.parent / f"{split}_databases"
    out = []
    for i, item in enumerate(_read_structured(data_file)):
        question = item["question"]
        evidence = (item.get("evidence") or "").strip()
        full_question = f"{question} (Hint: {evidence})" if use_evidence and evidence else question
        out.append(
            EvalExample(
                id=f"bird-{split}-{item.get('question_id', i)}",
                question=full_question,
                raw_question=question,
                gold_sql=item["SQL"],
                db_id=item["db_id"],
                db_url=_sqlite_url(_db_file(databases, item["db_id"], "BIRD")),
                difficulty=item.get("difficulty"),
            )
        )
    return out


def load_custom(path: str | Path) -> list[EvalExample]:
    path = Path(path)
    data = _read_structured(path)
    shared: dict[str, Any] = {}
    if isinstance(data, dict):
        shared = {k: v for k, v in data.items() if k in ("db_url", "db_path", "db_id")}
        data = data.get("examples")
    if not isinstance(data, list):
        raise ConfigError(f"{path}: expected a list of examples (or a mapping with 'examples')")

    out = []
    for i, raw in enumerate(data):
        if not isinstance(raw, dict) or "question" not in raw or "sql" not in raw:
            raise ConfigError(f"{path}: example {i} needs 'question' and 'sql'")
        item = {**shared, **raw}
        if item.get("db_url"):
            db_url = item["db_url"]
        elif item.get("db_path"):
            db_path = Path(item["db_path"])
            if not db_path.is_absolute():
                db_path = path.parent / db_path
            if not db_path.is_file():
                raise ConfigError(f"{path}: database file {db_path} not found")
            db_url = _sqlite_url(db_path)
        else:
            raise ConfigError(f"{path}: example {i} has no db_url or db_path")
        out.append(
            EvalExample(
                id=str(item.get("id", f"{path.stem}-{i}")),
                question=item["question"],
                gold_sql=item["sql"],
                db_id=str(item.get("db_id") or path.stem),
                db_url=db_url,
                difficulty=item.get("difficulty"),
            )
        )
    return out


def load_dataset(
    kind: str,
    path: str | Path,
    *,
    split: str = "dev",
    use_evidence: bool = True,
    db_ids: Iterable[str] | None = None,
) -> list[EvalExample]:
    if kind == "spider":
        examples = load_spider(path, split)
    elif kind == "bird":
        examples = load_bird(path, split, use_evidence=use_evidence)
    elif kind == "custom":
        examples = load_custom(path)
    else:
        raise ConfigError(f"Unknown dataset kind {kind!r} (spider, bird, custom)")
    if db_ids:
        wanted = set(db_ids)
        examples = [e for e in examples if e.db_id in wanted]
        if not examples:
            raise ConfigError(f"No examples for databases {sorted(wanted)}")
    return examples
