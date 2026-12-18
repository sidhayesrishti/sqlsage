# SQLSage

**Ask questions about your database in plain English, fully locally.**

SQLSage is a Text-to-SQL system that runs entirely on your machine. A local LLM (via
[Ollama](https://ollama.com)) writes the SQL, local sentence-transformer embeddings find the
relevant part of the schema, and a strictly read-only executor runs the query. No data,
schema or question leaves your computer.

```text
$ sqlsage query sqlite:///examples/chinook.db "Which customers in Germany bought Jazz tracks?"
╭─ SQL ──────────────────────────────────────────────────────────────────────────────╮
│ SELECT DISTINCT c.FirstName, c.LastName                                            │
│ FROM Customer AS c                                                                 │
│ JOIN Invoice AS i ON i.CustomerId = c.CustomerId                                   │
│ JOIN InvoiceLine AS il ON il.InvoiceId = i.InvoiceId                               │
│ JOIN Track AS t ON t.TrackId = il.TrackId                                          │
│ JOIN Genre AS g ON g.GenreId = t.GenreId                                           │
│ WHERE c.Country = 'Germany' AND g.Name = 'Jazz'                                    │
╰────────────────────────────────────────────────────────────────────────────────────╯
 FirstName   LastName
 Fynn        Zimmermann
 Niklas      Schröder
Answer: Two customers in Germany bought Jazz tracks: Fynn Zimmermann and Niklas Schröder.
1 attempt · tables: Customer, Invoice, Genre, Track, InvoiceLine · 3.41s
```

*(The answer text and timing are illustrative. The SQL and rows are what this query returns
on the real Chinook database.)*

**Highlights**

- **Hybrid schema linking:** dense and BM25 retrieval fused with Reciprocal Rank Fusion, plus
  matching of database values mentioned in the question ("Germany" → `Customer.Country`), plus
  join-path completion that adds the bridge tables needed to connect what was retrieved.
- **Validated generation with self-correction:** every query is parsed, checked against the
  schema and dry-run with `EXPLAIN` before it runs. Failures go back to the model with
  actionable messages, and the schema shown to it is widened when it reaches for a table it
  was not shown.
- **Read-only by construction:** three independent layers (static SQL guard, read-only
  connection and transaction, timeouts and row caps), and a fourth (a read-only database
  role) in Docker.
- **Pluggable:** every component implements an abstract interface and is chosen by name in
  `config.yaml`. Third-party packages can register their own.
- **Measured:** an evaluation harness for Spider, BIRD and your own question sets, with
  execution accuracy, linking recall, self-correction rescue rate, per-stage latency and
  ablations.

---

## Contents

- [Architecture](#architecture)
- [Design reasoning](#design-reasoning)
- [Setup](#setup)
- [Usage](#usage)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [Results](#results)
- [Project layout](#project-layout)
- [Known limitations](#known-limitations)
- [Future work](#future-work)

---

## Architecture

SQLSage is a **microkernel with plugins**. The pipeline only talks to abstract interfaces
(`sqlsage/core/interfaces.py`). Every concrete component is registered under a name and
chosen in config, so swapping the retriever, the LLM or the validator never touches the
pipeline.

```text
                              OFFLINE: sqlsage index <db_url>
  ┌───────────────────────────────────────────────────────────────────────────────────────┐
  │  database ──► introspect ──► sample values ──► (optional) LLM descriptions            │
  │  (read-only)  tables, cols,   top-k per column,  cached per table                      │
  │               PKs, FKs        skips PII / high-cardinality                             │
  │                                   │                                                    │
  │                                   ▼                                                    │
  │              table + column documents ─┬─► vector index   (ChromaDB / numpy)           │
  │                                        ├─► BM25 index     (identifier-aware tokens)    │
  │                                        └─► FK join graph  (networkx; inferred FKs)     │
  │              manifest.json: fingerprint = hash(schema structure + index settings)      │
  │              → rebuilt only when the schema or an index setting changes                │
  └───────────────────────────────────────────────────────────────────────────────────────┘

                              ONLINE: one question
  question ─► [memory] rewrite follow-up into a standalone question ("and in 2010?")
                  │
                  ▼
           ┌─ SCHEMA LINKING ──────────────────────────────────────────────────────────┐
           │ dense top-k ──┐                                                            │
           │ BM25  top-k ──┼─► RRF fusion ─► table scores ─► top N tables               │
           │ value matches ┘ (weighted list)                     │                      │
           │                                 join-path completion (bridge tables)       │
           │                                 render compact DDL within token budget     │
           └────────────────────────────────────────────────────────────────────────────┘
                  │ schema subset                         ▲ widen(missing names)
                  ▼                                       │
           ┌─ SELF-CORRECTION LOOP (≤ 1 + max_retries attempts) ──────────────────────┐
           │ few-shot examples + history ─► LLM ─► extract SQL                          │
           │   ─► validate: parse/transpile ─► safety guard ─► schema check ─► EXPLAIN   │
           │   ─► execute (read-only, timeout, row cap)                                 │
           │ on failure: error + failed SQL fed back; unknown table/column ⇒ widen      │
           └────────────────────────────────────────────────────────────────────────────┘
                  │ rows
                  ▼
           result + final SQL + attempts + explanation (empty results flagged, not invented)
```

Components and their built-in implementations:

| Interface | Built-ins (registry names) | Config key |
|---|---|---|
| `LLMClient` | `ollama`, `openai_compatible` | `llm.provider` |
| `Embedder` | `sentence_transformers`, `hashing` | `embedding.provider` |
| `SchemaIndexer` | `default` | `components.indexer` |
| `Retriever` | `hybrid`, `dense`, `bm25` | `retrieval.strategy` (`full` = no retrieval) |
| `SchemaLinker` | `default` | `components.linker` |
| `SQLGenerator` | `llm` | `components.generator` |
| `SQLValidator` | `default` | `components.validator` |
| `QueryExecutor` | `safe` | `components.executor` |

**Writing a plugin.** Expose an entry point in the `sqlsage.plugins` group that receives the
registry:

```toml
# your package's pyproject.toml
[project.entry-points."sqlsage.plugins"]
my_plugin = "my_package:register"
```

```python
# my_package/__init__.py
from sqlsage.core.interfaces import Retriever


class KeywordRetriever(Retriever):
    def __init__(self, index):
        self.index = index

    @classmethod
    def from_config(cls, config, **deps):  # deps: index, llm, executor, db_url, ...
        return cls(deps["index"])

    def retrieve(self, question, k):
        return self.index.bm25.search(question, k)


def register(registry):
    registry.add("retriever", "keyword", KeywordRetriever)
```

Then set `retrieval.strategy: keyword`. Plugins load lazily, and a broken plugin is logged
and skipped instead of crashing the app.

---

## Design reasoning

The full list of design decisions (55 of them, each with its reasoning and the alternatives
considered) is in [DECISIONS.md](DECISIONS.md). The most important are summarised here.

### Schema linking: why hybrid, why values, why join paths

Small local models do much better with a short, relevant schema than with a 200-table dump,
but **a table missing from the prompt makes the correct query impossible**. Linking is tuned
for recall first and size second.

- **Dense retrieval** (`bge-small-en-v1.5`) handles paraphrase: "sales" finds
  `Invoice.Total`. It is weak on exact identifiers and literal values.
- **BM25** over identifier-aware tokens (`InvoiceLine`, `invoice_line` and "invoice lines"
  all become `invoice line`, with a light plural stemmer) is strong exactly where
  embeddings are weak: exact names and values. On real Chinook, "longest songs in the
  **Jazz** genre" is found by BM25 through the stored value `Jazz`, while dense misses
  `Genre.Name`. "Total **sales** per country" is the reverse.
- **Reciprocal Rank Fusion** combines the two using ranks only. BM25 scores and cosine
  similarities are not on comparable scales, and RRF needs no tuning: a document both
  retrievers rank moderately well beats one that only one of them ranks first.
- **Value matching.** At indexing time each low-cardinality column stores its full set of
  distinct values (up to 200). Questions are matched against these as normalised token
  phrases, and hits are fused as an extra, weighted RRF list. The prompt shows the stored
  spelling (`question value: 'USA'`), so the model writes `= 'USA'` instead of `= 'usa'`.
  Values made only of words from the schema's own names are ignored unless quoted: an album
  titled "City" must not capture "average total by billing city".
- **Join-path completion.** Retrieval finds the tables a question is *about*, not the tables
  needed to *connect* them. A greedy Steiner-tree heuristic over the FK graph adds bridge
  tables ("customers who bought Jazz tracks" needs `Invoice`, `InvoiceLine` and `Track`).
  Foreign keys are inferred from naming conventions when the database does not declare them.
- **A token budget, applied gently.** The subset is rendered as compact `CREATE TABLE` DDL
  with inline `REFERENCES` and sample values as comments. When over budget, the cheapest
  information goes first: sample values on columns retrieval did not link, then per-table
  column pruning starting with the least relevant table (pruned columns stay listed by
  name), and only then whole tables.
- **Widening on failure.** If the model uses a table or column that does not exist, the
  correction loop asks the linker to widen the subset with exactly those identifiers before
  retrying.

### Safety: why the executor cannot modify data

The requirement is absolute: *the executor must never modify data*. No single mechanism is
trusted with it.

1. **Static guard (sqlglot).** The query must parse to exactly one statement whose root is a
   `SELECT` or set operation. The whole tree is then walked for forbidden nodes, because
   writes can hide inside a SELECT: `WITH d AS (DELETE ... RETURNING *) SELECT ...`,
   `SELECT ... INTO`, `FOR UPDATE`, `PRAGMA`, `ATTACH`, `COPY`, `SET`. Side-effecting
   functions are rejected too (`load_extension`, `pg_read_file`, `lo_import`, `dblink`,
   `set_config`, `nextval`, ...). About 55 attack queries are in the tests.
2. **The database refuses writes anyway.**
   - **SQLite:** opened with `mode=ro`, `PRAGMA query_only=ON`, and an *authorizer callback*
     that denies every action except reads. The authorizer matters: testing showed that under
     `mode=ro` alone, `ATTACH` plus `VACUUM INTO` could still create files once `query_only`
     was turned off.
   - **PostgreSQL:** `default_transaction_read_only=on` at connect, `SET TRANSACTION READ
     ONLY` per query, and a rollback in all cases.

   Tests deliberately bypass layer 1 and check that layer 2 still blocks writes.
3. **Resource limits.** A statement timeout (Postgres `statement_timeout`; SQLite via a
   progress handler) and a row cap applied with `fetchmany`. The SQL is never rewritten with
   `LIMIT`, so what is shown is exactly what ran.
4. **In Docker,** the app also connects as a Postgres role that only has `SELECT` grants.

Indexing (introspection and value sampling) goes through the same read-only executor.

### Generation, validation and self-correction

- **Prompts.** One system message (rules plus dialect-specific tips, e.g. `strftime` on
  SQLite and `EXTRACT` on Postgres) and one user message (schema, few-shot examples,
  conversation, question, earlier failed attempts). Few-shot examples are retrieved by
  *question shape* (DAIL-SQL style), keeping words like "most", "each" and "never" that
  determine the SQL structure.
- **Extraction** handles fenced blocks, prose, `<think>` reasoning, truncated output and
  unfenced SQL.
- **Validation** stops at the first failing stage, so the model fixes the most basic problem
  first:
  1. **parse**, transpiling from another dialect if needed (`SELECT TOP 5` → `LIMIT 5`);
  2. **safety**;
  3. **scope-aware schema check** with suggestions ("Column Track.Genre does not exist. Did
     you mean GenreId?");
  4. **EXPLAIN** dry-run. If EXPLAIN fails, sqlglot's regenerated SQL is tried once, which
     fixes e.g. `ILIKE` on SQLite with no extra LLM call.
- **Correction** runs up to 3 retries with every earlier error in the prompt. It widens the
  schema on unknown names, calls out repeated queries, and stops immediately if the LLM is
  unreachable.
- **Empty results are a result, not a failure.** They are flagged, and the explanation step
  never sends an empty table to the LLM, because a model asked to "explain" nothing tends to
  invent an answer.

---

## Setup

Requirements: **Python 3.10+** and, for end-to-end answers, **[Ollama](https://ollama.com/download)**.

```bash
git clone <this repo> sqlsage && cd sqlsage
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[all]"                # ml (embeddings, Chroma), postgres, api
# or a minimal install: pip install -e .   (BM25 + hashing embedder, SQLite only)

ollama pull qwen2.5-coder:7b           # ~4.7 GB; qwen2.5-coder:3b is a lighter option
python examples/setup_chinook.py       # downloads the Chinook sample DB (offline fallback included)
```

The first `sqlsage index` downloads the embedding model (`BAAI/bge-small-en-v1.5`, about
130 MB) from the Hugging Face hub. After that everything runs offline (set
`HF_HUB_OFFLINE=1` to make sure).

> **Troubleshooting the model download.** If it fails with `401 Unauthorized`, an expired
> Hugging Face token is stored on your machine and is being sent even for this public
> model. Run `huggingface-cli logout`, or set `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`. Without
> network access at all, set `embedding.provider: hashing` (a model-free embedder; lower
> retrieval quality).

### Docker (API + PostgreSQL + Ollama)

```bash
docker compose up -d --build
curl -s localhost:8000/query -H 'content-type: application/json' \
     -d '{"question": "Which 5 artists have the most tracks?"}'
```

The stack starts Postgres and loads Chinook into it (snake_case names, read-only role for
the app), pulls the LLM into Ollama, and serves the API on `127.0.0.1:8000`. To use a smaller
model: `SQLSAGE_LLM_MODEL=qwen2.5-coder:3b docker compose up -d`. A commented block in
`docker-compose.yml` enables an NVIDIA GPU for Ollama.

---

## Usage

### CLI

```bash
sqlsage index sqlite:///examples/chinook.db                # build indexes (no-op if up to date)
sqlsage query sqlite:///examples/chinook.db "Top 5 genres by revenue"
sqlsage query <db_url> "..." --json                        # full result as JSON
sqlsage query <db_url> "..." --strategy bm25 --no-correction --row-limit 100
sqlsage chat  sqlite:///examples/chinook.db                # conversation with follow-ups
sqlsage status                                             # every indexed database
sqlsage eval  --dataset custom --path examples/chinook_eval.yaml
sqlsage serve --port 8000                                  # HTTP API
```

Database URLs are SQLAlchemy URLs: `sqlite:///path/to/file.db`, or
`postgresql://user:pass@host:5432/dbname` (driver: `psycopg`, from the `postgres` extra).

Options shared by `query` and `chat`: `--strategy`, `--model`, `--examples PATH`,
`--no-correction`, `--no-few-shot`, `--no-explain`, `--row-limit`. Global options:
`--config PATH`, `-v` / `-vv`, `--json-logs`.

In `chat`:

```text
sqlsage> How many invoices were issued in 2009?
sqlsage> and in 2010?              ← rewritten to "How many invoices were issued in 2010?"
sqlsage> /sql                      ← the SQL (and attempts) behind the last answer
sqlsage> /schema Invoice           ← one table's definition (/schema lists all tables)
sqlsage> /history   /clear   /help   /quit
```

### HTTP API

`sqlsage serve` (or Docker) exposes:

| Method | Path | Body / params | Returns |
|---|---|---|---|
| `GET` | `/health` | | `{"status": "ok", "version"}` |
| `GET` | `/status` | `?db_url=` (optional) | index status, without rebuilding |
| `POST` | `/index` | `{"db_url"?, "force"?}` | index status after (re)building |
| `POST` | `/query` | `{"question", "db_url"?, "session_id"?, "max_rows"?}` | result + `session_id` |
| `DELETE` | `/sessions/{id}` | `?db_url=` | forget a conversation |

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
     -d '{"question": "How many tracks are longer than 5 minutes?"}'
# → {"success": true, "sql": "SELECT COUNT(*) ...", "rows": [[1069]], "row_count": 1,
#    "explanation": "...", "attempts": [...], "schema_tables": [...],
#    "stage_latency_ms": {...}, "session_id": "9f1c..."}

# follow-up in the same conversation
curl -s localhost:8000/query -H 'content-type: application/json' \
     -d '{"question": "and shorter than 1 minute?", "session_id": "9f1c..."}'
```

`db_url` defaults to `database.url` from config. A question the system could not answer
returns `200` with `"success": false` and the attempts. HTTP errors mean bad input (`400`,
`422`), an unknown session (`404`) or an unreachable LLM (`502`). Interactive docs are at
`/docs`.

### Python

```python
from sqlsage.core.config import load_config
from sqlsage.core.pipeline import Pipeline
from sqlsage.memory import ConversationMemory

config = load_config()  # ./config.yaml + env overrides
with Pipeline.from_config(config, "sqlite:///examples/chinook.db") as pipeline:
    memory = ConversationMemory()
    result = pipeline.query("Which genre has the most tracks?", memory=memory)
    print(result.sql, result.rows, result.explanation)
    follow_up = pipeline.query("and the fewest?", memory=memory)
```

---

## Configuration

Settings come from, lowest to highest precedence:

1. built-in defaults;
2. `config.yaml` (or `--config` / `$SQLSAGE_CONFIG`);
3. environment variables `SQLSAGE_<SECTION>_<KEY>`;
4. CLI flags.

Unknown keys are errors, so typos never pass silently. [config.yaml](config.yaml) documents
every setting. The most useful ones:

| Key | Default | Meaning |
|---|---|---|
| `llm.provider` / `llm.model` | `ollama` / `qwen2.5-coder:7b` | `openai_compatible` works with llama.cpp server, vLLM, LM Studio, ... |
| `llm.base_url` | `http://localhost:11434` | |
| `llm.num_ctx` | `8192` | Ollama context window (Ollama's own default of 2048 truncates schema prompts) |
| `embedding.model` | `BAAI/bge-small-en-v1.5` | any sentence-transformers model; `provider: hashing` for no model |
| `index.dir` | `.sqlsage` | where indexes are stored, one directory per database |
| `index.pii_patterns` | email, phone, ssn, password, ... | columns never sampled |
| `index.describe_with_llm` | `false` | generate and cache table/column descriptions at index time |
| `retrieval.strategy` | `hybrid` | `hybrid`, `dense`, `bm25`, `full`, or a plugin retriever |
| `retrieval.max_tables` / `token_budget` | `5` / `2500` | linking size limits |
| `retrieval.value_matching` / `join_path_completion` | `true` / `true` | |
| `generation.few_shot_k` / `examples_path` | `3` / built-in bank | e.g. `examples/chinook_examples.yaml` |
| `generation.explain_results` | `true` | the plain-English answer (one extra LLM call) |
| `correction.max_retries` | `3` | |
| `execution.row_limit` / `timeout_s` | `1000` / `30` | |
| `memory.max_turns` | `5` | turns kept per conversation |
| `server.allow_request_db_url` | `true` | set `false` when the API is reachable by others |

Examples: `SQLSAGE_LLM_MODEL=llama3.1:8b`, `SQLSAGE_RETRIEVAL_STRATEGY=bm25`,
`SQLSAGE_EXECUTION_ROW_LIMIT=200`.

---

## Evaluation

The harness reports, per configuration:

- **Execution accuracy (EX).** Predicted and gold SQL are both executed. Results must match as
  row multisets (as ordered lists if the gold query has a top-level `ORDER BY`), up to column
  order, with numeric normalisation.
- **Valid SQL rate**, and the **first-try** valid rate.
- **Self-correction rescue rate:** of the questions whose first attempt failed, the share that
  ended with valid SQL (and the share that ended *correct*).
- **Schema linking recall:** the share of gold-SQL tables present in the linked subset,
  measured *before* any widening. **Coverage** is the share of questions where every gold
  table was present.
- **Per-stage latency** (mean / p50 / p95): rewrite, link, examples, generate, validate,
  widen, execute, total.

### Datasets (not downloaded for you)

| Dataset | Get it from | `--path` points at |
|---|---|---|
| Spider 1.0 | https://yale-lily.github.io/spider (the `spider.zip` download) | the extracted folder containing `dev.json` and `database/` |
| BIRD | https://bird-bench.github.io (the dev set) | the folder containing `dev.json` and `dev_databases/` (or its parent) |
| Custom | write your own YAML/JSON (see below) | the file |

A custom set is a list of question/SQL pairs for any database:

```yaml
db_path: chinook.db           # relative to this file, or use db_url: postgresql://...
examples:
  - id: q1
    difficulty: easy          # optional; EX is broken down by difficulty
    question: How many customers are there?
    sql: SELECT COUNT(*) FROM Customer
```

[examples/chinook_eval.yaml](examples/chinook_eval.yaml) is a ready-made set of 22 questions
for Chinook.

### Running

```bash
# Linking only: no LLM needed, takes seconds. Compares retrieval strategies.
sqlsage eval --dataset custom --path examples/chinook_eval.yaml --linking-only --ablation all

# End to end on Chinook (needs Ollama)
sqlsage eval --dataset custom --path examples/chinook_eval.yaml

# Spider dev, 200 random questions, every ablation
sqlsage eval --dataset spider --path data/spider --limit 200 --seed 0 --ablation all

# BIRD dev (evidence hints are appended to questions; --no-evidence disables that)
sqlsage eval --dataset bird --path data/bird --limit 300 --seed 0
```

Ablations each change exactly one thing relative to `full`:

| Ablation | Change |
|---|---|
| `full` | the configured system |
| `full_schema` | no retrieval: whole schema in the prompt |
| `dense`, `bm25` | a single retriever instead of hybrid |
| `no_value_matching` | no value-match list |
| `no_correction` | single attempt, no retries or widening |
| `no_few_shot` | no retrieved examples |

Each run writes `eval_results/<dataset>-<timestamp>/` containing `report.json` (all metrics),
`report.md` (tables, latency, sample failures) and `records-<ablation>.jsonl` (one record per
question, for error analysis). During evaluation, explanations and conversation memory are
off and the row limit is raised to 100,000. Gold queries that fail are excluded from EX, not
counted as model errors.

---

## Results

### Schema linking on Chinook (measured)

`sqlsage eval --dataset custom --path examples/chinook_eval.yaml --linking-only --ablation all`
with `bge-small-en-v1.5`, on the 22 questions in `examples/chinook_eval.yaml` (11-table
schema):

| Strategy | Table recall | Coverage (all gold tables present) | Avg tables shown | Avg schema tokens |
|---|---:|---:|---:|---:|
| **hybrid (full)** | **96.6%** | **90.9%** | 5.55 | 580 |
| dense only | 95.5% | 86.4% | 5.55 | 546 |
| BM25 only | 95.5% | 90.9% | 4.36 | 511 |
| hybrid, no value matching | 96.6% | 90.9% | 5.55 | 577 |
| full schema (no retrieval) | 100% | 100% | 11 | 1080 |

On a schema this small, hybrid linking keeps nearly all needed tables while showing about
half the schema. The gap between the strategies is expected to widen on large schemas, where
the full schema no longer fits in a local model's context. With 22 questions, one question
is 4.5 points, so treat these as a sanity check, not a benchmark.

### End-to-end accuracy

To be filled in by running the commands in [Evaluation](#evaluation) with a local model. The
harness produces this table directly (`report.md`, "Summary"):

| Dataset | Model | Ablation | EX | Valid SQL | Rescue rate | Linking recall | p50 latency |
|---|---|---|---:|---:|---:|---:|---:|
| Chinook (22) | qwen2.5-coder:7b | full | — | — | — | — | — |
| Chinook (22) | qwen2.5-coder:7b | no_correction | — | — | — | — | — |
| Spider dev (200) | qwen2.5-coder:7b | full | — | — | — | — | — |
| Spider dev (200) | qwen2.5-coder:7b | full_schema | — | — | — | — | — |
| BIRD dev (300) | qwen2.5-coder:7b | full | — | — | — | — | — |

---

## Project layout

```text
sqlsage/
  core/          config, typed models (pydantic), interfaces (ABCs), registry, logging, pipeline
  schema/        introspection, value sampling (PII-aware), LLM descriptions
  index/         tokenizer, documents, BM25, vector stores, embedders, FK graph, indexer
  linking/       retrievers, RRF fusion, value matcher, join paths, DDL renderer, linker
  generation/    LLM clients, prompts, few-shot bank, SQL extraction, explanations
  validation/    parse/transpile, scope-aware schema check, EXPLAIN validator
  correction/    self-correction loop
  execution/     read-only guard, database backends, safe executor
  memory/        follow-up rewriting, conversation memory, session store
  evaluation/    dataset loaders, metrics, runner/ablations, reports
  api/           FastAPI app
  cli.py, ui.py  Click CLI and Rich rendering
examples/        Chinook setup, few-shot bank, evaluation set, SQLite → Postgres seeder
tests/           pytest suite (no Ollama, Postgres or network needed)
docker/          Postgres init (read-only role)
DECISIONS.md     every design decision, with reasoning
```

### Development

```bash
pip install -e ".[all,dev]"
pytest                     # ~530 tests; Ollama is mocked, Postgres-specific code uses fakes
ruff check . && ruff format --check .
SQLSAGE_TEST_PG_URL=postgresql://user:pass@localhost/db pytest -m postgres   # real Postgres
```

---

## Known limitations

- **Accuracy is bounded by the local model.** A 7B coder model handles typical analytics
  questions but struggles with deeply nested logic, ambiguous questions and domain
  conventions it cannot see in the schema. Self-correction fixes *invalid* SQL; it cannot
  detect SQL that runs but answers a different question.
- **EX is not the Spider test-suite metric.** Queries are compared on the original database
  only, not on perturbed copies, so a query that is right by coincidence counts as correct.
- **Value matching covers low-cardinality columns only** (≤ 200 distinct values by
  default). It also ignores values made only of stopwords (the band "The Who") and values
  shorter than 3 characters.
- **Token counts are estimates** (characters / 3.5); no tokenizer is assumed for an arbitrary
  local model.
- **Databases:** SQLite and PostgreSQL only. MySQL, SQL Server and others are rejected rather
  than run without verified read-only guarantees.
- **PostgreSQL and Docker are not yet verified end to end.** The Postgres-specific code
  (read-only session setup, timeout mapping, URL handling) is unit-tested with fakes, and a
  real-server integration test runs when `SQLSAGE_TEST_PG_URL` is set. The Docker images have
  not yet been built and run.
- **Conversation memory is in-process.** API sessions are lost on restart and are not shared
  between workers.
- **The API has no authentication.** Run it on localhost or behind an authenticating proxy,
  and set `server.allow_request_db_url: false` if others can reach it.

## Future work

- Candidate generation with self-consistency: sample several queries and vote by execution
  result.
- Column-level linking metrics, plus a learned reranker on top of RRF.
- Value matching for high-cardinality columns via a trigram or LSH index of distinct values.
- Persistent session storage (SQLite or Redis) for multi-worker API deployments.
- More dialects (DuckDB, MySQL) once their read-only guarantees are verified, then running
  the Spider test-suite evaluation.
- Streaming responses (show the SQL while the query runs) and query-result caching.
- Learned few-shot banks: store successful question/SQL pairs per database (with user
  confirmation) and retrieve them as examples.

---

Note: Content is mine, reformatted in some parts using claude sonnet 4.6, unless mentioned otherwise.
