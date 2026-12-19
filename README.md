# SQLSage

Ask questions about your database in plain English, fully offline. SQLSage finds the parts of
the database that matter for your question, has a local LLM write the SQL, checks the SQL, fixes
its own mistakes and runs it **read-only**, so your data can never be changed. Works with SQLite
and PostgreSQL.

**Architecture: Microkernel + Plugin.** A small core runs the pipeline, and every component
(retriever, LLM, validator, executor ...) is a plugin behind an abstract interface. You can swap
one in `config.yaml` without touching the pipeline. A single monolithic script would make every
change risky, and a full workflow engine would be overkill for a local tool.

```text
Database (SQLite / PostgreSQL)
    │
    ▼
Schema Reader (tables, columns, keys) + Value Sampler (example values, skips private columns)
    │
    ├──▶ Vector Index  (meaning-based search)
    ├──▶ BM25 Index    (keyword search)
    └──▶ Join Graph    (how tables connect via foreign keys)

User Question
    │
    ▼
Follow-up Rewriting ("and in 2010?" → full question)
    │
    ▼
Schema Linking
    ├── Vector search + keyword search, merged with RRF
    ├── Value matching ("Germany" → Customer.Country)
    └── Add the tables needed to join everything
    │
    ▼
LLM writes SQL (with similar example questions)
    │
    ▼
Check: valid SQL? read-only? tables/columns exist? EXPLAIN OK?
    │            │
    │            └── no → send the error back to the LLM and retry (max 3)
    ▼
Run read-only (timeout + row limit)
    │
    ▼
Rows + SQL + short plain-English answer
```

## Why these design choices

### Why not just send the whole database schema to the LLM?

- **Too long:** big databases have hundreds of tables, and local models have small context windows.
- **Distracting:** irrelevant tables make the model pick the wrong ones.
- **Slow:** a longer prompt means a slower answer.

So SQLSage sends only the relevant tables (**schema linking**), written as compact `CREATE TABLE`
statements with a few example values per column. If something is still missing, the
self-correction step adds it later.

### Why hybrid search instead of only vector search?

Vector search understands meaning ("sales" → the `Invoice.Total` column) but often misses exact
names and values. Keyword search (BM25) finds exact words like `InvoiceLine` or `Jazz` but
misses synonyms. SQLSage runs both and merges the rankings with **Reciprocal Rank Fusion (RRF)**:

```text
score(item) = Σ 1 / (60 + rank of the item in each search)
```

RRF uses ranks, not raw scores, so the two searches don't need to be on the same scale.

Two additions for databases:

- **Value matching:** if the question mentions a value stored in the database ("Germany"),
  the column holding it is boosted, and the model is told the exact spelling to use.
- **Join tables:** "customers who bought Jazz tracks" needs `Invoice` and `InvoiceLine` to
  connect `Customer` to `Genre`. SQLSage adds these using the foreign-key graph.

### How is the data kept safe?

The rule is simple: **SQLSage never modifies data.** Several independent layers enforce it:

1. **SQL check:** only a single `SELECT` query is allowed. `INSERT`, `UPDATE`, `DELETE`, `DROP`,
   `PRAGMA`, multiple statements and hidden writes inside a `SELECT` are all rejected.
2. **Read-only connection:** even if the check missed something, the database itself refuses
   to write (SQLite read-only mode; PostgreSQL read-only transactions).
3. **Limits:** every query has a timeout and a row limit (1000 by default).
4. **In Docker:** the app also logs in to PostgreSQL as a user that can only read.

### What happens when the LLM writes bad SQL?

Before running anything, SQLSage checks the SQL. If there is a problem, the exact error goes back
to the LLM, which tries again (up to 3 times):

- If the model used a **table or column that doesn't exist**, it gets a helpful hint ("Did you
  mean `GenreId`?"), and the missing table is added to the schema it sees.
- Common dialect mistakes (like `TOP 5` instead of `LIMIT 5`) are fixed automatically.

### Reducing wrong answers

- **Temperature 0:** the model gives its most likely answer, not a creative one.
- **Strict prompt:** use only the tables and columns shown.
- **Exact values:** the model sees how values are actually stored (`'USA'`, not `'usa'`).
- **Honest empty results:** if no rows match, SQLSage says so instead of asking the LLM to
  "explain" nothing, which could produce a made-up answer.
- **The SQL is always shown**, so you can check what was actually run.

### Conversation memory

The last 5 questions (with their SQL) are remembered. A follow-up like "and in 2010?" is rewritten
into a full question ("How many invoices were issued in 2010?") before searching, so every later
step works on a clear, standalone question.

More detail on every decision: [DECISIONS.md](DECISIONS.md).

## Installation

```bash
git clone https://github.com/sidhayesrishti/sqlsage.git && cd sqlsage
pip install -e ".[all]"

# Or with Docker (API + PostgreSQL + Ollama)
docker compose up -d --build
```

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) running locally (for the LLM)

```bash
ollama pull qwen2.5-coder:7b          # the LLM (~4.7 GB)
python examples/setup_chinook.py      # a sample music-store database to try
```

The first run downloads a small embedding model (~130 MB); after that everything works offline.

## Usage

### CLI

```bash
# Index a database (only rebuilds when the schema changes)
sqlsage index sqlite:///examples/chinook.db

# Ask one question
sqlsage query sqlite:///examples/chinook.db "Which 5 artists have the most tracks?"

# Interactive chat
sqlsage chat sqlite:///examples/chinook.db

# Check index status
sqlsage status
```

PostgreSQL works the same way: `postgresql://user:password@host:5432/dbname`.

### Chat commands

Inside `sqlsage chat`:

- `/sql`: show the SQL behind the last answer
- `/schema`: list tables (`/schema Invoice` shows one table)
- `/history`: show the conversation
- `/clear`: forget the conversation
- `/quit`: exit

### API server

```bash
sqlsage serve --port 8000
```

| Method | Path | Description |
|---|---|---|
| `POST` | `/query` | Ask a question (send `session_id` for follow-ups) |
| `POST` | `/index` | Index a database |
| `GET` | `/status` | Index status |
| `GET` | `/health` | Health check |

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"db_url": "sqlite:///examples/chinook.db", "question": "How many customers are there?"}'
```

The response includes the SQL, the rows, a short answer and a `session_id` for follow-ups.

## Configuration

All settings live in [config.yaml](config.yaml). The most useful ones:

```yaml
llm:
  provider: ollama                # or "openai_compatible"
  model: qwen2.5-coder:7b         # any Ollama model
  temperature: 0.0

embedding:
  model: BAAI/bge-small-en-v1.5   # local embedding model

retrieval:
  strategy: hybrid                # hybrid | dense | bm25 | full (whole schema)
  max_tables: 5

correction:
  max_retries: 3

execution:
  row_limit: 1000
  timeout_s: 30
```

Environment variables override the file: `SQLSAGE_<SECTION>_<KEY>`, for example:

```bash
export SQLSAGE_LLM_MODEL=llama3.1:8b
export SQLSAGE_RETRIEVAL_STRATEGY=bm25
```

## Project structure

```text
sqlsage/
├── core/          # data types, config, plugin registry, main pipeline
├── schema/        # reads tables/columns, samples example values
├── index/         # vector index, BM25 index, foreign-key graph
├── linking/       # hybrid search, RRF, value matching, join tables
├── generation/    # LLM clients, prompts, example questions
├── validation/    # SQL checks (syntax, tables/columns, EXPLAIN)
├── correction/    # retry loop with error feedback
├── execution/     # read-only SQL execution
├── memory/        # follow-up rewriting, chat history
├── evaluation/    # benchmarks and metrics
├── api/           # FastAPI server
└── cli.py         # command-line interface
```

## Evaluation

SQLSage measures itself on real benchmarks: Spider, BIRD (download them yourself; see
[Datasets](#datasets)) or your own question list.

**Metrics:**

- **Execution accuracy:** run the generated SQL and the correct SQL; do they return the same rows?
- **Valid SQL rate:** how often the final SQL runs without errors.
- **Rescue rate:** how often self-correction fixes a query that failed at first.
- **Schema linking recall / precision:** did the right tables reach the LLM, and how many
  unneeded ones came along?
- **Latency** for each pipeline step.

```bash
# Compare search strategies: no LLM needed, takes seconds
sqlsage eval --dataset custom --path examples/chinook_eval.yaml --linking-only --ablation all

# Full end-to-end test on 22 Chinook questions (needs Ollama)
sqlsage eval --dataset custom --path examples/chinook_eval.yaml

# Spider benchmark, 200 random questions, all variants
sqlsage eval --dataset spider --path data/spider --limit 200 --seed 0 --ablation all
```

`--ablation all` runs each variant with one feature switched off (no hybrid search, no
self-correction, no examples ...) to show what each part contributes. Reports are saved as JSON
and Markdown in `eval_results/`.

### Results: schema linking on Chinook

22 questions, 11-table database, `bge-small-en-v1.5` embeddings:

| Search strategy | Recall | All needed tables found | Precision | Tables sent | Tokens sent |
|---|---:|---:|---:|---:|---:|
| **Hybrid (default)** | **96.6%** | **90.9%** | 32.4% | 5.6 | 580 |
| Vector only | 95.5% | 86.4% | 32.3% | 5.6 | 546 |
| Keyword (BM25) only | 95.5% | 90.9% | 45.1% | 4.4 | 511 |
| Whole schema | 100% | 100% | 16.9% | 11 | 1080 |

Hybrid search finds nearly every needed table while sending about half the schema. Precision
is lower by design: a missing table makes the right answer impossible, while an extra one only
costs a few tokens, so SQLSage leans towards recall. With only 22 questions, one question changes
a score by about 4.5 points, so treat these numbers as a rough check. End-to-end accuracy with a
local LLM is still to be measured.

### Datasets

- **Spider:** https://yale-lily.github.io/spider (extract it, then `--path` = the folder with `dev.json`)
- **BIRD:** https://bird-bench.github.io (`--path` = the folder with `dev.json`)
- **Your own:** a YAML list of questions and correct SQL; see [examples/chinook_eval.yaml](examples/chinook_eval.yaml)

## Limitations

- Accuracy depends on the local model; a 7B model handles everyday questions but struggles with
  very complex ones.
- Self-correction fixes SQL that *fails*; it can't catch SQL that runs but answers a different question.
- SQLite and PostgreSQL only.
- PostgreSQL and Docker haven't been tested end to end yet (only with simulated components).
- The API has no login; keep it on your own machine.

## Future improvements

- [ ] Generate several SQL candidates and pick the answer most of them agree on
- [ ] A reranker model on top of hybrid search
- [ ] Value matching for columns with many distinct values
- [ ] Save chat sessions across restarts
- [ ] More databases (DuckDB, MySQL)
- [ ] Streaming answers and a web UI

## Development

```bash
pip install -e ".[all,dev]"
pytest                         # ~530 tests, no Ollama or PostgreSQL needed
ruff check . && ruff format --check .
```

Note: Content is mine, reformatted in some parts using claude sonnet 4.6, unless mentioned otherwise.

## License

MIT (see [LICENSE](LICENSE)).
