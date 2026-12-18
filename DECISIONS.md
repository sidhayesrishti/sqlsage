# Design decisions

This file records decisions the specification left open, with the reasoning behind each.
Entries are grouped by build phase.

## Phase 1: Foundation

### D1. Core dependencies stay light; ML, driver and server dependencies are extras
`pip install sqlsage` pulls only pydantic, SQLAlchemy, sqlglot, click/rich, httpx, networkx and
numpy. `sentence-transformers` + `chromadb` (`[ml]`), `psycopg` (`[postgres]`) and
`fastapi`/`uvicorn` (`[api]`) are optional extras, and `[all]` installs everything.
**Why:** the test suite and the core logic must run without torch, Ollama or Postgres. It also
keeps CI fast and the Docker image layers cacheable.

### D2. Lazy plugin registry with entry-point discovery
Built-in components are registered as `"module:Class"` strings and imported on first use.
Third-party packages can add components through the `sqlsage.plugins` entry-point group. A
plugin that fails to load is logged and skipped; it does not crash the app.
**Why:** selecting `retrieval.strategy: bm25` should never import torch, and a plugin system
that needs core edits to register something is not really a plugin system.

### D3. Components are built through `from_config(config, **deps)`
Every component gets the whole config plus named runtime dependencies (`db_url`, `llm`, ...)
and reads only what it needs. **Why:** one uniform factory signature lets the pipeline build
any component without knowing its constructor, which is what makes config-only swapping work.

### D4. Config precedence: defaults < YAML < env < explicit overrides, with unknown keys rejected
`SQLSAGE_<SECTION>_<KEY>` is matched against known section names (none of which contain `_`),
so `SQLSAGE_EXECUTION_ROW_LIMIT` maps to `execution.row_limit`. Variables whose second part is
not a section (`SQLSAGE_CONFIG`, `SQLSAGE_TEST_PG_URL`) are ignored. An unknown key inside a
known section is an **error**, not something to skip silently. Env values are passed to pydantic
as strings for scalar coercion (so `SQLSAGE_LLM_API_KEY=12345` stays a string), and use YAML
syntax only for lists and maps.
**Why:** a mistyped safety setting (`row_limt`) that is quietly ignored is worse than a crash.

### D5. LLM and embedder are selected in their own sections, other components under `components:`
`llm.provider` and `embedding.provider` choose those plugins, because users expect to find the
provider next to the model name. Everything else (indexer, retriever, linker, generator,
validator, executor) is chosen under `components:`.

### D6. Default models
* LLM: `qwen2.5-coder:7b`. It is code-specialised, scores well on Spider-style benchmarks for
  its size, and runs on a laptop GPU or Apple silicon. It can be changed with `llm.model`.
* Embeddings: `BAAI/bge-small-en-v1.5` (384-dimensional). It is a strong small retrieval model
  and fast on CPU.

### D7. Safety model: three independent layers
1. **Static guard** (`execution/guard.py`): sqlglot parses the query. The root node must be on
   an allowlist (`Select`, set operations, `Subquery`), and a denylist walk then covers the
   whole tree. The walk is needed because data-modifying CTEs, `SELECT ... INTO` and
   `FOR UPDATE` all parse as `Select` at the root. Known side-effecting functions are also
   blocked (`load_extension`, `pg_read_file`, `nextval`, `set_config`, `dblink`, `lo_*`,
   advisory locks, ...).
2. **Read-only connection**:
   * SQLite: a `mode=ro` URI plus `PRAGMA query_only = ON` plus an **authorizer callback**.
     The authorizer was added after a test showed that `mode=ro` does not stop `ATTACH` from
     *creating and writing* a new database file, and that `query_only` can be turned off again.
     The authorizer allows only `SELECT`/`READ`/`FUNCTION`/`RECURSIVE`, a short list of
     metadata pragmas needed for introspection, and settings pragmas in read form only. It
     denies everything else (including `ATTACH`, `VACUUM INTO` and `load_extension`) when the
     statement is compiled.
   * Postgres: `default_transaction_read_only=on` as a connection option, **and**
     `SET TRANSACTION READ ONLY` at the start of every transaction.
3. **Resource limits**: statement timeout (`SET LOCAL statement_timeout` on Postgres; a
   progress-handler deadline on SQLite) and a row cap. The transaction is always rolled back,
   never committed.

The tests turn layer 1 off with monkeypatching and check that layer 2 still refuses writes on
its own.

### D8. The row cap uses `fetchmany(limit + 1)`, not a rewritten `LIMIT`
The SQL that runs is byte-for-byte the SQL that was validated and shown to the user. Fetching
one extra row tells us whether the result was truncated. On Postgres a server-side cursor
(`stream_results`) keeps memory bounded. **Caveat:** SQLAlchemy only streams text statements
that start with `SELECT`, so on Postgres a `WITH ...` query buffers its full result on the
client. The statement timeout still bounds it. Noted as a known limitation.

### D9. The original SQL text is executed, not sqlglot's regenerated SQL
Re-rendering through sqlglot could change semantics in edge cases. Parser differentials
(sqlglot seeing one statement where the driver sees two) are covered elsewhere: Python's
`sqlite3` and psycopg 3's extended protocol both refuse multi-statement strings, and layer 2
holds regardless.

### D10. Only SQLite and PostgreSQL are accepted; in-memory SQLite is rejected
For other backends we cannot guarantee layer 2, so SQLSage refuses to connect rather than run
unprotected. A missing SQLite file is an error (it is never auto-created), and `:memory:` is
rejected because a fresh in-memory database has nothing to query.

### D11. A bare `postgresql://` URL uses psycopg 3
SQLAlchemy defaults to psycopg2. We ship psycopg 3 (`[postgres]` extra), so a bare
`postgresql://` URL is rewritten to `postgresql+psycopg://`. An explicit driver is kept, and
Heroku-style `postgres://` URLs are accepted.

### D12. Result values are normalised to JSON primitives inside the executor
Decimal values become int or float, dates and times become ISO strings, bytes become
`base64:` strings, and so on. **Why:** the same representation serves the API and the
evaluation harness, so predicted and gold results are always compared like for like.

### D13. The schema hash covers structure only
`SchemaInfo.structure_hash()` covers tables, columns, types, nullability and keys, normalised
for order and case. It excludes sample values, descriptions and row counts. **Why:** the
spec says to re-index when the *schema* changes. Re-indexing on every data change would make
the cache useless. Sample values can still be refreshed with `sqlsage index --force`.

### D14. Logging uses the standard library with a small structured wrapper
`log.info("query.executed", rows=3)` emits logfmt-style lines, or JSON lines when
`logging.json: true`. **Why:** structured output without adding another dependency.

## Phase 2: Schema and indexes

### D15. Introspection and sampling run through the read-only executor
SQLAlchemy's inspector uses the executor's engine, and the SQLite authorizer allows only
metadata pragmas. Every sampling query goes through `SafeExecutor.execute` (guard, timeout,
row cap). **Why:** indexing must be as safe as querying. Pointing SQLSage at a production
database must never risk a write, even during setup.

### D16. Two value lists per column: `sample_values` (shown) and `known_values` (matched)
One query per column,
`SELECT c, COUNT(*) ... GROUP BY c ORDER BY COUNT(*) DESC LIMIT max_cardinality+1`, returns
the frequency ranking and the cardinality check together. The top-k values become
`sample_values`, which appear in the prompt. The **complete** distinct set, for columns at or
under `max_sample_cardinality` (default 200), becomes `known_values`, which feeds BM25 and value
matching but is never put in a prompt.
**Why:** prompts need only a few examples, but value matching needs completeness. "Germany"
has to match even when it isn't among the five most frequent countries.

### D17. Columns that are never sampled, and why the reason is recorded
A column is skipped when its name matches a PII regex (email, phone, address, birth date,
password/token/hash, card/IBAN, IP), when its type is binary, when it has more than
`max_sample_cardinality` distinct values (IDs, names, free text), when more than half its values
exceed `max_value_length` (long text), or when it is empty or all-NULL. PII matching runs on the
camelCase-normalised name, so `EmailAddress` and `BillingAddress` are caught. The skip reason is
stored in `sampling_skipped` so `status` and debugging can show *why* a column has no values.
High cardinality is the main privacy backstop: names and free text are almost always skipped
even when their column name looks harmless.

### D18. BM25 is implemented directly, not with `rank_bm25`
It is about 60 lines of numpy. **Why:** tokenisation is the part that matters (identifier
splitting, light stemming, a field boost from repeating name tokens three times, value tokens),
and owning the scorer keeps persistence as plain JSON with no pickles. It uses the
non-negative IDF variant, so very common tokens never subtract score.

### D19. A light, rule-based stemmer instead of Porter/Snowball
Only plurals are handled (`customers`→`customer`, `categories`→`category`), and `status`,
`address`, `ids` are left alone. **Why:** a Porter stemmer damages identifiers
(`invoice`→`invoic` is fine for matching but `media`/`medium` collapse and the output is
unreadable when debugging), while plural mismatch is almost the entire problem in schema
linking. `number` and `count` are query-only stopwords: "number of customers" is about
customers.

### D20. Two vector backends: Chroma (default) and numpy
Chroma meets the spec and scales. The numpy backend (exact dot product, `.npy` file) has no
extra dependencies and is plenty fast for any realistic schema (a few thousand documents). Both
receive explicit embeddings, and Chroma's own embedding function and telemetry are disabled,
so nothing is downloaded implicitly and nothing leaves the machine.

### D21. A model-free `hashing` embedder alongside sentence-transformers
The `hashing` embedder is deterministic signed feature hashing over word tokens and character
trigrams. **Why:** tests and CI need dense retrieval without torch, and it gives a working
`embedding.provider: hashing` mode on machines where torch is impractical. It is lexical, not
semantic, and the README says so. For BGE models the documented query instruction prefix is
added on the query side only.

### D22. The FK graph infers joins when none are declared
Many databases (including some Spider and BIRD ones) declare no foreign keys. With
`index.infer_foreign_keys` (on by default), edges are added only between tables that have *no
declared edge*, are flagged `inferred`, and come from two conservative rules:
(1) a column with the same non-generic name as another table's single-column primary key, and
(2) `<singular table>_id` pointing to that table's `id`. Generic names (`id`, `code`, `name`)
never produce edges. Self-references are kept as metadata but never create a path. Shortest-path
ties break lexicographically, so retrieval is reproducible.

### D23. Index freshness is a *fingerprint*, not only the schema hash
`manifest.json` stores `sha256(schema structure hash + index-affecting settings)`. The settings
are the embedding model, sampling limits, PII patterns, vector backend, views, FK inference,
the description model and an index format version. Changing the schema **or** any of those
settings triggers a rebuild, and `status` reports which one caused it. Data-only changes do not
(see D13). `--force` refreshes samples on demand.

### D24. Crash-safe index layout
The manifest is written last, through a temp file and an atomic rename. A build that crashes
part-way leaves no manifest, so the database reads as "not indexed" rather than half-indexed.
Rebuilds clear old artefacts first but keep `descriptions.json`: that cache is keyed per table
structure and model, so it stays valid and survives forced rebuilds.

### D25. Index directories are keyed per database, never by password
The key is `<label>-<sha1 prefix>`, where the label is the SQLite file stem or `host-dbname` and
the hash covers the resolved file path, or the backend, user, host, port and database. Passwords
and driver names are excluded, so rotating a password or switching `psycopg`/`psycopg2` reuses
the same index. URLs in manifests and logs are always password-masked.

### D26. LLM clients were built in Phase 2 rather than Phase 4
LLM descriptions (an indexing feature) need a working client. Both clients (Ollama
`/api/chat` and OpenAI-compatible `/chat/completions`) are thin httpx wrappers with bounded
retries for connection errors, timeouts, 429 and 5xx, and specific messages for the two most
common failures ("is `ollama serve` running?", "run `ollama pull <model>`"). Ollama's
`num_ctx` defaults to 8192, because Ollama's own default of 2048 silently truncates schema
prompts.

### D27. The Chinook script downloads the real database, with an offline synthetic fallback
`examples/setup_chinook.py` downloads the real Chinook database, checks the SQLite header and
expected tables, and moves it into place atomically. It uses httpx because httpx validates TLS
against certifi: urllib failed against this machine's conda certificate store. If the download
fails, or with `--synthetic`, it generates a deterministic database with the identical
11-table schema and realistic distributions (customer countries mirror the original's). The
test suite uses the synthetic version, so tests never touch the network.

## Phase 3: schema linking

### D28. `retrieval.strategy` is the only setting that chooses the retriever
Phase 1 had both `retrieval.strategy` and `components.retriever`, which could disagree.
`components.retriever` is removed. `retrieval.strategy` accepts `full` (no retrieval) or the
name of any registered retriever (`hybrid`, `dense`, `bm25`, or a plugin's). It is validated
against the registry when config loads, so a typo fails immediately with the list of
choices. Retrieval ablations change a single key.

### D29. Value matching is a separate ranked list fused by RRF, not part of a retriever
Value hits are fused as one more RRF list with weight `value_boost`, so they combine with
every strategy and can be turned off on their own for ablations. A value must appear as a
contiguous run of normalised tokens (case, punctuation and plural insensitive). Never matched:
- numbers (every "top 5" would match an id column);
- values under 3 characters;
- values made only of stopwords. The cost is that the band "The Who" cannot be matched.

A match made only of words that also appear in table or column names is dropped unless the
value is quoted in the question. The real failure behind this rule: an album titled "City"
captured "average total by billing city". Single words of 5 or more characters also match
approximately (similarity ≥ 0.88), always scored below exact matches. The DDL shows the
stored spelling (`question value: 'Germany'`), so the model writes the literal correctly.

### D30. Table scores aggregate document scores; there is no relevance cutoff
A table's score is its best document's fused score plus 0.3 × its next two best. Several
independent signals (table document, column, value) count for more than one, but a wide table
cannot win by having many weakly matching columns. I tried a cutoff relative to the top
score and rejected it: dense retrieval scores every document, so table scores are flat, and a
0.5 cutoff dropped `Track` from "longest songs in the Jazz genre". Only `max_tables` limits
selection. A few extra tables cost tokens; a missing table makes correct SQL impossible.

### D31. Join paths are completed with a greedy Steiner-tree heuristic
Starting from the best table, the linker repeatedly attaches the remaining selected table
closest to the tree and adds the path's intermediate tables as bridges. Ties go to the
higher-ranked table, then to the lexicographically smallest path. Paths longer than
`max_join_hops` (default 3) are not bridged, because a long join is more likely a retrieval
false positive. Such a table is kept anyway and reported as `disconnected`, unless a later
path reaches it. A selected table that lies on a path counts as selected, not as a bridge.

### D32. Schema format: compact DDL with values as comments
- **Format:** `CREATE TABLE` with inline `REFERENCES` (only to tables in the subset), composite
  keys as separate lines, and samples and descriptions as `--` comments. Code models know DDL
  best, and every join condition sits next to its column.
- **Key columns:** primary and foreign keys never get sample values ("e.g. 1, 2, 3" is pure
  token cost).
- **Inferred joins:** listed in a trailing comment block.
- **Quoting:** identifiers are quoted only when needed (reserved words, odd characters, and on
  Postgres any mixed-case name, because unquoted names fold to lower case there).
- **Tokens:** estimated as `len / 3.5`. There is no tokenizer for an arbitrary local model,
  and the estimate only needs to be stable.

### D33. Fitting the budget: degrade detail first, then drop tables
The renderer removes the cheapest information first:
1. Sample values on columns that are not linked.
2. Per table, least relevant first (bridges come last in the list, so they go first): keep
   only key, join and linked columns, and list the remaining column names in one comment so
   the model knows they exist.

If the subset is still over budget, the linker drops the lowest-ranked selected table and
recomputes the join path, because bridges may no longer be needed. The best table is never
dropped. The subset records `pruned_tables`; `tables` holds the tables as shown to the model.
Validation always uses the full schema.

### D34. How `widen` resolves missing identifiers
For each identifier from the validator, the linker tries in order:
1. a table name, case, plural and underscore insensitive (`genres`, `invoice_lines`);
2. `table.column`, which restores a column that was pruned for the budget;
3. an alias-qualified `t1.col`, treated as the bare column;
4. a bare column, which adds up to 2 owner tables, those closest to the subset by FK hops;
5. otherwise, retrieval on the identifier text (catches made-up names like `Songs`).

If nothing resolves, it adds up to 2 FK neighbours. A widened subset gets 1.5× the token
budget and never drops tables, so a retry cannot lose the table it was widened for.

### D35. Fallback to the full schema
If retrieval returns nothing (no lexical overlap and no dense candidates), the linker returns
the full schema rather than an empty prompt. `full_schema()` is never trimmed to the budget,
because the "full vs retrieved" ablation must compare against the real full schema. It is
cached per linker.

## Phase 4: generation, validation, self-correction

### D36. SQL extraction is tolerant, and safety is left to the validator
Models are asked for one ```` ```sql ```` block, but extraction also handles:
- prose around the block;
- several blocks (the last query wins, because models that reason aloud put the answer last);
- untagged fences;
- a fence cut off by `max_tokens`;
- `<think>` reasoning blocks;
- `SQL:` prefixes;
- unfenced queries.

To avoid matching English ("I will select..."), the unfenced fallback requires an upper-case
`SELECT`, or a lower-case query at the start of a line. A SQL-tagged block holding a non-query
(`DELETE ...`) is still returned, so the validator can say *why* it is rejected. "No SQL
found" would give the model nothing to fix.

### D37. Validation order: parse, safety, schema, EXPLAIN, stopping at the first failure
The model always hears about the most basic problem first. The static schema check runs
before EXPLAIN because its messages are far more actionable for a small model: "Column
Track.Genre does not exist. Did you mean GenreId? Columns of Track: ..." instead of
`no such column`. It also catches what SQLite would silently accept: `WHERE Country =
"Germany"` is read as a string literal when no such column exists.

The checker uses sqlglot scopes:
- CTE and derived-table outputs are checked;
- each column is checked in its innermost SELECT, so correlated references resolve through
  enclosing scopes;
- select aliases, `USING` / `NATURAL` joins and SQLite's `rowid` are allowed.

It must never reject valid SQL: anything it cannot analyse is left to EXPLAIN. Database
errors that name a missing identifier are mapped to `unknown_table` / `unknown_column`
issues, so widening also works for problems only the database noticed.

### D38. Transpilation: fall back to another dialect at parse time, regenerate only if EXPLAIN fails
SQL that parses in the target dialect is kept *verbatim*: what we execute and show is what the
model wrote. If it does not parse, common source dialects are tried (`SELECT TOP 5` parses as
T-SQL) and the first that works is transpiled into the target. If valid-looking SQL fails
EXPLAIN, sqlglot's regenerated form is tried once. That repairs, for example, `ILIKE` on
SQLite as `LOWER(x) LIKE LOWER(y)`. Both repairs cost no LLM call.

### D39. Self-correction rules
- One attempt is a full generate, validate, execute round, and each retry prompt carries every
  earlier failure (SQL plus error).
- Unknown table or column (from the static check or the database) widens the subset before
  the retry. The model cannot use a table it was never shown.
- Ambiguous columns, parse errors and EXPLAIN errors only add feedback.
- A repeated failing query is called out ("same query as attempt 1").
- A timeout adds a hint to simplify.
- `LLMError` stops the loop at once. Retrying an unreachable server only adds latency, and
  the HTTP client already retries transient errors.
- An empty result counts as a success. It is flagged; the model is never pushed to "correct"
  it until rows appear.

### D40. Widening falls back to FK neighbours only when *no* identifier resolved
The first version added FK neighbours whenever widening added no table. An end-to-end run
showed this was wrong. The model wrote `Track.Genre` while `Genre` was already in the subset,
and widening added two unrelated tables. Now an identifier that resolves to something already
shown counts as resolved. A table used as a column (`Track.Genre`) resolves to that table.
Neighbours are added only when nothing resolves at all.

### D41. Few-shot examples are chosen by question shape
Following DAIL-SQL, examples are retrieved by question similarity: BM25 over question tokens,
dropping only function words. The schema-linking stopword list would remove "most", "each",
"never" and "than", which are exactly the words that determine SQL structure.
- Banks are YAML or JSON. Entries may be tagged with a `dialect` (shown only for that
  dialect) and a `db_id`; when the bank has entries for the current database, other
  databases' entries are excluded.
- An example with the same question as the query is never returned, so evaluation cannot
  leak gold SQL.
- The built-in bank covers about 25 common patterns over a generic schema.
  `examples/chinook_examples.yaml` shows a database-specific bank, and every query in it is
  executed by the tests.

### D42. Prompt layout and explanations
- **Prompt:** one system message (rules plus dialect tips) and one user message (schema,
  examples, history, question, previous attempts) suit small local models better than a
  synthetic multi-turn chat.
- **History:** carries the *standalone* form of earlier questions.
- **LIMIT:** the model is told not to add one unless the question asks for N results, because
  the executor already caps rows.
- **Explanations:** generated by a second LLM call that only sees at most 20 result rows. An
  empty result never reaches the LLM: a fixed message says there is no matching data,
  because asked to explain an empty table a model tends to invent an answer. If the call
  fails, a deterministic summary is returned, so a broken explanation never fails a query
  that worked. `generation.explain_results: false` skips the call entirely, which matters for
  evaluation speed.

### D43. Validation uses the full schema, not the linked subset
If the model correctly uses a real table that linking left out, rejecting it would turn a
right answer into a failure. The subset limits what the model *sees*; correctness is judged
against the real database.

### D44. The pipeline indexes on startup
`Pipeline.from_config` calls `indexer.index()`. Thanks to the fingerprint (D23) this costs one
introspection when the index is fresh, and it rebuilds automatically when the schema has
changed, so a query never runs against a stale index. `auto_index=False` only reads the
status (the API's `GET /status`, Phase 5).

## Phase 5: memory, CLI, API, Docker

### D45. Follow-ups are rewritten whenever there is history, with no "is this a follow-up?" heuristic
Detecting follow-ups by pronouns or word count is brittle. "Only the ones from Germany" has no
pronoun, and missing a follow-up produces a confidently wrong answer. So once a conversation
has history, every question goes through the rewriter; the model returns standalone questions
unchanged. The first question never costs an LLM call. The prompt includes earlier questions
*and their SQL*, which pins down what "those" refers to. A bad rewrite falls back to the
original question: an empty reply, SQL instead of a question, a reply far longer than the
input, or an `LLMError`. A failed rewrite must never be worse than no rewrite.

### D46. Memory lives outside the pipeline and is passed per call
`Pipeline.query(question, memory=...)` reads the history, rewrites, answers, then records the
turn: original question, standalone question, and SQL only if the query succeeded. The
pipeline itself stays stateless and shareable, so one pipeline serves every CLI conversation
and API session. Only the standalone question is used downstream (linking, examples,
generation, the history shown in prompts).

### D47. CLI behaviour
- Logs go to stderr at WARNING by default (`-v` INFO, `-vv` DEBUG plus tracebacks), so
  stdout holds only results; `query --json` output can be piped.
- Model-download progress bars and library chatter are silenced unless `-vv`.
  `HF_HUB_VERBOSITY` has to be set as an environment variable, because `huggingface_hub`
  resets its logger level on import.
- `SQLSageError`s print one line and exit with status 1; `query` also exits 1 when no answer
  was produced.
- `chat` hides SQL by default (`/sql` shows it with the attempts), because a conversation is
  about answers.
- Rich markup in help text is escaped (`\[table]`). Without that, Rich silently swallowed the
  argument name.

### D48. API design
- **Threads:** handlers are synchronous, so FastAPI runs them in its thread pool. One pipeline
  per database is cached and shared; building it is serialised per database with a lock, so
  concurrent first requests do not load the model twice.
- **Index rebuilds:** `POST /index` invalidates that database's pipeline, so the next query
  picks up the new index.
- **Sessions:** they live in an LRU store bounded by `server.max_sessions` and are scoped
  per database. Reusing an id against another database starts fresh rather than mixing
  schemas. A request without `session_id` gets a new one in the response.
- **Errors:** a question the system could not answer is a normal `200` result with
  `success: false` and the attempts. HTTP errors are reserved for bad requests (400/422),
  unknown sessions (404) and an unavailable LLM (502).
- **Database choice:** `server.allow_request_db_url` (default true for local use) can stop
  clients from choosing the database. Otherwise anyone who can reach the API could read any
  SQLite file on the host. The Docker setup turns it off.

### D49. Docker: four safety layers, offline by construction
- **Read-only role:** the app connects to Postgres as `sqlsage_ro`, which has SELECT grants
  only, `default_transaction_read_only` and a role-level `statement_timeout`. That is a
  fourth independent layer under the guard, the read-only transaction and the executor
  timeout.
- **Offline model:** the embedding model is baked into the image and `HF_HUB_OFFLINE=1` is
  set, so a running container never needs the network.
- **Image size:** PyTorch is the CPU-only build, several GB smaller than the CUDA one.
- **Seeding:** Chinook is copied into Postgres in snake_case (idiomatic, and it spares the
  model from quoting every mixed-case identifier). The seed and model-pull steps are one-shot
  services that do nothing when already done.
- **Ports:** published on 127.0.0.1 only.

### D50. Loaded embedding models are cached per process
An evaluation builds one pipeline per database per ablation. Injecting one shared embedder
would change the index fingerprint (D23 uses the injected embedder's name), and indexes would
rebuild whenever you switched between CLI and evaluation. Instead, the
`SentenceTransformer` object is cached per (model, device) inside the embedder module, so
every embedder instance shares one loaded model and the fingerprint stays config-derived.

## Phase 6: evaluation

### D51. Execution accuracy
Predicted and gold SQL are both executed through the read-only executor. They match when the
results are equal:
- as row multisets, or ordered lists when the gold query has a top-level `ORDER BY` (inner
  `ORDER BY ... LIMIT` does not count);
- up to column order, using a permutation search pruned by per-column value multisets;
- with `1 == 1.0 == True` and floats rounded to 6 places.

This follows the Spider/BIRD EX definition. It is not the official Spider *test-suite*
metric, which also runs both queries on perturbed database copies to catch queries that are
right only by coincidence. EX here can therefore slightly overestimate semantic accuracy,
as the README notes.

### D52. Linking recall is measured on the subset linking produced, before widening
Gold tables come from parsing the gold SQL (CTE names removed, resolved to schema spelling).
Recall is computed against `QueryResult.schema_tables`, the tables linking chose *before*
self-correction widened anything; widened tables are reported separately. Measuring after
widening would credit the linker for tables the correction loop recovered.

### D53. Evaluation runs with fixed settings, and gold failures are not model failures
- **Fixed settings:** every run sets `explain_results=false` (no effect on EX, doubles LLM
  calls), `memory.enabled=false` (benchmark questions are independent) and `row_limit=100000`
  (the cap must not decide a comparison).
- **Gold failures:** a gold query that errors, or hits the cap, is recorded as `gold_error`
  and excluded from EX rather than counted against the model.
- **LLM pre-flight:** one tiny request checks the LLM before the run, so an unreachable server
  fails in a second with instructions, instead of after hundreds of timed-out questions.
- **Ablations:** each changes exactly one setting relative to `full`, so differences are
  attributable.

### D54. Linking-only evaluation
`--linking-only` runs only schema linking (no LLM, no SQL) and reports recall, coverage,
subset size and latency. Retrieval strategies can be compared in seconds without a model
server. Ablations that cannot affect linking are skipped and listed in the report.

### D55. A custom dataset format and a Chinook evaluation set
Besides Spider and BIRD, `--dataset custom` reads YAML/JSON question/SQL pairs for any
database, because the useful question is usually "how well does it work on *my* schema".
`examples/chinook_eval.yaml` provides 22 hand-written questions (easy/medium/hard) with gold
SQL that runs on the real Chinook, so an end-to-end evaluation runs without downloading a
benchmark. The tests check that every gold query runs.
