"""The default :class:`SchemaLinker`: question -> compact, joinable schema subset.

Pipeline for one question::

    retriever (dense | bm25 | hybrid)  --+
                                         +--> RRF --> table scores --> top max_tables
    value matcher ("Germany")  --boost--+                                  |
                                                                           v
               SchemaSubset <-- render within token budget <-- join-path completion

* Value matches are fused as an extra ranked list weighted by
  ``retrieval.value_boost``, so they work with every retrieval strategy and can
  be switched off on their own for ablations.
* If the rendered subset is still over budget after column pruning, the
  least relevant selected table is dropped and the join path recomputed.
* :meth:`widen` is the self-correction hook. Given identifiers the validator
  could not resolve, it adds the tables that define them (or restores pruned
  columns), and the result is never budget-trimmed back down.
* ``strategy: full`` (and :meth:`full_schema`) skips retrieval entirely. It is
  the ablation baseline and the fallback when retrieval finds nothing.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from sqlsage.core.config import FULL_SCHEMA_STRATEGY, RetrievalConfig, SQLSageConfig
from sqlsage.core.errors import SQLSageError
from sqlsage.core.interfaces import Retriever, SchemaLinker
from sqlsage.core.logging import get_logger
from sqlsage.core.types import (
    DocKind,
    SchemaDocument,
    SchemaSubset,
    ScoredDocument,
    TableInfo,
    ValueMatch,
)
from sqlsage.index.indexer import DefaultIndexer, LoadedIndex
from sqlsage.index.tokenize import tokenize
from sqlsage.linking.fusion import reciprocal_rank_fusion, score_tables
from sqlsage.linking.join_paths import JoinPlan, complete_join_paths
from sqlsage.linking.render import SchemaRenderer
from sqlsage.linking.retrievers import LEXICAL_STRATEGIES
from sqlsage.linking.value_matcher import ValueMatcher

log = get_logger(__name__)

#: A widened subset may use this much more than the normal budget.
WIDEN_BUDGET_FACTOR = 1.5
#: At most this many tables are added per unresolved bare column name.
MAX_TABLES_PER_COLUMN = 2


def _norm_key(name: str) -> str:
    """``invoice_lines`` / ``InvoiceLines`` / ``invoiceline`` -> ``invoiceline``."""
    return "".join(tokenize(name))


class DefaultLinker(SchemaLinker):
    def __init__(
        self,
        index: LoadedIndex,
        config: RetrievalConfig | None = None,
        *,
        retriever: Retriever | None = None,
        value_matcher: ValueMatcher | None = None,
        max_samples: int = 5,
    ) -> None:
        self.index = index
        self.config = config or RetrievalConfig()
        self.retriever = retriever
        self.schema = index.schema
        self.graph = index.graph
        self.value_matcher = value_matcher or ValueMatcher(index.documents)
        self.renderer = SchemaRenderer(
            index.graph, dialect=index.schema.dialect, max_samples=max_samples
        )
        self._docs: dict[str, SchemaDocument] = {d.id: d for d in index.documents}
        self._tables_by_key: dict[str, TableInfo] = {}
        for table in self.schema.tables:
            self._tables_by_key.setdefault(table.name.lower(), table)
            self._tables_by_key.setdefault(_norm_key(table.name), table)
        self._full: SchemaSubset | None = None

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> DefaultLinker:
        """Deps, first match wins: ``index`` (a LoadedIndex), ``indexer`` (anything with a
        ``load(with_vectors=...)`` method), or ``db_url``. Optional: ``retriever``, ``embedder``.
        """
        strategy = config.retrieval.strategy
        index = deps.get("index")
        if index is None:
            indexer = deps.get("indexer")
            if indexer is None or not hasattr(indexer, "load"):
                db_url = deps.get("db_url") or config.database.url
                if not db_url:
                    raise SQLSageError("DefaultLinker needs an 'index' or a database URL")
                indexer = DefaultIndexer(db_url, config, embedder=deps.get("embedder"))
            needs_vectors = strategy not in LEXICAL_STRATEGIES and strategy != FULL_SCHEMA_STRATEGY
            index = indexer.load(with_vectors=needs_vectors)

        retriever = deps.get("retriever")
        if retriever is None and strategy != FULL_SCHEMA_STRATEGY:
            from sqlsage.core.registry import default_registry

            retriever = default_registry().create("retriever", strategy, config, index=index)
        return cls(
            index,
            config.retrieval,
            retriever=retriever,  # type: ignore[arg-type]
            max_samples=config.index.samples_per_column,
        )

    # -- SchemaLinker API ---------------------------------------------------

    def link(self, question: str) -> SchemaSubset:
        if self.retriever is None or self.config.strategy == FULL_SCHEMA_STRATEGY:
            return self.full_schema()
        started = time.perf_counter()
        cfg = self.config

        ranked = self.retriever.retrieve(question, cfg.top_k)
        matches = self.value_matcher.match(question) if cfg.value_matching else []
        fused = self._fuse(ranked, matches)
        table_ranking = score_tables(fused)
        if not table_ranking:
            log.info("linking.no_candidates", question=question[:80])
            return self.full_schema()

        selected = [t for t, _ in table_ranking[: cfg.max_tables]]
        scores = dict(table_ranking[: cfg.max_tables])
        keep = self._linked_columns(fused[: cfg.top_k])
        subset = self._build(selected, keep, matches, budget=cfg.token_budget, allow_drop=True)
        subset.table_scores = {t: round(scores[t], 5) for t in subset.table_names if t in scores}
        log.info(
            "linking.done",
            tables=subset.table_names,
            bridges=subset.bridge_tables,
            values=[f"{m.column_ref}={m.value}" for m in subset.value_matches],
            tokens=subset.token_estimate,
            ms=round((time.perf_counter() - started) * 1000, 1),
        )
        return subset

    def widen(self, subset: SchemaSubset, missing: Sequence[str]) -> SchemaSubset:
        current = [t for t in subset.table_names if t not in subset.bridge_tables]
        present = set(subset.table_names)
        keep: dict[str, set[str]] = {}
        for ref in subset.linked_columns:
            table, _, column = ref.rpartition(".")
            keep.setdefault(table, set()).add(column)

        added: list[str] = []

        def add(table: str) -> None:
            if table not in present and table not in added:
                added.append(table)

        # True once any identifier maps to something real. Only if none does do we fall
        # back to the FK neighbourhood: a name that resolves to a table *already shown*
        # means the model misused the schema, and adding tables would only add noise.
        resolved = False
        for raw in missing:
            ident = raw.strip().strip("\"`[]'")
            if not ident:
                continue
            table_part, _, column_part = ident.rpartition(".")
            if not table_part:
                table = self._resolve_table(ident)
                if table is not None:
                    add(table.name)
                    resolved = True
                    continue
            else:  # qualified: "Track.Composer" (or "t.Composer" with an alias)
                owner = self._resolve_table(table_part.strip("\"`[]'"))
                column = owner.column(column_part) if owner is not None else None
                if owner is not None and column is not None:
                    add(owner.name)
                    keep.setdefault(owner.name, set()).add(column.name)
                    resolved = True
                    continue
                ident = column_part
                as_table = self._resolve_table(ident)  # "Track.Genre": a table used as a column
                if as_table is not None:
                    add(as_table.name)
                    resolved = True
                    continue
            owners = self._tables_with_column(ident, near=list(present) + added)
            for owner in owners:
                add(owner.name)
                keep.setdefault(owner.name, set()).add(owner.column(ident).name)  # type: ignore[union-attr]
            if owners:
                resolved = True
                continue
            for name in self._search_tables(ident):
                if name not in present:
                    add(name)
                    resolved = True
                    break

        if not resolved:
            for table in subset.table_names:
                for neighbour in self.graph.neighbors(table):
                    add(neighbour)
            del added[MAX_TABLES_PER_COLUMN:]

        widened = self._build(
            current + added,
            keep,
            subset.value_matches,
            budget=int(self.config.token_budget * WIDEN_BUDGET_FACTOR),
            allow_drop=False,
        )
        widened.table_scores = dict(subset.table_scores)
        log.info(
            "linking.widened",
            missing=list(missing),
            added=[t for t in widened.table_names if t not in present],
            tokens=widened.token_estimate,
        )
        return widened

    def full_schema(self) -> SchemaSubset:
        if self._full is None:
            rendered = self.renderer.render(self.schema.tables)
            self._full = SchemaSubset(
                tables=rendered.tables,
                ddl=rendered.ddl,
                token_estimate=rendered.token_estimate,
                is_full_schema=True,
            )
        return self._full.model_copy(deep=True)

    # -- internals ------------------------------------------------------------

    def _fuse(
        self, ranked: list[ScoredDocument], matches: list[ValueMatch]
    ) -> list[ScoredDocument]:
        value_docs: list[ScoredDocument] = []
        for m in matches:
            doc = self._docs.get(SchemaDocument.column_id(m.table, m.column))
            if doc is not None:
                value_docs.append(ScoredDocument(doc=doc, score=m.score, source="value"))
        if not value_docs:
            return reciprocal_rank_fusion([ranked], k=self.config.rrf_k)
        return reciprocal_rank_fusion(
            [ranked, value_docs], k=self.config.rrf_k, weights=[1.0, self.config.value_boost]
        )

    @staticmethod
    def _linked_columns(ranked: Sequence[ScoredDocument]) -> dict[str, set[str]]:
        keep: dict[str, set[str]] = {}
        for item in ranked:
            if item.doc.kind is DocKind.COLUMN and item.doc.column:
                keep.setdefault(item.doc.table, set()).add(item.doc.column)
        return keep

    def _plan(self, selected: list[str]) -> JoinPlan:
        if not self.config.join_path_completion:
            return JoinPlan(tables=list(dict.fromkeys(selected)))
        return complete_join_paths(self.graph, selected, max_hops=self.config.max_join_hops)

    def _build(
        self,
        selected: list[str],
        keep: dict[str, set[str]],
        matches: Sequence[ValueMatch],
        *,
        budget: int,
        allow_drop: bool,
    ) -> SchemaSubset:
        selected = list(dict.fromkeys(selected))
        while True:
            plan = self._plan(selected)
            tables = [t for name in plan.tables if (t := self.schema.table(name)) is not None]
            names = {t.name for t in tables}
            in_subset = [m for m in matches if m.table in names]
            rendered = self.renderer.render(
                tables,
                keep={t: cols for t, cols in keep.items() if t in names},
                value_matches=in_subset,
                budget=budget,
            )
            if rendered.fits or not allow_drop or len(selected) <= 1:
                break
            log.debug("linking.drop_table", table=selected[-1], tokens=rendered.token_estimate)
            selected = selected[:-1]

        if not rendered.fits:
            log.warning("linking.over_budget", tokens=rendered.token_estimate, budget=budget)
        linked = [
            f"{t.name}.{c.name}"
            for t in tables
            for c in t.columns
            if c.name.lower() in {k.lower() for k in keep.get(t.name, set())}
        ]
        return SchemaSubset(
            tables=rendered.tables,
            ddl=rendered.ddl,
            token_estimate=rendered.token_estimate,
            linked_columns=linked,
            bridge_tables=plan.bridges,
            value_matches=in_subset,
            pruned_tables=rendered.pruned_tables,
        )

    def _resolve_table(self, name: str) -> TableInfo | None:
        return self._tables_by_key.get(name.lower()) or self._tables_by_key.get(_norm_key(name))

    def _tables_with_column(self, column: str, *, near: Sequence[str]) -> list[TableInfo]:
        """Tables defining ``column``: those in ``near`` first, else the closest by FK hops."""
        owners = [t for t in self.schema.tables if t.column(column) is not None]
        if not near:
            return owners
        in_near = [t for t in owners if t.name in near]
        if in_near:
            return in_near

        def distance(table: TableInfo) -> tuple[int, str]:
            hops = [
                len(path) - 1
                for anchor in near
                if (path := self.graph.shortest_path(anchor, table.name)) is not None
            ]
            return (min(hops) if hops else 10**6, table.name)

        return sorted(owners, key=distance)[:MAX_TABLES_PER_COLUMN]

    def _search_tables(self, text: str) -> list[str]:
        """Best tables for a free-text identifier (e.g. a hallucinated ``Songs``)."""
        if self.retriever is not None:
            ranked = self.retriever.retrieve(text, self.config.top_k)
        else:
            ranked = self.index.bm25.search(text, self.config.top_k)
        return [t for t, _ in score_tables(ranked)]
