"""Schema linking: question -> the compact, joinable schema subset the generator sees."""

from sqlsage.linking.fusion import reciprocal_rank_fusion, score_tables
from sqlsage.linking.join_paths import JoinPlan, complete_join_paths
from sqlsage.linking.linker import DefaultLinker
from sqlsage.linking.render import SchemaRenderer, estimate_tokens
from sqlsage.linking.retrievers import BM25Retriever, DenseRetriever, HybridRetriever
from sqlsage.linking.value_matcher import ValueMatcher

__all__ = [
    "BM25Retriever",
    "DefaultLinker",
    "DenseRetriever",
    "HybridRetriever",
    "JoinPlan",
    "SchemaRenderer",
    "ValueMatcher",
    "complete_join_paths",
    "estimate_tokens",
    "reciprocal_rank_fusion",
    "score_tables",
]
