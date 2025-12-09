"""Strategy registration utilities."""

from __future__ import annotations

from tm_retrieval.experiments.core import StrategyRegistry
from tm_retrieval.experiments.toolkit import StrategyToolkit

from .bm25 import Bm25Strategy
from .fuzzy_bm25_hybrid import FuzzyBm25HybridStrategy
from .fuzzy_router import FuzzyStrategyRouter
from .levenshtein import LevenshteinStrategy
from .semantic_bm25_hybrid import SemanticBm25HybridStrategy
from .transformer_cosine import TransformerCosineStrategy

from ..config import MatchingMode, ModelType


def register_default_strategies(registry: StrategyRegistry, toolkit: StrategyToolkit) -> None:
    """Register all built-in strategies."""

    dense_types = [
        ModelType.TRANSFORMER,
        ModelType.SENTENCE_EMBEDDING,
        ModelType.SEQ2SEQ,
        ModelType.DECODER_ONLY,
    ]

    for model_type in dense_types:
        registry.register(
            model_type,
            MatchingMode.STANDARD,
            lambda toolkit=toolkit: TransformerCosineStrategy(toolkit),
        )
        registry.register(
            model_type,
            MatchingMode.RERANK,
            lambda toolkit=toolkit: TransformerCosineStrategy(toolkit, force_rerank=True),
        )
        registry.register(
            model_type,
            MatchingMode.HYBRID,
            lambda toolkit=toolkit: SemanticBm25HybridStrategy(toolkit),
        )

    registry.register(
        ModelType.BM25,
        MatchingMode.STANDARD,
        lambda toolkit=toolkit: Bm25Strategy(toolkit),
    )
    registry.register(
        ModelType.FUZZY,
        MatchingMode.STANDARD,
        lambda toolkit=toolkit: FuzzyStrategyRouter(toolkit),
    )
    registry.register(
        ModelType.FUZZY,
        MatchingMode.HYBRID,
        lambda toolkit=toolkit: FuzzyBm25HybridStrategy(toolkit),
    )
