"""Integration-focused tests for experiment strategies with stubbed toolkits."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, List, Sequence

import numpy as np
import pytest

from tm_retrieval.config import ConfigError
from tm_retrieval.config import PensieveConfig
from tm_retrieval.dataset import TranslationUnit
from tm_retrieval.experiments.config import (
    DatasetLocations,
    ExperimentDefinition,
    ExperimentRun,
    MatchingMode,
    ModelConfig,
    ModelType,
    RetrievalConfig,
    VectorStoreConfig,
)
from tm_retrieval.experiments.core import CollectionStatus, RunContext, RunOutputs
from tm_retrieval.experiments.strategies.bm25 import Bm25Strategy
from tm_retrieval.experiments.strategies.fuzzy_bm25_hybrid import FuzzyBm25HybridStrategy
from tm_retrieval.experiments.strategies.fuzzy_router import FuzzyStrategyRouter
from tm_retrieval.experiments.strategies.levenshtein import LevenshteinStrategy
from tm_retrieval.experiments.strategies.pensieve_fuzzy import PensieveFuzzyStrategy
from tm_retrieval.experiments.strategies.semantic_bm25_hybrid import SemanticBm25HybridStrategy
from tm_retrieval.experiments.strategies.transformer_cosine import TransformerCosineStrategy
from tm_retrieval.experiments.toolkit import CandidatePipelineResult, StrategyToolkit
from tm_retrieval.retrievers.base import RetrievedUnit


class DummyWeaviateClient:
    """Lightweight stub that exposes query/schema attributes for BM25 tests."""

    def __init__(self) -> None:
        self.query = object()
        self.schema = object()


def _make_run(
    *,
    model_type: ModelType,
    loader: str | None = None,
    retrieval: RetrievalConfig | None = None,
    matching_mode: MatchingMode = MatchingMode.STANDARD,
    pensieve_cfg: PensieveConfig | None = None,
) -> ExperimentRun:
    model = ModelConfig(
        type=model_type,
        name="stub-model",
        loader=loader,
        batch_size=1,
        query_batch_size=1,
    )
    data = DatasetLocations(
        translation_memories_path=Path("tm.csv"),
        test_data_path=Path("test.csv"),
        output_path=Path("outputs"),
    )
    vector_store = VectorStoreConfig(
        url="http://localhost:8080",
        collection_name="TestCollection",
        vectorizer="none",
    )
    retrieval_cfg = retrieval or RetrievalConfig(top_k=2, candidate_pool_size=4)
    experiment = ExperimentDefinition(
        name="strategy-test",
        model=model,
        matching_mode=matching_mode,
        data=data,
        vector_store=vector_store,
        retrieval=retrieval_cfg,
        seeds=(42,),
        pensieve=pensieve_cfg,
    )
    return ExperimentRun(experiment=experiment, seed=42)


def _make_context(
    run: ExperimentRun,
    translation_units: Sequence[TranslationUnit],
    test_units: Sequence[TranslationUnit],
    *,
    client: object | None = None,
    exists: bool = True,
    object_count: int = 10,
    inject_client: bool = True,
) -> RunContext:
    client_obj = client if client is not None else (DummyWeaviateClient() if inject_client else None)
    status = CollectionStatus(client=client_obj, exists=exists, object_count=object_count)
    return RunContext(
        run=run,
        translation_units=translation_units,
        test_units=test_units,
        collection_status=status,
        logger=logging.getLogger("strategy-tests"),
        retrieval=run.retrieval,
    )


def _patch_process_candidates(toolkit: StrategyToolkit, monkeypatch: pytest.MonkeyPatch) -> None:
    def _passthrough(**kwargs):
        candidates = kwargs["candidates"]
        top_k = kwargs["top_k"]
        sort_key = kwargs["base_sort_key"]
        ordered = sorted(candidates, key=lambda item: item.get(sort_key, 0.0), reverse=True)
        if len(ordered) > top_k:
            ordered = ordered[:top_k]
        return CandidatePipelineResult(candidates=ordered, rerank_latency=0.0, sort_key=sort_key)

    monkeypatch.setattr(toolkit, "process_candidates", _passthrough)


def test_bm25_strategy_produces_ranked_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _make_run(model_type=ModelType.BM25)
    test_units = [TranslationUnit("hello", "world", {})]
    context = _make_context(run, translation_units=[], test_units=test_units)
    toolkit = StrategyToolkit()

    monkeypatch.setattr(
        toolkit,
        "query_bm25_topk",
        lambda **_: [
            {"source": "doc-b", "target": "tb", "bm25_score": 0.2},
            {"source": "doc-a", "target": "ta", "bm25_score": 0.9},
        ],
    )
    _patch_process_candidates(toolkit, monkeypatch)

    strategy = Bm25Strategy(toolkit)
    outputs = strategy.run(context)

    assert len(outputs.rows) == 2
    assert outputs.rows[0]["matched_source"] == "doc-a"
    assert outputs.metrics["pipeline"] == "bm25"


def test_bm25_strategy_raises_when_weaviate_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _make_run(model_type=ModelType.BM25)
    test_units = [TranslationUnit("hello", "world", {})]
    context = _make_context(run, translation_units=[], test_units=test_units, client=None, inject_client=False)
    toolkit = StrategyToolkit()

    def _explode(**_: object) -> None:
        raise ConfigError("BM25 query failed")

    monkeypatch.setattr(toolkit, "query_bm25_topk", _explode)

    strategy = Bm25Strategy(toolkit)
    with pytest.raises(ConfigError):
        strategy.run(context)


def test_fuzzy_bm25_hybrid_combines_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _make_run(model_type=ModelType.FUZZY)
    translation_units = [
        TranslationUnit("foo", "bar", {}),
        TranslationUnit("baz", "qux", {}),
    ]
    test_units = [TranslationUnit("foo", "ref", {})]
    context = _make_context(run, translation_units=translation_units, test_units=test_units)
    toolkit = StrategyToolkit()

    monkeypatch.setattr(
        toolkit,
        "query_bm25_topk",
        lambda **_: [
            {"source": "foo", "target": "bar", "bm25_score": 0.7},
            {"source": "baz", "target": "qux", "bm25_score": 0.4},
        ],
    )

    def _process(**kwargs):
        candidates = kwargs["candidates"]
        return CandidatePipelineResult(candidates=candidates, rerank_latency=0.0, sort_key=kwargs["base_sort_key"])

    monkeypatch.setattr(toolkit, "process_candidates", _process)

    strategy = FuzzyBm25HybridStrategy(toolkit)
    outputs = strategy.run(context)

    assert outputs.rows, "hybrid strategy should emit rows"
    assert outputs.metrics["pipeline"].startswith("levenshtein+bm25")


def test_semantic_bm25_hybrid_uses_stubbed_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    retrieval = RetrievalConfig(top_k=2, candidate_pool_size=3)
    run = _make_run(model_type=ModelType.TRANSFORMER, loader="hf", retrieval=retrieval)
    test_units = [TranslationUnit("hello world", "ref", {})]
    context = _make_context(run, translation_units=[], test_units=test_units, client=object())
    toolkit = StrategyToolkit()

    def _fake_encoders(**_: object) -> tuple[Callable[[Sequence[str]], np.ndarray], Callable[[str], np.ndarray]]:
        def encode_docs(texts: Sequence[str]) -> np.ndarray:
            return np.zeros((len(texts), 2), dtype=np.float32)

        def encode_query(_: str) -> np.ndarray:
            return np.ones(2, dtype=np.float32)

        return encode_docs, encode_query

    monkeypatch.setattr(toolkit, "build_hf_embedding_functions", _fake_encoders)
    monkeypatch.setattr(
        toolkit,
        "query_weaviate_candidates",
        lambda **_: [
            {"source": "s-semantic", "target": "t-semantic", "semantic_score": 0.8, "semantic_normalized_score": 0.9},
        ],
    )
    monkeypatch.setattr(
        toolkit,
        "query_bm25_topk",
        lambda **_: [
            {"source": "s-bm25", "target": "t-bm25", "bm25_score": 0.7, "bm25_normalized_score": 0.8},
        ],
    )
    _patch_process_candidates(toolkit, monkeypatch)

    strategy = SemanticBm25HybridStrategy(toolkit)
    outputs = strategy.run(context)

    assert outputs.rows
    assert outputs.rows[0]["fusion_weights"]
    assert outputs.metrics["pipeline"].startswith("semantic+bm25")


def test_levenshtein_strategy_generates_scores() -> None:
    run = _make_run(model_type=ModelType.FUZZY)
    translation_units = [
        TranslationUnit("foo", "bar", {}),
        TranslationUnit("baz", "qux", {}),
    ]
    test_units = [TranslationUnit("foo", "ref", {})]
    context = _make_context(run, translation_units=translation_units, test_units=test_units)
    strategy = LevenshteinStrategy(StrategyToolkit())

    outputs = strategy.run(context)
    assert outputs.rows
    assert outputs.rows[0]["retrieval_method"].startswith("levenshtein")


def test_transformer_cosine_strategy_queries_stubbed_weaviate(monkeypatch: pytest.MonkeyPatch) -> None:
    retrieval = RetrievalConfig(top_k=2, candidate_pool_size=2)
    run = _make_run(model_type=ModelType.TRANSFORMER, loader="hf", retrieval=retrieval)
    translation_units = [TranslationUnit("unit a", "target", {})]
    test_units = [TranslationUnit("query text", "ref", {})]
    context = _make_context(run, translation_units=translation_units, test_units=test_units, client=object())
    toolkit = StrategyToolkit()

    def _fake_encoders(**_: object) -> tuple[Callable[[Sequence[str]], np.ndarray], Callable[[str], np.ndarray]]:
        def encode_docs(texts: Sequence[str]) -> np.ndarray:
            return np.zeros((len(texts), 2), dtype=np.float32)

        def encode_query(_: str) -> np.ndarray:
            return np.array([0.5, 0.5], dtype=np.float32)

        return encode_docs, encode_query

    monkeypatch.setattr(toolkit, "build_hf_embedding_functions", _fake_encoders)
    monkeypatch.setattr(
        toolkit,
        "query_weaviate_candidates",
        lambda **_: [
            {"source": "doc-a", "target": "ta", "semantic_score": 0.4},
            {"source": "doc-b", "target": "tb", "semantic_score": 0.9},
        ],
    )
    _patch_process_candidates(toolkit, monkeypatch)

    strategy = TransformerCosineStrategy(toolkit)
    outputs = strategy.run(context)

    assert len(outputs.rows) == 2
    assert outputs.metrics["pipeline"].startswith("semantic")


def test_pensieve_strategy_emits_rows_with_stubbed_retriever(monkeypatch: pytest.MonkeyPatch) -> None:
    pensieve_cfg = PensieveConfig(
        tm_directory=Path("outputs/pensieve/sample_tm.pentm"),
        source_language="en-US",
        target_language="es-ES",
    )
    run = _make_run(model_type=ModelType.FUZZY, pensieve_cfg=pensieve_cfg)
    test_units = [TranslationUnit("how are you", "ref", {})]
    context = _make_context(run, translation_units=[], test_units=test_units)

    class _StubRetriever:
        def __init__(self, **kwargs):
            self.max_hits = kwargs["max_hits"]

        def index(self, units):
            return None

        def retrieve(self, query, top_k):
            return [
                RetrievedUnit(unit=TranslationUnit("hello there", "hola", {}), score=96.0, method="okapi-pensieve"),
            ]

    monkeypatch.setattr(
        "tm_retrieval.experiments.strategies.pensieve_fuzzy.PensieveRetriever",
        lambda **kwargs: _StubRetriever(**kwargs),
    )
    toolkit = StrategyToolkit()
    _patch_process_candidates(toolkit, monkeypatch)

    strategy = PensieveFuzzyStrategy(toolkit)
    outputs = strategy.run(context)

    assert outputs.rows
    assert outputs.rows[0]["retrieval_method"].startswith("pensieve")


def test_fuzzy_router_prefers_pensieve_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    pensieve_cfg = PensieveConfig(
        tm_directory=Path("outputs/pensieve/sample_tm.pentm"),
        source_language="en-US",
        target_language="es-ES",
    )
    run = _make_run(model_type=ModelType.FUZZY, pensieve_cfg=pensieve_cfg)
    test_units = [TranslationUnit("stub", "ref", {})]
    context = _make_context(run, translation_units=[], test_units=test_units)

    called = {}

    def _mock_run(self, ctx):
        called["pensieve"] = True
        return RunOutputs(rows=[{"matched_source": "pensieve"}], metrics={})

    monkeypatch.setattr(PensieveFuzzyStrategy, "run", _mock_run, raising=False)

    router = FuzzyStrategyRouter(StrategyToolkit())
    router.run(context)

    assert called["pensieve"] is True


def test_fuzzy_router_falls_back_to_levenshtein(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _make_run(model_type=ModelType.FUZZY)
    translation_units = [TranslationUnit("a", "b", {})]
    test_units = [TranslationUnit("c", "d", {})]
    context = _make_context(run, translation_units=translation_units, test_units=test_units)

    called = {}

    def _mock_run(self, ctx):
        called["lev"] = True
        return RunOutputs(rows=[], metrics={})

    monkeypatch.setattr(LevenshteinStrategy, "run", _mock_run, raising=False)

    router = FuzzyStrategyRouter(StrategyToolkit())
    router.run(context)

    assert called["lev"] is True
