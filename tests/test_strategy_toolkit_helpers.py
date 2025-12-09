"""Unit tests for shared strategy helpers."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tm_retrieval.config import ConfigError
from tm_retrieval.dataset import TranslationUnit
from tm_retrieval.experiments.config import (
    DatasetLocations,
    ExperimentDefinition,
    ExperimentRun,
    MatchingMode,
    ModelConfig,
    ModelType,
    RetrievalConfig,
    RerankerConfig,
    VectorStoreConfig,
)
from tm_retrieval.experiments.toolkit import (
    QueryStatsTracker,
    ResultBuilder,
    ResultBuilderConfig,
    StrategyToolkit,
)


def _build_run() -> ExperimentRun:
    model = ModelConfig(type=ModelType.BM25, name="bm25")
    dataset = DatasetLocations(
        translation_memories_path=Path("tm.csv"),
        test_data_path=Path("test.csv"),
        output_path=Path("outputs"),
    )
    vector_store = VectorStoreConfig(url="http://localhost:8080", collection_name="TestCollection", vectorizer="none")
    retrieval = RetrievalConfig(top_k=3)
    experiment = ExperimentDefinition(
        name="demo",
        model=model,
        matching_mode=MatchingMode.STANDARD,
        data=dataset,
        vector_store=vector_store,
        retrieval=retrieval,
        seeds=(1,),
    )
    return ExperimentRun(experiment=experiment, seed=7)


def test_process_candidates_without_reranker_sorts_and_limits() -> None:
    toolkit = StrategyToolkit()
    logger = logging.getLogger(__name__)
    candidates = [
        {"source": "a", "target": "ta", "score": 0.2},
        {"source": "b", "target": "tb", "score": 0.8},
        {"source": "c", "target": "tc", "score": 0.5},
    ]

    result = toolkit.process_candidates(
        query_text="hello",
        candidates=candidates,
        top_k=2,
        base_sort_key="score",
        apply_reranker=False,
        reranker_cfg=None,
        logger=logger,
    )

    assert result.sort_key == "score"
    assert result.rerank_latency == 0.0
    assert [item["source"] for item in result.candidates] == ["b", "c"]


def test_process_candidates_with_reranker_invokes_helper(monkeypatch) -> None:
    toolkit = StrategyToolkit()
    logger = logging.getLogger(__name__)
    reranker_cfg = RerankerConfig(model_name="cross-encoder")

    def _fake_apply_reranker(**_: object):
        scores = [
            {"source": "x", "target": "tx", "reranker_score": 0.4},
            {"source": "y", "target": "ty", "reranker_score": 0.9},
        ]
        return scores, 0.33

    monkeypatch.setattr(toolkit, "apply_reranker", _fake_apply_reranker)

    result = toolkit.process_candidates(
        query_text="foo",
        candidates=[{"source": "x", "target": "tx"}, {"source": "y", "target": "ty"}],
        top_k=2,
        base_sort_key="score",
        apply_reranker=True,
        reranker_cfg=reranker_cfg,
        logger=logger,
    )

    assert result.sort_key == "reranker_score"
    assert pytest.approx(result.rerank_latency, rel=0, abs=1e-6) == 0.33
    assert [item["source"] for item in result.candidates] == ["y", "x"]


def test_process_candidates_requires_config_when_reranking() -> None:
    toolkit = StrategyToolkit()
    logger = logging.getLogger(__name__)

    with pytest.raises(ConfigError):
        toolkit.process_candidates(
            query_text="foo",
            candidates=[{"source": "a", "target": "ta"}],
            top_k=1,
            base_sort_key="score",
            apply_reranker=True,
            reranker_cfg=None,
            logger=logger,
        )


def test_result_builder_default_configuration_emits_expected_fields() -> None:
    run = _build_run()
    builder = ResultBuilder(run=run, pipeline="bm25", retrieval_method="bm25")
    unit = TranslationUnit(source="hello", target="world", metadata={})
    now = datetime.now(timezone.utc)
    ctx = builder.prepare_context(
        test_unit=unit,
        prediction_started_at=now,
        prediction_finished_at=now,
        retrieval_latency=0.12,
        rerank_latency=0.01,
        total_latency=0.13,
        candidate_pool_size=5,
        available_candidates=4,
        top_k=3,
    )
    row = ctx.candidate_row(candidate={"source": "match", "target": "tt", "score": 0.42}, rank=1, score_key="score")

    assert row["matched_source"] == "match"
    assert row["pipeline"] == "bm25"
    assert row["retrieval_method"] == "bm25"
    assert row["collection_name"] == run.collection_name
    assert "prediction_latency_ms" in row
    assert row["score"] == pytest.approx(0.42, rel=0, abs=1e-6)


def test_result_builder_custom_configuration_omits_optional_fields() -> None:
    run = _build_run()
    config = ResultBuilderConfig(
        rank_field="candidate_rank",
        end_timestamp_field="prediction_completed_at",
        total_latency_field="total_latency_seconds",
        include_latency_ms=False,
        include_pipeline=False,
        include_retrieval_method=False,
        include_candidate_pool_size=False,
        include_available_candidates=False,
        include_top_k=False,
        include_collection_metadata=False,
        round_latencies=False,
        score_round_digits=None,
    )
    builder = ResultBuilder(run=run, pipeline=None, retrieval_method=None, config=config)
    unit = TranslationUnit(source="hi", target="there", metadata={})
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    end = datetime(2024, 1, 1, 0, 0, 1, tzinfo=timezone.utc)
    ctx = builder.prepare_context(
        test_unit=unit,
        prediction_started_at=start,
        prediction_finished_at=end,
        retrieval_latency=0.5,
        rerank_latency=0.0,
        total_latency=0.5,
    )
    row = ctx.empty_row(extra_fields={"notes": "no_matches"})

    assert "pipeline" not in row
    assert "retrieval_method" not in row
    assert "candidate_pool_size" not in row
    assert "collection_name" not in row
    assert row["candidate_rank"] == 0
    assert row["total_latency_seconds"] == 0.5
    assert "retrieval_latency_ms" not in row
    assert row["notes"] == "no_matches"


def test_query_stats_tracker_records_metrics() -> None:
    tracker = QueryStatsTracker()
    tracker.record(0.1, 0.0, 0.1, 0)
    tracker.record(0.2, 0.05, 0.25, 3)

    assert tracker.retrieval_latencies == [0.1, 0.2]
    assert tracker.rerank_latencies == [0.05]
    assert tracker.total_latencies == [0.1, 0.25]
    assert tracker.results_per_query == [0, 3]


def test_query_bm25_topk_raises_on_client_failure() -> None:
    run = _build_run()
    toolkit = StrategyToolkit()
    logger = logging.getLogger(__name__)

    class BrokenQuery:
        def get(self, *_: object, **__: object) -> None:
            raise RuntimeError("boom")

    class BrokenClient:
        def __init__(self) -> None:
            self.query = BrokenQuery()

    with pytest.raises(ConfigError):
        toolkit.query_bm25_topk(
            client=BrokenClient(),
            run=run,
            query_text="hello",
            top_k=2,
            logger=logger,
        )
