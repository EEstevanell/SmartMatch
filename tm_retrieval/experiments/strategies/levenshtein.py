"""Levenshtein-only retrieval strategy."""

from __future__ import annotations

import time
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import List

from tm_retrieval.config import ConfigError
from tm_retrieval.dataset import TranslationUnit
from tm_retrieval.retrievers.levenshtein import LevenshteinRetriever

from ..core import BaseRunStrategy, RunContext, RunOutputs
from ..toolkit import QueryStatsTracker, ResultBuilderConfig, StrategyToolkit


class LevenshteinStrategy(BaseRunStrategy):
    """Exact/fuzzy matching over translation units using RapidFuzz processors."""

    name = "levenshtein"

    def __init__(self, toolkit: StrategyToolkit) -> None:
        self._toolkit = toolkit

    def run(self, context: RunContext) -> RunOutputs:
        run = context.run
        translation_units = context.translation_units
        test_units = context.test_units
        logger = context.logger
        retrieval_cfg = context.retrieval
        telemetry = getattr(context, "telemetry", None)

        def track_phase(name: str):
            return telemetry.track_phase(name) if telemetry else nullcontext()

        if not translation_units:
            raise ConfigError("Levenshtein retrieval requires translation memories to be loaded.")

        raw_processor = (run.experiment.model.name or "WRatio").strip()
        processor_map = {
            "rapidfuzz-default": "WRatio",
            "wratio": "WRatio",
        }
        processor = processor_map.get(raw_processor.lower(), raw_processor)
        retriever = LevenshteinRetriever(processor=processor)
        with track_phase("indexing"):
            retriever.index(translation_units)

        total_queries = len(test_units)
        pipeline_label = "levenshtein"
        apply_reranker = retrieval_cfg.reranker is not None
        reranker_cfg = retrieval_cfg.reranker
        if apply_reranker:
            pipeline_label = "levenshtein->reranker"

        if total_queries == 0:
            logger.warning("No test units available for retrieval.")
            metrics = self._toolkit.compose_run_metrics(
                run=run,
                top_k=max(1, retrieval_cfg.top_k),
                candidate_pool_size=retrieval_cfg.candidate_limit(),
                total_queries=0,
                retrieval_latencies=[],
                rerank_latencies=[],
                total_latencies=[],
                index_time_seconds=0.0,
                pipeline=pipeline_label,
                query_embedding_dim=0,
                index_performed=False,
                results_per_query=[],
            )
            return RunOutputs(rows=[], metrics=metrics)

        logger.info(
            "Running Levenshtein retrieval with processor='%s' (top_k=%d, pool=%d, reranker=%s).",
            processor,
            retrieval_cfg.top_k,
            retrieval_cfg.candidate_limit(),
            "yes" if apply_reranker else "no",
        )

        rows: List[dict[str, object]] = []
        tracker = QueryStatsTracker()

        progress_tick = max(1, total_queries // 20)
        overall_start = time.perf_counter()
        pool_size = retrieval_cfg.candidate_limit()
        top_k = max(1, retrieval_cfg.top_k)

        builder = self._toolkit.build_result_builder(
            run=run,
            pipeline=pipeline_label,
            retrieval_method="levenshtein_reranked" if apply_reranker else "levenshtein",
            config=ResultBuilderConfig(include_collection_metadata=False),
        )

        for idx, test_unit in enumerate(test_units, start=1):
            prediction_started_at = datetime.now(timezone.utc)
            retrieval_start = time.perf_counter()
            with track_phase("retrieval"):
                results = retriever.retrieve(test_unit.source, pool_size)
            retrieval_elapsed = time.perf_counter() - retrieval_start

            candidates: List[dict[str, object]] = [
                {
                    "source": result.unit.source,
                    "target": result.unit.target,
                    "levenshtein_score": float(result.score),
                }
                for result in results
            ]
            self._toolkit.normalize_method_scores(candidates, "levenshtein_score", "levenshtein_normalized_score")

            rerank_ctx = track_phase("rerank") if apply_reranker else nullcontext()
            with rerank_ctx:
                pipeline_result = self._toolkit.process_candidates(
                    query_text=test_unit.source,
                    candidates=candidates,
                    top_k=top_k,
                    base_sort_key="levenshtein_score",
                    apply_reranker=apply_reranker,
                    reranker_cfg=reranker_cfg,
                    logger=logger,
                )
            final_candidates = pipeline_result.candidates
            rerank_elapsed = pipeline_result.rerank_latency
            sort_key = pipeline_result.sort_key
            results_count = len(final_candidates)

            prediction_finished_at = datetime.now(timezone.utc)
            total_elapsed = retrieval_elapsed + rerank_elapsed
            available_candidates = len(candidates)
            row_context = builder.prepare_context(
                test_unit=test_unit,
                prediction_started_at=prediction_started_at,
                prediction_finished_at=prediction_finished_at,
                retrieval_latency=retrieval_elapsed,
                rerank_latency=rerank_elapsed,
                total_latency=total_elapsed,
                candidate_pool_size=pool_size,
                available_candidates=available_candidates,
                top_k=top_k,
            )

            if not final_candidates:
                extra_fields: dict[str, object] = {
                    "levenshtein_score": "",
                    "levenshtein_normalized_score": "",
                }
                if apply_reranker and reranker_cfg is not None:
                    extra_fields["reranker_model"] = reranker_cfg.model_name
                    extra_fields["reranker_score"] = ""
                rows.append(row_context.empty_row(extra_fields=extra_fields))
            else:
                for rank, candidate in enumerate(final_candidates, start=1):
                    extra_fields = {
                        "levenshtein_score": self._toolkit.maybe_round(candidate.get("levenshtein_score")),
                        "levenshtein_normalized_score": self._toolkit.maybe_round(
                            candidate.get("levenshtein_normalized_score")
                        ),
                    }
                    if apply_reranker:
                        if reranker_cfg is not None:
                            extra_fields["reranker_model"] = reranker_cfg.model_name
                        extra_fields["reranker_score"] = self._toolkit.maybe_round(candidate.get("reranker_score"))
                    rows.append(
                        row_context.candidate_row(
                            candidate=candidate,
                            rank=rank,
                            score_key=sort_key,
                            extra_fields=extra_fields,
                        )
                    )

            tracker.record(retrieval_elapsed, rerank_elapsed, total_elapsed, results_count)

            if idx % progress_tick == 0 or idx == total_queries:
                elapsed = time.perf_counter() - overall_start
                rate = idx / elapsed if elapsed > 0 else 0.0
                logger.info(
                    "Levenshtein inference progress: %d/%d (%.1f%%) | %.2f queries/sec",
                    idx,
                    total_queries,
                    (idx / total_queries) * 100.0,
                    rate,
                )

        metrics = self._toolkit.compose_run_metrics(
            run=run,
            top_k=top_k,
            candidate_pool_size=retrieval_cfg.candidate_limit(),
            total_queries=total_queries,
            retrieval_latencies=tracker.retrieval_latencies,
            rerank_latencies=tracker.rerank_latencies,
            total_latencies=tracker.total_latencies,
            index_time_seconds=0.0,
            pipeline=pipeline_label,
            query_embedding_dim=0,
            index_performed=False,
            results_per_query=tracker.results_per_query,
        )
        return RunOutputs(rows=rows, metrics=metrics)
