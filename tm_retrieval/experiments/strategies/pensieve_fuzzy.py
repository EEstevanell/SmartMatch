"""Pensieve-powered fuzzy retrieval strategy."""

from __future__ import annotations

import time
from contextlib import nullcontext
from datetime import datetime, timezone

from tm_retrieval.config import ConfigError
from tm_retrieval.retrievers.pensieve import PensieveRetriever, PensieveUnavailableError

from ..core import BaseRunStrategy, RunContext, RunOutputs
from ..toolkit import QueryStatsTracker, ResultBuilderConfig, StrategyToolkit


class PensieveFuzzyStrategy(BaseRunStrategy):
    """Retrieval strategy that delegates fuzzy search to Okapi's Pensieve engine."""

    name = "pensieve"

    def __init__(self, toolkit: StrategyToolkit) -> None:
        self._toolkit = toolkit

    def run(self, context: RunContext) -> RunOutputs:
        pensieve_cfg = getattr(context.run.experiment, "pensieve", None)
        if pensieve_cfg is None:
            raise ConfigError("Pensieve strategy selected but pensieve settings are missing in the experiment.")

        run = context.run
        test_units = context.test_units
        logger = context.logger
        retrieval_cfg = context.retrieval
        telemetry = getattr(context, "telemetry", None)

        def track_phase(name: str):
            return telemetry.track_phase(name) if telemetry else nullcontext()

        if pensieve_cfg.max_hits < retrieval_cfg.top_k:
            raise ConfigError(
                f"pensieve.max_hits ({pensieve_cfg.max_hits}) must be >= retrieval.top_k ({retrieval_cfg.top_k})."
            )

        try:
            retriever = PensieveRetriever(
                tm_directory=pensieve_cfg.tm_directory,
                source_language=pensieve_cfg.source_language,
                target_language=pensieve_cfg.target_language,
                threshold=pensieve_cfg.threshold,
                max_hits=pensieve_cfg.max_hits,
                okapi_home=pensieve_cfg.okapi_home,
                use_server=pensieve_cfg.use_server,
                server_url=pensieve_cfg.server_url,
            )
            retriever.index([])
        except PensieveUnavailableError as exc:
            raise ConfigError(str(exc)) from exc

        if not test_units:
            raise ConfigError("No test units available for Pensieve retrieval.")

        apply_reranker = retrieval_cfg.reranker is not None
        pipeline_label = "pensieve->reranker" if apply_reranker else "pensieve"
        pool_size = min(pensieve_cfg.max_hits, retrieval_cfg.candidate_limit())
        top_k = max(1, retrieval_cfg.top_k)

        logger.info(
            "Running Pensieve retrieval from '%s' (top_k=%d, pool=%d, reranker=%s).",
            pensieve_cfg.tm_directory,
            top_k,
            pool_size,
            "yes" if apply_reranker else "no",
        )

        rows: list[dict[str, object]] = []
        tracker = QueryStatsTracker()
        total_queries = len(test_units)
        progress_tick = max(1, total_queries // 20)
        progress_interval_seconds = 30.0
        overall_start = time.perf_counter()
        last_progress_log = overall_start
        builder = self._toolkit.build_result_builder(
            run=run,
            pipeline=pipeline_label,
            retrieval_method="pensieve_reranked" if apply_reranker else "pensieve",
            config=ResultBuilderConfig(include_collection_metadata=False),
        )

        for idx, test_unit in enumerate(test_units, start=1):
            prediction_started_at = datetime.now(timezone.utc)
            with track_phase("retrieval"):
                retrieval_start = time.perf_counter()
                results = retriever.retrieve(test_unit.source, pool_size)
            retrieval_elapsed = time.perf_counter() - retrieval_start

            candidates = [
                {"source": item.unit.source, "target": item.unit.target, "pensieve_score": float(item.score)}
                for item in results
            ]
            self._toolkit.normalize_method_scores(candidates, "pensieve_score", "pensieve_normalized_score")

            rerank_ctx = track_phase("rerank") if apply_reranker else nullcontext()
            with rerank_ctx:
                pipeline_result = self._toolkit.process_candidates(
                    query_text=test_unit.source,
                    candidates=candidates,
                    top_k=top_k,
                    base_sort_key="pensieve_score",
                    apply_reranker=apply_reranker,
                    reranker_cfg=retrieval_cfg.reranker,
                    logger=logger,
                )
            final_candidates = pipeline_result.candidates
            rerank_elapsed = pipeline_result.rerank_latency
            sort_key = pipeline_result.sort_key
            prediction_finished_at = datetime.now(timezone.utc)

            row_context = builder.prepare_context(
                test_unit=test_unit,
                prediction_started_at=prediction_started_at,
                prediction_finished_at=prediction_finished_at,
                retrieval_latency=retrieval_elapsed,
                rerank_latency=rerank_elapsed,
                total_latency=retrieval_elapsed + rerank_elapsed,
                candidate_pool_size=pool_size,
                available_candidates=len(candidates),
                top_k=top_k,
            )

            if not final_candidates:
                extra = {"pensieve_score": "", "pensieve_normalized_score": ""}
                if apply_reranker and retrieval_cfg.reranker is not None:
                    extra["reranker_model"] = retrieval_cfg.reranker.model_name
                    extra["reranker_score"] = ""
                rows.append(row_context.empty_row(extra_fields=extra))
            else:
                for rank, candidate in enumerate(final_candidates, start=1):
                    extra = {
                        "pensieve_score": self._toolkit.maybe_round(candidate.get("pensieve_score")),
                        "pensieve_normalized_score": self._toolkit.maybe_round(
                            candidate.get("pensieve_normalized_score")
                        ),
                    }
                    if apply_reranker and retrieval_cfg.reranker is not None:
                        extra["reranker_model"] = retrieval_cfg.reranker.model_name
                        extra["reranker_score"] = self._toolkit.maybe_round(candidate.get("reranker_score"))
                    rows.append(
                        row_context.candidate_row(
                            candidate=candidate,
                            rank=rank,
                            score_key=sort_key,
                            extra_fields=extra,
                        )
                    )

            tracker.record(retrieval_elapsed, rerank_elapsed, retrieval_elapsed + rerank_elapsed, len(final_candidates))

            now = time.perf_counter()
            if (
                idx % progress_tick == 0
                or idx == total_queries
                or (now - last_progress_log) >= progress_interval_seconds
            ):
                elapsed = now - overall_start
                rate = idx / elapsed if elapsed > 0 else 0.0
                logger.info(
                    "Pensieve inference progress: %d/%d (%.1f%%) | %.2f queries/sec",
                    idx,
                    total_queries,
                    (idx / total_queries) * 100.0,
                    rate,
                )
                last_progress_log = now

        metrics = self._toolkit.compose_run_metrics(
            run=run,
            top_k=top_k,
            candidate_pool_size=pool_size,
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
