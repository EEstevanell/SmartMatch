"""BM25-only retrieval strategy backed by Weaviate inverted indexes."""

from __future__ import annotations

import time
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import List

import weaviate

from tm_retrieval.config import ConfigError

from ..core import BaseRunStrategy, RunContext, RunOutputs
from ..toolkit import QueryStatsTracker, StrategyToolkit


class Bm25Strategy(BaseRunStrategy):
    """BM25 retriever with optional reranking."""

    name = "bm25"

    def __init__(self, toolkit: StrategyToolkit) -> None:
        self._toolkit = toolkit

    def run(self, context: RunContext) -> RunOutputs:
        run = context.run
        translation_units = list(context.translation_units)
        test_units = context.test_units
        status = context.collection_status
        logger = context.logger
        retrieval_cfg = context.retrieval
        telemetry = getattr(context, "telemetry", None)

        def track_phase(name: str):
            return telemetry.track_phase(name) if telemetry else nullcontext()

        vector_store_url = (run.experiment.vector_store.url or "").strip()
        if not vector_store_url:
            raise ConfigError("vector_store.url is required for BM25 retrieval.")

        client = status.client
        if client is None:
            try:
                client = weaviate.Client(url=vector_store_url)
            except Exception as exc:  # pragma: no cover - network guard
                raise ConfigError(f"Unable to connect to Weaviate at {run.experiment.vector_store.url}: {exc}") from exc
            status.client = client

        if not hasattr(client, "query") or not hasattr(client, "schema"):
            raise ConfigError("BM25 retrieval requires a valid Weaviate client; no query/schema API was found.")

        need_seeding = not status.exists or status.object_count == 0
        index_time_seconds = 0.0
        if need_seeding:
            if not translation_units:
                raise ConfigError("Translation memories are required to seed the BM25 Weaviate collection.")
            logger.info(
                "Seeding Weaviate collection '%s' for BM25 retrieval with %d units.",
                run.collection_name,
                len(translation_units),
            )
            with track_phase("indexing"):
                index_started_at = time.perf_counter()
                self._toolkit.seed_bm25_collection(run, client, translation_units, logger, reset=status.exists)
                index_time_seconds = time.perf_counter() - index_started_at
            status.exists = True
            status.object_count = len(translation_units)
            translation_units = []
        else:
            logger.info(
                "Using existing BM25 collection '%s' with %d objects.",
                run.collection_name,
                status.object_count,
            )

        total_queries = len(test_units)
        pipeline_label = "bm25"
        apply_reranker = retrieval_cfg.reranker is not None
        reranker_cfg = retrieval_cfg.reranker
        if apply_reranker:
            pipeline_label = "bm25->reranker"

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
                index_time_seconds=index_time_seconds,
                pipeline=pipeline_label,
                query_embedding_dim=0,
                index_performed=need_seeding,
                results_per_query=[],
            )
            return RunOutputs(rows=[], metrics=metrics)

        logger.info(
            "Running BM25 retrieval against collection '%s' with %d indexed objects (top_k=%d, pool=%d, reranker=%s).",
            run.collection_name,
            status.object_count,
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
            retrieval_method="bm25_reranked" if apply_reranker else "bm25",
        )

        for idx, test_unit in enumerate(test_units, start=1):
            prediction_started_at = datetime.now(timezone.utc)
            retrieval_start = time.perf_counter()
            query = test_unit.source.strip()
            with track_phase("retrieval"):
                candidates = self._toolkit.query_bm25_topk(
                    client=client,
                    run=run,
                    query_text=query,
                    top_k=pool_size,
                    logger=logger,
                )
            retrieval_elapsed = time.perf_counter() - retrieval_start

            self._toolkit.normalize_method_scores(candidates, "bm25_score", "bm25_normalized_score")

            rerank_ctx = track_phase("rerank") if apply_reranker else nullcontext()
            with rerank_ctx:
                pipeline_result = self._toolkit.process_candidates(
                    query_text=test_unit.source,
                    candidates=candidates,
                    top_k=top_k,
                    base_sort_key="bm25_score",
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
                extra_fields: dict[str, object] = {"bm25_score": ""}
                if apply_reranker and reranker_cfg is not None:
                    extra_fields["reranker_model"] = reranker_cfg.model_name
                    extra_fields["reranker_score"] = ""
                rows.append(row_context.empty_row(extra_fields=extra_fields))
            else:
                for rank, candidate in enumerate(final_candidates, start=1):
                    extra_fields = {
                        "bm25_score": self._toolkit.maybe_round(candidate.get("bm25_score")),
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
                elapsed_total = time.perf_counter() - overall_start
                rate = idx / elapsed_total if elapsed_total > 0 else 0.0
                logger.info(
                    "BM25 inference progress: %d/%d (%.1f%%) | %.2f queries/sec",
                    idx,
                    total_queries,
                    (idx / total_queries) * 100.0,
                    rate,
                )

        metrics = self._toolkit.compose_run_metrics(
            run=run,
            top_k=top_k,
            candidate_pool_size=pool_size,
            total_queries=total_queries,
            retrieval_latencies=tracker.retrieval_latencies,
            rerank_latencies=tracker.rerank_latencies,
            total_latencies=tracker.total_latencies,
            index_time_seconds=index_time_seconds,
            pipeline=pipeline_label,
            query_embedding_dim=0,
            index_performed=need_seeding,
            results_per_query=tracker.results_per_query,
        )
        return RunOutputs(rows=rows, metrics=metrics)
