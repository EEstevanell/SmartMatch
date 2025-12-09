"""Hybrid fuzzy (Levenshtein) + BM25 retrieval strategy."""

from __future__ import annotations

import time
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import List

import numpy as np
import weaviate

from tm_retrieval.config import ConfigError
from tm_retrieval.retrievers.levenshtein import LevenshteinRetriever

from ..core import BaseRunStrategy, RunContext, RunOutputs
from ..toolkit import QueryStatsTracker, StrategyToolkit


class FuzzyBm25HybridStrategy(BaseRunStrategy):
    """Hybrid strategy combining fuzzy matches with BM25 scores."""

    name = "fuzzy_bm25_hybrid"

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

        if not translation_units:
            raise ConfigError("Hybrid retrieval requires translation memories to be loaded.")

        raw_processor = (run.experiment.model.name or "WRatio").strip()
        processor_map = {
            "rapidfuzz-default": "WRatio",
            "wratio": "WRatio",
        }
        processor = processor_map.get(raw_processor.lower(), raw_processor)
        retriever = LevenshteinRetriever(processor=processor)
        with track_phase("indexing"):
            retriever.index(translation_units)

        client = status.client
        if client is None:
            try:
                client = weaviate.Client(url=run.experiment.vector_store.url)
            except Exception as exc:  # pragma: no cover - network guard
                raise ConfigError(f"Unable to connect to Weaviate at {run.experiment.vector_store.url}: {exc}") from exc
            status.client = client

        need_seeding = not status.exists or status.object_count == 0
        index_time_seconds = 0.0
        if need_seeding:
            logger.info(
                "Seeding BM25 collection '%s' before hybrid retrieval.",
                run.collection_name,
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
                "Using existing BM25 collection '%s' with %d objects for hybrid retrieval.",
                run.collection_name,
                status.object_count,
            )

        total_queries = len(test_units)
        if total_queries == 0:
            logger.warning("No test units available for hybrid retrieval.")
            metrics = self._toolkit.compose_run_metrics(
                run=run,
                top_k=max(1, retrieval_cfg.top_k),
                candidate_pool_size=retrieval_cfg.candidate_limit(),
                total_queries=0,
                retrieval_latencies=[],
                rerank_latencies=[],
                total_latencies=[],
                index_time_seconds=index_time_seconds,
                pipeline="levenshtein+bm25",
                query_embedding_dim=0,
                index_performed=need_seeding,
                results_per_query=[],
            )
            return RunOutputs(rows=[], metrics=metrics)

        logger.info(
            "Running hybrid Levenshtein+BM25 retrieval (top_k=%d, pool=%d, reranker=%s).",
            retrieval_cfg.top_k,
            retrieval_cfg.candidate_limit(),
            "yes" if retrieval_cfg.reranker else "no",
        )

        rows: List[dict[str, object]] = []
        tracker = QueryStatsTracker()

        progress_tick = max(1, total_queries // 20)
        overall_start = time.perf_counter()
        pool_size = retrieval_cfg.candidate_limit()
        top_k = max(1, retrieval_cfg.top_k)

        weights_defined = retrieval_cfg.has_fusion_weights()

        def method_weight(name: str) -> float:
            weight = retrieval_cfg.weight_for(name)
            if weight > 0:
                return weight
            return 1.0 if not weights_defined else 0.0

        base_weights = {
            "levenshtein": method_weight("levenshtein"),
            "bm25": method_weight("bm25"),
        }
        if all(weight <= 0 for weight in base_weights.values()):
            base_weights = {"levenshtein": 1.0, "bm25": 1.0}
        fusion_summary = ";".join(
            f"{method}:{self._toolkit.maybe_round(weight)}" for method, weight in base_weights.items() if weight > 0
        )

        apply_reranker = retrieval_cfg.reranker is not None
        reranker_cfg = retrieval_cfg.reranker
        pipeline_label = "levenshtein+bm25"
        if apply_reranker:
            pipeline_label = "levenshtein+bm25->reranker"
        builder = self._toolkit.build_result_builder(
            run=run,
            pipeline=pipeline_label,
            retrieval_method="hybrid_reranked" if apply_reranker else "hybrid",
            base_metadata={"fusion_weights": fusion_summary},
        )

        for idx, test_unit in enumerate(test_units, start=1):
            prediction_started_at = datetime.now(timezone.utc)
            retrieval_start = time.perf_counter()

            with track_phase("retrieval"):
                lev_results = retriever.retrieve(test_unit.source, pool_size)
                lev_candidates = [
                    {
                        "source": result.unit.source,
                        "target": result.unit.target,
                        "levenshtein_score": float(result.score),
                    }
                    for result in lev_results
                ]
                self._toolkit.normalize_method_scores(
                    lev_candidates, "levenshtein_score", "levenshtein_normalized_score"
                )

                bm25_candidates = self._toolkit.query_bm25_topk(
                    client=client,
                    run=run,
                    query_text=test_unit.source.strip(),
                    top_k=pool_size,
                    logger=logger,
                )
                self._toolkit.normalize_method_scores(bm25_candidates, "bm25_score", "bm25_normalized_score")

            retrieval_elapsed = time.perf_counter() - retrieval_start

            combined: dict[tuple[str, str], dict[str, object]] = {}

            def _accumulate(method: str, data: dict[str, object], normalized_key: str, score_key: str) -> None:
                key = (data.get("source", ""), data.get("target", ""))
                entry = combined.setdefault(
                    key,
                    {
                        "source": data.get("source", ""),
                        "target": data.get("target", ""),
                        "levenshtein_score": None,
                        "levenshtein_normalized_score": None,
                        "bm25_score": None,
                        "bm25_normalized_score": None,
                    },
                )
                entry[f"{method}_score"] = data.get(score_key)
                entry[f"{method}_normalized_score"] = data.get(normalized_key)

            for candidate in lev_candidates:
                _accumulate("levenshtein", candidate, "levenshtein_normalized_score", "levenshtein_score")
            for candidate in bm25_candidates:
                _accumulate("bm25", candidate, "bm25_normalized_score", "bm25_score")

            fused_candidates: List[dict[str, object]] = []
            for entry in combined.values():
                fused = 0.0
                total_weight = 0.0
                for method_name, weight in base_weights.items():
                    if weight <= 0:
                        continue
                    normalized_value = entry.get(f"{method_name}_normalized_score")
                    if isinstance(normalized_value, (int, float, np.floating)):
                        fused += weight * float(normalized_value)
                        total_weight += weight
                if total_weight <= 0:
                    fused_score = float(entry.get("levenshtein_normalized_score") or 0.0)
                else:
                    fused_score = fused / total_weight
                entry["fused_score"] = fused_score
                fused_candidates.append(entry)

            rerank_ctx = track_phase("rerank") if apply_reranker else nullcontext()
            with rerank_ctx:
                pipeline_result = self._toolkit.process_candidates(
                    query_text=test_unit.source,
                    candidates=fused_candidates,
                    top_k=top_k,
                    base_sort_key="fused_score",
                    apply_reranker=apply_reranker,
                    reranker_cfg=reranker_cfg,
                    logger=logger,
                )
            fused_candidates = pipeline_result.candidates
            rerank_elapsed = pipeline_result.rerank_latency
            sort_key = pipeline_result.sort_key

            results_count = len(fused_candidates)

            prediction_finished_at = datetime.now(timezone.utc)
            total_elapsed = retrieval_elapsed + rerank_elapsed
            available_candidates = len(combined)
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

            if not fused_candidates:
                extra_fields: dict[str, object] = {
                    "levenshtein_score": "",
                    "bm25_score": "",
                    "fused_score": "",
                }
                if apply_reranker and reranker_cfg is not None:
                    extra_fields["reranker_model"] = reranker_cfg.model_name
                    extra_fields["reranker_score"] = ""
                rows.append(row_context.empty_row(extra_fields=extra_fields))
                best_score = 0.0
                matched_source = ""
            else:
                best_score = float(fused_candidates[0].get(sort_key, 0.0))
                matched_source = fused_candidates[0].get("source", "")
                for rank, candidate in enumerate(fused_candidates, start=1):
                    extra_fields = {
                        "levenshtein_score": self._toolkit.maybe_round(candidate.get("levenshtein_score")),
                        "bm25_score": self._toolkit.maybe_round(candidate.get("bm25_score")),
                        "fused_score": self._toolkit.maybe_round(candidate.get("fused_score")),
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

            logger.debug(
                "Hybrid query #%d seed=%s %s score=%.4f (%d results) | query='%s' | matched='%s'",
                idx,
                run.seed,
                "reranked" if apply_reranker else "retrieval",
                best_score,
                results_count,
                test_unit.source,
                matched_source,
            )

            if idx % progress_tick == 0 or idx == total_queries:
                elapsed_total = time.perf_counter() - overall_start
                rate = idx / elapsed_total if elapsed_total > 0 else 0.0
                logger.info(
                    "Hybrid inference progress: %d/%d (%.1f%%) | %.2f queries/sec",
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
