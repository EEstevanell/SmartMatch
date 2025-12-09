"""Hybrid semantic + BM25 retrieval strategy."""

from __future__ import annotations

import time
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import Callable, List, Sequence

import numpy as np
import weaviate
from sentence_transformers import SentenceTransformer

from tm_retrieval.config import ConfigError
from tm_retrieval.utils.device import resolve_device

from ..config import ModelType
from ..core import BaseRunStrategy, RunContext, RunOutputs
from ..toolkit import QueryStatsTracker, StrategyToolkit


class SemanticBm25HybridStrategy(BaseRunStrategy):
    """Retrieval strategy that fuses semantic vectors with BM25 scores."""

    name = "semantic_bm25_hybrid"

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

        model_cfg = run.experiment.model
        model_type = run.experiment.model.type
        vector_cfg = run.experiment.vector_store
        model_name = model_cfg.name
        loader = (model_cfg.loader or "sentence-transformers").lower()
        device = resolve_device(model_cfg.device, logger=logger)
        doc_prompt = model_cfg.document_prompt
        query_prompt = model_cfg.query_prompt
        normalize_embeddings = bool(model_cfg.normalize_embeddings)
        index_batch_size = model_cfg.batch_size or 64
        query_batch_size = model_cfg.query_batch_size or 1
        candidate_pool_size = retrieval_cfg.candidate_limit()
        top_k = max(1, retrieval_cfg.top_k)
        apply_reranker = retrieval_cfg.reranker is not None
        reranker_cfg = retrieval_cfg.reranker

        logger.info(
            "Preparing semantic+BM25 hybrid retrieval (model=%s, loader=%s, device=%s, top_k=%d, pool=%d, reranker=%s).",
            model_name,
            loader or "sentence-transformers",
            device,
            top_k,
            candidate_pool_size,
            "yes" if apply_reranker else "no",
        )

        encode_documents: Callable[[Sequence[str]], np.ndarray]  # type: ignore
        encode_query: Callable[[str], np.ndarray]  # type: ignore
        usage_report = None
        remote_dim = None

        if loader == "laser":
            logger.info("Loading LASER sentence encoder (device=%s).", device)
            try:
                from laserembeddings import Laser
            except ImportError as exc:  # pragma: no cover - optional dependency guard
                raise ConfigError(
                    "LASER loader selected but 'laserembeddings' is not installed. Install it via 'pip install laserembeddings'."
                ) from exc

            laser = Laser()
            source_lang = self._toolkit.resolve_language_code(run.experiment.data.source_language, default="en")
            logger.info("Using LASER language code '%s' for source sentences.", source_lang)

            def _maybe_normalize(matrix: np.ndarray) -> np.ndarray:
                if not normalize_embeddings:
                    return matrix
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                return matrix / norms

            def encode_documents(texts: Sequence[str]) -> np.ndarray:
                if not texts:
                    return np.empty((0, 1024), dtype=np.float32)
                embeddings = laser.embed_sentences(list(texts), lang=source_lang)
                embeddings = np.asarray(embeddings, dtype=np.float32)
                return _maybe_normalize(embeddings)

            def encode_query(text: str) -> np.ndarray:
                embeddings = laser.embed_sentences([text], lang=source_lang)
                embeddings = np.asarray(embeddings, dtype=np.float32)
                normalized = _maybe_normalize(embeddings)
                return normalized.reshape(-1)

        elif loader in {"openai", "fireworks"}:
            (
                encode_documents,
                encode_query,
                _encode_query_batch,
                usage_report,
                remote_dim,
            ) = self._toolkit.build_remote_embedding_functions(
                model_cfg=model_cfg,
                index_batch_size=index_batch_size,
                query_batch_size=query_batch_size,
                normalize_embeddings=normalize_embeddings,
                logger=logger,
            )

        elif loader in {"huggingface", "hf"} or model_type in {ModelType.SEQ2SEQ, ModelType.DECODER_ONLY}:
            encode_documents, encode_query = self._toolkit.build_hf_embedding_functions(
                model_cfg=model_cfg,
                model_type=model_type,
                device=device,
                index_batch_size=index_batch_size,
                query_batch_size=query_batch_size,
                normalize_embeddings=normalize_embeddings,
                logger=logger,
            ) # type: ignore

        else:
            logger.info("Loading SentenceTransformer model '%s' on device=%s", model_name, device)
            if model_cfg.batch_size is not None or model_cfg.query_batch_size is not None:
                logger.info(
                    "Using encode batch sizes: index=%d, query=%d",
                    index_batch_size,
                    query_batch_size,
                )
            model = SentenceTransformer(model_name, device=device)

            def encode_documents(texts: Sequence[str]) -> np.ndarray:
                if not texts:
                    return np.empty((0, model.get_sentence_embedding_dimension()), dtype=np.float32) # type: ignore
                return model.encode(
                    list(texts),
                    batch_size=index_batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=normalize_embeddings,
                    show_progress_bar=False,
                )

            def encode_query(text: str) -> np.ndarray:
                embedding = model.encode(
                    [text],
                    batch_size=query_batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=normalize_embeddings,
                    show_progress_bar=False,
                )
                return embedding.reshape(-1)

        client = status.client
        if client is None:
            try:
                client = weaviate.Client(url=vector_cfg.url)
            except Exception as exc:  # pragma: no cover - network guard
                raise ConfigError(f"Unable to connect to Weaviate at {vector_cfg.url}: {exc}") from exc
            status.client = client

        need_seeding = not status.exists or status.object_count == 0
        index_time_seconds = 0.0
        if need_seeding:
            if not translation_units:
                raise ConfigError("Translation memories are required to seed the Weaviate index.")
            logger.info(
                "Encoding %d translation units for hybrid seeding.",
                len(translation_units),
            )
            with track_phase("indexing"):
                index_started_at = time.perf_counter()
                passages = [doc_prompt.format(text=unit.source.strip()) for unit in translation_units]
                passage_embeddings = encode_documents(passages)
                logger.info("Encoded %d translation units.", len(passage_embeddings))
                self._toolkit.seed_vector_store(
                    run,
                    translation_units,
                    passage_embeddings,
                    logger,
                    reset=status.exists,
                )
                if status.client is not None:
                    self._toolkit.seed_bm25_collection(
                        run,
                        status.client, # type: ignore
                        translation_units,
                        logger,
                        reset=status.exists,
                    )
                index_time_seconds = time.perf_counter() - index_started_at
            logger.info(
                "Seeded collection '%s' in %.2fs.",
                run.collection_name,
                index_time_seconds,
            )
            status.exists = True
            status.object_count = len(translation_units)
            translation_units = []
        else:
            logger.info(
                "Using existing Weaviate collection '%s' with %d objects for hybrid retrieval.",
                run.collection_name,
                status.object_count,
            )

        total_queries = len(test_units)
        if total_queries == 0:
            logger.warning("No test units available for retrieval.")
            metrics = self._toolkit.compose_run_metrics(
                run=run,
                top_k=top_k,
                candidate_pool_size=candidate_pool_size,
                total_queries=0,
                retrieval_latencies=[],
                rerank_latencies=[],
                total_latencies=[],
                index_time_seconds=index_time_seconds,
                pipeline="semantic+bm25",
                query_embedding_dim=remote_dim() if callable(remote_dim) else 0,
                index_performed=need_seeding,
                results_per_query=[],
                extra=(
                    {
                        "embedding_usage": usage_report.to_metrics(
                            price_per_1k_tokens_usd=self._toolkit.embedding_price(
                                usage_report.provider,
                                usage_report.model,
                            )
                        )
                    }
                    if usage_report
                    else None
                ),
            )
            return RunOutputs(rows=[], metrics=metrics)

        rows: List[dict[str, object]] = []
        tracker = QueryStatsTracker()
        last_query_dim = 0

        weights_defined = retrieval_cfg.has_fusion_weights()

        def method_weight(name: str) -> float:
            weight = retrieval_cfg.weight_for(name)
            if weight > 0:
                return weight
            return 1.0 if not weights_defined else 0.0

        base_weights = {
            "semantic": method_weight("semantic"),
            "bm25": method_weight("bm25"),
        }
        if all(weight <= 0 for weight in base_weights.values()):
            base_weights = {"semantic": 1.0, "bm25": 1.0}
        fusion_summary = ";".join(
            f"{method}:{self._toolkit.maybe_round(weight)}" for method, weight in base_weights.items() if weight > 0
        )

        pipeline_label = "semantic+bm25"
        if apply_reranker:
            pipeline_label = "semantic+bm25->reranker"
        builder = self._toolkit.build_result_builder(
            run=run,
            pipeline=pipeline_label,
            retrieval_method="hybrid_reranked" if apply_reranker else "hybrid",
            base_metadata={"fusion_weights": fusion_summary},
        )

        progress_tick = max(1, total_queries // 20)
        overall_start = time.perf_counter()

        for idx, test_unit in enumerate(test_units, start=1):
            prediction_started_at = datetime.now(timezone.utc)
            retrieval_start = time.perf_counter()
            query_text = query_prompt.format(text=test_unit.source.strip())
            with track_phase("retrieval"):
                query_vector = encode_query(query_text)
                last_query_dim = int(query_vector.shape[0]) if query_vector is not None else last_query_dim

                semantic_candidates = self._toolkit.query_weaviate_candidates(
                    client=client, # type: ignore
                    run=run,
                    query_vector=query_vector,
                    limit=candidate_pool_size,
                    logger=logger,
                )
                self._toolkit.normalize_method_scores(
                    semantic_candidates, "semantic_score", "semantic_normalized_score"
                )

                bm25_candidates = self._toolkit.query_bm25_topk(
                    client=client, # type: ignore
                    run=run,
                    query_text=test_unit.source.strip(),
                    top_k=candidate_pool_size,
                    logger=logger,
                )
                self._toolkit.normalize_method_scores(bm25_candidates, "bm25_score", "bm25_normalized_score")

            retrieval_elapsed = time.perf_counter() - retrieval_start

            combined: dict[tuple[str, str], dict[str, object]] = {}

            def _accumulate(method: str, data: dict[str, object], normalized_key: str, score_key: str) -> None:
                key = (data.get("source", ""), data.get("target", ""))
                entry = combined.setdefault(
                    key, # type: ignore
                    {
                        "source": data.get("source", ""),
                        "target": data.get("target", ""),
                        "semantic_score": None,
                        "semantic_normalized_score": None,
                        "semantic_certainty": data.get("semantic_certainty"),
                        "semantic_distance": data.get("semantic_distance"),
                        "bm25_score": None,
                        "bm25_normalized_score": None,
                    },
                )
                entry[f"{method}_score"] = data.get(score_key)
                entry[f"{method}_normalized_score"] = data.get(normalized_key)
                if method == "semantic":
                    entry["semantic_certainty"] = data.get("semantic_certainty")
                    entry["semantic_distance"] = data.get("semantic_distance")

            for candidate in semantic_candidates:
                _accumulate("semantic", candidate, "semantic_normalized_score", "semantic_score")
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
                    fused_score = float(entry.get("semantic_normalized_score") or 0.0) # type: ignore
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
                candidate_pool_size=candidate_pool_size,
                available_candidates=available_candidates,
                top_k=top_k,
                extra_metadata={"query_embedding_dim": last_query_dim},
            )

            if not fused_candidates:
                extra_fields: dict[str, object] = {
                    "semantic_score": "",
                    "bm25_score": "",
                    "fused_score": "",
                    "semantic_certainty": "",
                    "semantic_distance": "",
                }
                if apply_reranker and reranker_cfg is not None:
                    extra_fields["reranker_model"] = reranker_cfg.model_name
                    extra_fields["reranker_score"] = ""
                rows.append(row_context.empty_row(extra_fields=extra_fields))
                best_score = 0.0
                matched_source = ""
            else:
                best_score = float(fused_candidates[0].get(sort_key, 0.0)) # type: ignore
                matched_source = fused_candidates[0].get("source", "")
                for rank, candidate in enumerate(fused_candidates, start=1):
                    extra_fields = {
                        "semantic_score": self._toolkit.maybe_round(candidate.get("semantic_score")),
                        "semantic_certainty": self._toolkit.maybe_round(candidate.get("semantic_certainty")),
                        "semantic_distance": self._toolkit.maybe_round(candidate.get("semantic_distance")),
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
                "Semantic+BM25 query #%d seed=%s %s score=%.4f (%d results) | query='%s' | matched='%s'",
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
                    "Semantic+BM25 inference progress: %d/%d (%.1f%%) | %.2f queries/sec",
                    idx,
                    total_queries,
                    (idx / total_queries) * 100.0,
                    rate,
                )

        metrics = self._toolkit.compose_run_metrics(
            run=run,
            top_k=top_k,
            candidate_pool_size=candidate_pool_size,
            total_queries=total_queries,
            retrieval_latencies=tracker.retrieval_latencies,
            rerank_latencies=tracker.rerank_latencies,
            total_latencies=tracker.total_latencies,
            index_time_seconds=index_time_seconds,
            pipeline=pipeline_label,
            query_embedding_dim=last_query_dim or (remote_dim() if callable(remote_dim) else 0),
            index_performed=need_seeding,
            results_per_query=tracker.results_per_query,
            extra=(
                {
                    "embedding_usage": usage_report.to_metrics(
                        price_per_1k_tokens_usd=self._toolkit.embedding_price(
                            usage_report.provider,
                            usage_report.model,
                        )
                    )
                }
                if usage_report
                else None
            ),
        )
        return RunOutputs(rows=rows, metrics=metrics)
