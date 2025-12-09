"""Transformer and sentence-embedding cosine retrieval strategy."""

from __future__ import annotations

import logging
import time
import os
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Sequence

import numpy as np
import weaviate
from sentence_transformers import SentenceTransformer

from tm_retrieval.config import ConfigError
from tm_retrieval.utils.device import resolve_device

from ..config import ModelType, RetrievalConfig
from ..core import BaseRunStrategy, RunContext, RunOutputs
from ..toolkit import QueryStatsTracker, ResultBuilderConfig, StrategyToolkit


class TransformerCosineStrategy(BaseRunStrategy):
    """Cosine similarity retrieval for transformer-based embeddings."""

    name = "transformer_cosine"

    def __init__(self, toolkit: StrategyToolkit, *, force_rerank: bool = False) -> None:
        self._toolkit = toolkit
        self._force_rerank = force_rerank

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
        apply_reranker = self._force_rerank or retrieval_cfg.reranker is not None
        reranker_cfg = retrieval_cfg.reranker

        logger.info(
            "Preparing semantic retrieval (model=%s, loader=%s, device=%s, top_k=%d, pool=%d, reranker=%s).",
            model_name,
            loader or "sentence-transformers",
            device,
            top_k,
            candidate_pool_size,
            "yes" if apply_reranker else "no",
        )

        encode_documents: Callable[[Sequence[str]], np.ndarray]
        encode_query: Callable[[str], np.ndarray]
        encode_query_batch: Callable[[Sequence[str]], np.ndarray] | None = None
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
                encode_query_batch,
                usage_report,
                remote_dim,
            ) = self._toolkit.build_remote_embedding_functions(
                model_cfg=model_cfg,
                index_batch_size=index_batch_size,
                query_batch_size=query_batch_size,
                normalize_embeddings=normalize_embeddings,
                logger=logger,
            )

        elif loader in {"tfhub", "tensorflowhub", "tensorflow-hub"}:
            tfhub_cache_dir = os.environ.get("TFHUB_CACHE_DIR")
            if not tfhub_cache_dir:
                project_root = Path(os.environ.get("TM_PROJECT_ROOT") or Path(__file__).resolve().parents[3])
                tfhub_cache_dir = str(project_root / ".tfhub_cache")
            cache_path = Path(tfhub_cache_dir)
            cache_path.mkdir(parents=True, exist_ok=True)
            os.environ["TFHUB_CACHE_DIR"] = str(cache_path)
            logger.info("Loading TensorFlow Hub module '%s' (batch=%d, cache=%s).", model_name, index_batch_size, cache_path)
            try:
                import tensorflow as tf
                import tensorflow_hub as hub
            except ImportError as exc:  # pragma: no cover - optional dependency guard
                raise ConfigError(
                    "TensorFlow Hub loader selected but 'tensorflow' and 'tensorflow_hub' are not installed."
                ) from exc

            try:
                module = hub.load(model_name)
            except Exception as exc:
                raise ConfigError(f"Failed to load TensorFlow Hub module '{model_name}': {exc}") from exc

            try:
                sample_embedding = module(["placeholder"])
                vector_dim = int(tf.convert_to_tensor(sample_embedding).shape[-1])
            except Exception as exc:
                raise ConfigError(
                    f"TensorFlow Hub module '{model_name}' failed to produce embeddings during sanity check: {exc}"
                ) from exc

            def _maybe_normalize(matrix: np.ndarray) -> np.ndarray:
                if not normalize_embeddings or matrix.size == 0:
                    return matrix
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                return matrix / norms

            def _encode_chunk(chunk: Sequence[str]) -> np.ndarray:
                embeddings = module(list(chunk))
                array = np.asarray(tf.convert_to_tensor(embeddings), dtype=np.float32)
                return _maybe_normalize(array)

            def _encode_texts(texts: Sequence[str], batch_size: int) -> np.ndarray:
                if not texts:
                    return np.empty((0, vector_dim), dtype=np.float32)
                batches: list[np.ndarray] = []
                for start in range(0, len(texts), batch_size):
                    chunk = texts[start : start + batch_size]
                    batch_vectors = _encode_chunk(chunk)
                    batches.append(batch_vectors)
                return np.vstack(batches)

            def encode_documents(texts: Sequence[str]) -> np.ndarray:
                return _encode_texts(texts, index_batch_size)

            def encode_query(text: str) -> np.ndarray:
                return _encode_texts([text], query_batch_size).reshape(-1)

        elif loader in {"huggingface", "hf"} or model_type in {ModelType.SEQ2SEQ, ModelType.DECODER_ONLY}:
            encode_documents, encode_query = self._toolkit.build_hf_embedding_functions(
                model_cfg=model_cfg,
                model_type=model_type,
                device=device,
                index_batch_size=index_batch_size,
                query_batch_size=query_batch_size,
                normalize_embeddings=normalize_embeddings,
                logger=logger,
            )

        else:
            logger.info("Loading SentenceTransformer model '%s' on device=%s", model_cfg.name, device)
            if model_cfg.batch_size is not None or model_cfg.query_batch_size is not None:
                logger.info(
                    "Using encode batch sizes: index=%d, query=%d",
                    index_batch_size,
                    query_batch_size,
                )
            model = SentenceTransformer(model_cfg.name, device=device)

            def encode_documents(texts: Sequence[str]) -> np.ndarray:
                if not texts:
                    return np.empty((0, model.get_sentence_embedding_dimension()), dtype=np.float32)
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
                "Encoding %d translation units for Weaviate seeding.",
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
                "Using existing Weaviate collection '%s' with %d objects for retrieval.",
                run.collection_name,
                status.object_count,
            )

        total_queries = len(test_units)
        pipeline_label = "semantic->reranker" if apply_reranker else "semantic"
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
                pipeline=pipeline_label,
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

        overall_start = time.perf_counter()
        progress_step = 0.1
        next_progress = progress_step
        builder_config = ResultBuilderConfig(
            rank_field="candidate_rank",
            end_timestamp_field="prediction_completed_at",
            total_latency_field="total_latency_seconds",
            include_latency_ms=False,
            include_pipeline=False,
            include_retrieval_method=False,
            include_candidate_pool_size=False,
            include_top_k=False,
            include_available_candidates=False,
            include_collection_metadata=False,
            score_round_digits=None,
        )
        builder = self._toolkit.build_result_builder(
            run=run,
            pipeline=None,
            retrieval_method=None,
            config=builder_config,
        )

        use_batched_remote_queries = (
            encode_query_batch is not None and loader in {"openai", "fireworks"} and query_batch_size > 1
        )

        if use_batched_remote_queries:
            batch_size = max(1, query_batch_size)
            for batch_start in range(0, total_queries, batch_size):
                chunk = test_units[batch_start : batch_start + batch_size]
                query_texts = [query_prompt.format(text=unit.source.strip()) for unit in chunk]

                embed_started = time.perf_counter()
                batch_vectors = encode_query_batch(query_texts)
                embed_elapsed = time.perf_counter() - embed_started
                embed_share = (embed_elapsed / len(chunk)) if chunk else 0.0

                for offset, (test_unit, vector) in enumerate(zip(chunk, batch_vectors), start=0):
                    idx = batch_start + offset + 1
                    prediction_started_at = datetime.now(timezone.utc)
                    retrieval_start = time.perf_counter()
                    query_vector = np.asarray(vector, dtype=np.float32).reshape(-1)
                    with track_phase("retrieval"):
                        last_query_dim = int(query_vector.shape[0]) if query_vector.size else last_query_dim
                        semantic_candidates = self._toolkit.query_weaviate_candidates(
                            client=client,
                            run=run,
                            query_vector=query_vector,
                            limit=candidate_pool_size,
                            logger=logger,
                        )
                    retrieval_elapsed = time.perf_counter() - retrieval_start + embed_share

                    self._toolkit.normalize_method_scores(
                        semantic_candidates, "semantic_score", "semantic_normalized_score"
                    )

                    rerank_ctx = track_phase("rerank") if apply_reranker else nullcontext()
                    with rerank_ctx:
                        pipeline_result = self._toolkit.process_candidates(
                            query_text=query_texts[offset],
                            candidates=semantic_candidates,
                            top_k=top_k,
                            base_sort_key="semantic_score",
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
                    available_candidates = len(semantic_candidates)
                    row_context = builder.prepare_context(
                        test_unit=test_unit,
                        prediction_started_at=prediction_started_at,
                        prediction_finished_at=prediction_finished_at,
                        retrieval_latency=retrieval_elapsed,
                        rerank_latency=rerank_elapsed,
                        total_latency=total_elapsed,
                        extra_metadata={"candidates_considered": available_candidates},
                    )

                    if not final_candidates:
                        rows.append(
                            row_context.empty_row(
                                extra_fields={"notes": "no_matches"},
                                rank_value=None,
                            )
                        )
                        tracker.record(retrieval_elapsed, rerank_elapsed, total_elapsed, results_count)
                        progress_fraction = idx / total_queries
                        if progress_fraction >= next_progress or idx == total_queries:
                            elapsed = time.perf_counter() - overall_start
                            logger.info(
                                "Processed %d/%d queries (%.1f%%) in %.2fs [current pipeline=%s].",
                                idx,
                                total_queries,
                                progress_fraction * 100,
                                elapsed,
                                pipeline_label,
                            )
                            while progress_fraction >= next_progress:
                                next_progress += progress_step
                        continue

                    for rank, candidate in enumerate(final_candidates, start=1):
                        extra_fields = {
                            "semantic_score": candidate.get("semantic_score", 0.0),
                            "semantic_certainty": candidate.get("semantic_certainty", ""),
                            "semantic_distance": candidate.get("semantic_distance", ""),
                            "semantic_normalized_score": candidate.get("semantic_normalized_score", ""),
                            "reranker_score": candidate.get("reranker_score", ""),
                        }
                        rows.append(
                            row_context.candidate_row(
                                candidate=candidate,
                                rank=rank,
                                score_key=sort_key,
                                extra_fields=extra_fields,
                            )
                        )

                    tracker.record(retrieval_elapsed, rerank_elapsed, total_elapsed, results_count)

                    progress_fraction = idx / total_queries
                    if progress_fraction >= next_progress or idx == total_queries:
                        elapsed = time.perf_counter() - overall_start
                        logger.info(
                            "Processed %d/%d queries (%.1f%%) in %.2fs [current pipeline=%s].",
                            idx,
                            total_queries,
                            progress_fraction * 100,
                            elapsed,
                            pipeline_label,
                        )
                        while progress_fraction >= next_progress:
                            next_progress += progress_step
        else:
            for idx, test_unit in enumerate(test_units, start=1):
                prediction_started_at = datetime.now(timezone.utc)
                retrieval_start = time.perf_counter()
                query_text = query_prompt.format(text=test_unit.source.strip())
                with track_phase("retrieval"):
                    query_vector = encode_query(query_text)
                    last_query_dim = int(query_vector.shape[0]) if query_vector is not None else last_query_dim
                    semantic_candidates = self._toolkit.query_weaviate_candidates(
                        client=client,
                        run=run,
                        query_vector=query_vector,
                        limit=candidate_pool_size,
                        logger=logger,
                    )
                retrieval_elapsed = time.perf_counter() - retrieval_start

                self._toolkit.normalize_method_scores(semantic_candidates, "semantic_score", "semantic_normalized_score")

                rerank_ctx = track_phase("rerank") if apply_reranker else nullcontext()
                with rerank_ctx:
                    pipeline_result = self._toolkit.process_candidates(
                        query_text=query_text,
                        candidates=semantic_candidates,
                        top_k=top_k,
                        base_sort_key="semantic_score",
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
                available_candidates = len(semantic_candidates)
                row_context = builder.prepare_context(
                    test_unit=test_unit,
                    prediction_started_at=prediction_started_at,
                    prediction_finished_at=prediction_finished_at,
                    retrieval_latency=retrieval_elapsed,
                    rerank_latency=rerank_elapsed,
                    total_latency=total_elapsed,
                    extra_metadata={"candidates_considered": available_candidates},
                )

                if not final_candidates:
                    rows.append(
                        row_context.empty_row(
                            extra_fields={"notes": "no_matches"},
                            rank_value=None,
                        )
                    )
                    tracker.record(retrieval_elapsed, rerank_elapsed, total_elapsed, results_count)
                    continue

                for rank, candidate in enumerate(final_candidates, start=1):
                    extra_fields = {
                        "semantic_score": candidate.get("semantic_score", 0.0),
                        "semantic_certainty": candidate.get("semantic_certainty", ""),
                        "semantic_distance": candidate.get("semantic_distance", ""),
                        "semantic_normalized_score": candidate.get("semantic_normalized_score", ""),
                        "reranker_score": candidate.get("reranker_score", ""),
                    }
                    rows.append(
                        row_context.candidate_row(
                            candidate=candidate,
                            rank=rank,
                            score_key=sort_key,
                            extra_fields=extra_fields,
                        )
                    )

                tracker.record(retrieval_elapsed, rerank_elapsed, total_elapsed, results_count)

                progress_fraction = idx / total_queries
                if progress_fraction >= next_progress or idx == total_queries:
                    elapsed = time.perf_counter() - overall_start
                    logger.info(
                        "Processed %d/%d queries (%.1f%%) in %.2fs [current pipeline=%s].",
                        idx,
                        total_queries,
                        progress_fraction * 100,
                        elapsed,
                        pipeline_label,
                    )
                    while progress_fraction >= next_progress:
                        next_progress += progress_step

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
