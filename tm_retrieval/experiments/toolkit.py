"""Shared utilities reused across experiment strategies."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import weaviate
from openai import OpenAI
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
from weaviate.util import generate_uuid5

from tm_retrieval.config import ConfigError
from tm_retrieval.dataset import TranslationUnit
from tm_retrieval.utils.device import resolve_device

from .config import ExperimentRun, ModelConfig, ModelType, RerankerConfig

EMBEDDING_PRICE_PER_1K = {
    ("openai", "text-embedding-3-small"): 0.00002,
    ("openai", "text-embedding-3-large"): 0.00013,
}


@dataclass(slots=True)
class CandidatePipelineResult:
    """Return type for `StrategyToolkit.process_candidates`."""

    candidates: List[dict[str, object]]
    rerank_latency: float
    sort_key: str


@dataclass(slots=True)
class QueryStatsTracker:
    """Accumulator tracking per-query latency metrics."""

    retrieval_latencies: List[float] = field(default_factory=list)
    rerank_latencies: List[float] = field(default_factory=list)
    total_latencies: List[float] = field(default_factory=list)
    results_per_query: List[int] = field(default_factory=list)

    def record(self, retrieval: float, rerank: float, total: float, results_count: int) -> None:
        self.retrieval_latencies.append(retrieval)
        if rerank > 0:
            self.rerank_latencies.append(rerank)
        self.total_latencies.append(total)
        self.results_per_query.append(results_count)


@dataclass(slots=True)
class EmbeddingUsage:
    """Tracks remote embedding API usage for cost and audit reporting."""

    provider: str
    model: str
    api_base: str | None = None
    prompt_tokens: int = 0
    total_tokens: int = 0
    requests: int = 0

    def record_usage(self, response: object) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return

        prompt_tokens = getattr(usage, "prompt_tokens", None) or 0
        total_tokens = getattr(usage, "total_tokens", None)

        try:
            self.prompt_tokens += int(prompt_tokens)
        except Exception:  # pragma: no cover - defensive guard
            self.prompt_tokens += 0

        try:
            self.total_tokens += int(total_tokens if total_tokens is not None else prompt_tokens or 0)
        except Exception:  # pragma: no cover - defensive guard
            self.total_tokens += 0

        self.requests += 1

    def to_metrics(self, *, price_per_1k_tokens_usd: float | None = None) -> Dict[str, object]:
        metrics: Dict[str, object] = {
            "provider": self.provider,
            "model": self.model,
            "api_base": self.api_base or "",
            "prompt_tokens": self.prompt_tokens,
            "total_tokens": self.total_tokens,
            "requests": self.requests,
        }
        if price_per_1k_tokens_usd is not None and self.prompt_tokens:
            estimated_cost = (self.prompt_tokens / 1000.0) * price_per_1k_tokens_usd
            metrics["price_per_1k_tokens_usd"] = price_per_1k_tokens_usd
            metrics["estimated_cost_usd"] = round(float(estimated_cost), 6)
        return metrics


@dataclass(slots=True)
class ResultBuilderConfig:
    """Formatting options shared across result rows."""

    rank_field: str = "rank"
    start_timestamp_field: str = "prediction_started_at"
    end_timestamp_field: str = "prediction_finished_at"
    retrieval_latency_field: str = "retrieval_latency_seconds"
    rerank_latency_field: str = "rerank_latency_seconds"
    total_latency_field: str = "prediction_latency_seconds"
    include_latency_ms: bool = True
    retrieval_latency_ms_field: str = "retrieval_latency_ms"
    rerank_latency_ms_field: str = "rerank_latency_ms"
    total_latency_ms_field: str = "prediction_latency_ms"
    include_total_latency_ms: bool = True
    include_pipeline: bool = True
    include_retrieval_method: bool = True
    include_candidate_pool_size: bool = True
    include_top_k: bool = True
    include_available_candidates: bool = True
    include_collection_metadata: bool = True
    include_vector_store_url: bool = True
    round_latencies: bool = True
    score_round_digits: int | None = 6


@dataclass(slots=True)
class ResultRowContext:
    """Mutable builder for per-query result rows."""

    base_row: Dict[str, object]
    rank_field: str
    score_formatter: Callable[[object], object]

    def empty_row(
        self,
        *,
        extra_fields: Optional[Dict[str, object]] = None,
        rank_value: Optional[int] = 0,
    ) -> Dict[str, object]:
        row = dict(self.base_row)
        if rank_value is not None:
            row[self.rank_field] = rank_value
        row["matched_source"] = ""
        row["matched_target"] = ""
        row["score"] = self.score_formatter(0.0)
        if extra_fields:
            row.update(extra_fields)
        return row

    def candidate_row(
        self,
        *,
        candidate: dict[str, object],
        rank: int,
        score_key: str,
        extra_fields: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        row = dict(self.base_row)
        row[self.rank_field] = rank
        row["matched_source"] = candidate.get("source", "")
        row["matched_target"] = candidate.get("target", "")
        row["score"] = self.score_formatter(candidate.get(score_key, 0.0))
        if extra_fields:
            row.update(extra_fields)
        return row


@dataclass(slots=True)
class ResultBuilder:
    """Factory that emits per-query row contexts with consistent metadata."""

    run: ExperimentRun
    pipeline: str | None
    retrieval_method: str | None
    config: ResultBuilderConfig = field(default_factory=ResultBuilderConfig)
    base_metadata: Dict[str, object] = field(default_factory=dict)

    def prepare_context(
        self,
        *,
        test_unit: TranslationUnit,
        prediction_started_at: datetime,
        prediction_finished_at: datetime,
        retrieval_latency: float,
        rerank_latency: float,
        total_latency: float,
        candidate_pool_size: Optional[int] = None,
        available_candidates: Optional[int] = None,
        top_k: Optional[int] = None,
        extra_metadata: Optional[Dict[str, object]] = None,
    ) -> ResultRowContext:
        row: Dict[str, object] = {
            "seed": self.run.seed,
            "input_source": test_unit.source,
            "reference_target": test_unit.target,
        }
        if self.config.include_pipeline and self.pipeline is not None:
            row["pipeline"] = self.pipeline
        if self.config.include_retrieval_method and self.retrieval_method is not None:
            row["retrieval_method"] = self.retrieval_method

        row[self.config.start_timestamp_field] = prediction_started_at.isoformat()
        row[self.config.end_timestamp_field] = prediction_finished_at.isoformat()
        row[self.config.retrieval_latency_field] = self._format_latency(retrieval_latency)
        row[self.config.rerank_latency_field] = self._format_latency(rerank_latency)
        row[self.config.total_latency_field] = self._format_latency(total_latency)
        if self.config.include_latency_ms:
            row[self.config.retrieval_latency_ms_field] = self._format_latency_ms(retrieval_latency)
            row[self.config.rerank_latency_ms_field] = self._format_latency_ms(rerank_latency)
            if self.config.include_total_latency_ms:
                row[self.config.total_latency_ms_field] = self._format_latency_ms(total_latency)
        if self.config.include_candidate_pool_size and candidate_pool_size is not None:
            row["candidate_pool_size"] = candidate_pool_size
        if self.config.include_available_candidates and available_candidates is not None:
            row["available_candidates"] = available_candidates
        if self.config.include_top_k and top_k is not None:
            row["top_k"] = top_k
        if self.config.include_collection_metadata:
            row["collection_name"] = self.run.collection_name
            if self.config.include_vector_store_url:
                row["vector_store_url"] = self.run.experiment.vector_store.url
        row.update(self.base_metadata)
        if extra_metadata:
            row.update(extra_metadata)
        return ResultRowContext(
            base_row=row,
            rank_field=self.config.rank_field,
            score_formatter=self._format_score,
        )

    def _format_latency(self, value: float) -> float:
        if not self.config.round_latencies:
            return value
        return round(value, 6)

    def _format_latency_ms(self, value: float) -> float:
        milliseconds = value * 1000.0
        if not self.config.round_latencies:
            return milliseconds
        return round(milliseconds, 3)

    def _format_score(self, value: object) -> object:
        if isinstance(value, (int, float, np.floating)):
            if self.config.score_round_digits is None:
                return float(value)
            return round(float(value), self.config.score_round_digits)
        if value is None:
            return 0.0
        return value


class StrategyToolkit:
    """Stateful helper utilities shared across strategies (seeding, rerankers, metrics)."""

    def __init__(self) -> None:
        self._seeded_collections: set[tuple[str, str]] = set()
        self._rerankers: Dict[str, object] = {}

    def build_result_builder(
        self,
        *,
        run: ExperimentRun,
        pipeline: str | None,
        retrieval_method: str | None,
        config: ResultBuilderConfig | None = None,
        base_metadata: Optional[Dict[str, object]] = None,
    ) -> ResultBuilder:
        """Convenience helper to create configured row builders."""

        return ResultBuilder(
            run=run,
            pipeline=pipeline,
            retrieval_method=retrieval_method,
            config=config or ResultBuilderConfig(),
            base_metadata=dict(base_metadata or {}),
        )

    def seed_vector_store(
        self,
        run: ExperimentRun,
        translation_units: Sequence[TranslationUnit],
        embeddings: np.ndarray,
        logger: logging.Logger,
        *,
        reset: bool = False,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> None:
        if not translation_units:
            return
        if embeddings.size == 0:
            return

        vector_cfg = run.experiment.vector_store
        key = (vector_cfg.url, run.collection_name)
        total_units = len(translation_units)
        if key in self._seeded_collections and not reset:
            logger.info(
                "Weaviate collection '%s' already initialised; skipping seeding of %d units.",
                run.collection_name,
                total_units,
            )
            return

        try:
            client = weaviate.Client(url=vector_cfg.url)
        except Exception as exc:  # pragma: no cover - network guard
            raise ConfigError(f"Unable to connect to Weaviate at {vector_cfg.url}: {exc}") from exc

        try:
            if client.schema.exists(run.collection_name):
                if reset:
                    logger.info(
                        "Resetting existing Weaviate collection '%s' before seeding.",
                        run.collection_name,
                    )
                    try:
                        client.schema.delete_class(run.collection_name)
                    except Exception as exc:  # pragma: no cover - network guard
                        raise ConfigError(
                            f"Unable to reset collection '{run.collection_name}': {exc}"
                        ) from exc
                else:
                    existing_schema = None
                    try:
                        payload = client.schema.get()
                        classes = payload.get("classes", []) if isinstance(payload, dict) else payload or []
                        for class_obj in classes:
                            if class_obj.get("class") == run.collection_name:
                                existing_schema = class_obj
                                break
                    except Exception as exc:  # pragma: no cover - network guard
                        logger.debug(
                            "Unable to fetch schema details for '%s': %s",
                            run.collection_name,
                            exc,
                        )
                    if existing_schema:
                        actual_vectorizer = existing_schema.get("vectorizer")
                        if actual_vectorizer != vector_cfg.vectorizer:
                            logger.warning(
                                "Weaviate collection '%s' vectorizer mismatch (existing=%s, expected=%s).",
                                run.collection_name,
                                actual_vectorizer,
                                vector_cfg.vectorizer,
                            )
                        expected_module_config = vector_cfg.module_config or {}
                        actual_module_config = existing_schema.get("moduleConfig") or {}
                        if actual_module_config != expected_module_config:
                            logger.warning(
                                "Weaviate collection '%s' module_config mismatch (existing=%s, expected=%s).",
                                run.collection_name,
                                actual_module_config,
                                expected_module_config,
                            )
                        if vector_cfg.vector_index_type:
                            actual_index_type = existing_schema.get("vectorIndexType")
                            if actual_index_type and actual_index_type != vector_cfg.vector_index_type:
                                logger.warning(
                                    "Weaviate collection '%s' vector_index_type mismatch (existing=%s, expected=%s).",
                                    run.collection_name,
                                    actual_index_type,
                                    vector_cfg.vector_index_type,
                                )
                    logger.info("Weaviate collection '%s' already present; skipping import.", run.collection_name)
                    self._seeded_collections.add(key)
                    return

            metadata_fields = sorted({field for unit in translation_units for field in unit.metadata.keys()})
            logger.debug(
                "Preparing schema for collection '%s' with metadata fields: %s",
                run.collection_name,
                metadata_fields,
            )
            properties = [
                {"name": "source", "dataType": ["text"]},
                {"name": "target", "dataType": ["text"]},
            ]
            for field in metadata_fields:
                properties.append({"name": field, "dataType": ["text"]})
            class_obj = {
                "class": run.collection_name,
                "vectorizer": vector_cfg.vectorizer,
                "properties": properties,
            }
            if vector_cfg.module_config:
                class_obj["moduleConfig"] = vector_cfg.module_config
            if vector_cfg.vector_index_type:
                class_obj["vectorIndexType"] = vector_cfg.vector_index_type
            if vector_cfg.vector_index_config:
                class_obj["vectorIndexConfig"] = vector_cfg.vector_index_config
            if vector_cfg.inverted_index_config:
                class_obj["invertedIndexConfig"] = vector_cfg.inverted_index_config
            client.schema.create_class(class_obj)

            batch_size = vector_cfg.batch_size
            vector_dim = int(embeddings.shape[1]) if embeddings.ndim == 2 else int(embeddings.size)
            logger.info(
                "Seeding Weaviate collection '%s' with %d units (vector_dim=%d, batch_size=%d, vectorizer=%s).",
                run.collection_name,
                total_units,
                vector_dim,
                batch_size,
                vector_cfg.vectorizer,
            )

            client.batch.configure(batch_size=batch_size, timeout_retries=3)
            with client.batch as batch:
                if progress_callback:
                    progress_callback(0, total_units)
                for idx, (unit, vector) in enumerate(zip(translation_units, embeddings), start=1):
                    data_object = {"source": unit.source, "target": unit.target, **unit.metadata}
                    batch.add_data_object(
                        data_object=data_object,
                        class_name=run.collection_name,
                        uuid=generate_uuid5(run.collection_name, f"{unit.source}::{unit.target}"),
                        vector=vector.tolist(),
                    )
                    if idx % batch_size == 0 or idx == total_units:
                        logger.info(
                            "Seeding progress for '%s': %d/%d objects queued.",
                            run.collection_name,
                            idx,
                            total_units,
                        )
                        if progress_callback:
                            progress_callback(idx, total_units)

            logger.info("Seeded Weaviate collection '%s' with %d units.", run.collection_name, len(translation_units))
            self.validate_seeded_vectors(
                client=client,
                run=run,
                translation_units=translation_units,
                embeddings=embeddings,
                logger=logger,
            )
            self._seeded_collections.add(key)
        except Exception as exc:  # pragma: no cover - network guard
            raise ConfigError(f"Failed to seed Weaviate collection '{run.collection_name}': {exc}") from exc

    def seed_bm25_collection(
        self,
        run: ExperimentRun,
        client: weaviate.Client,
        translation_units: Sequence[TranslationUnit],
        logger: logging.Logger,
        *,
        reset: bool = False,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> None:
        if not translation_units:
            return

        vector_cfg = run.experiment.vector_store
        key = (vector_cfg.url, run.collection_name)
        total_units = len(translation_units)
        if key in self._seeded_collections and not reset:
            logger.info(
                "Weaviate collection '%s' already initialised; skipping BM25 seeding of %d units.",
                run.collection_name,
                total_units,
            )
            return

        try:
            exists = client.schema.exists(run.collection_name)
            if exists and reset:
                logger.info(
                    "Resetting existing BM25 collection '%s' before seeding.",
                    run.collection_name,
                )
                try:
                    client.schema.delete_class(run.collection_name)
                except Exception as exc:  # pragma: no cover - network guard
                    raise ConfigError(
                        f"Unable to reset collection '{run.collection_name}': {exc}"
                    ) from exc
                exists = False

            if exists:
                logger.info(
                    "Weaviate collection '%s' already exists; skipping schema creation.",
                    run.collection_name,
                )
            else:
                metadata_fields = sorted({field for unit in translation_units for field in unit.metadata.keys()})
                properties = [
                    {"name": "source", "dataType": ["text"]},
                    {"name": "target", "dataType": ["text"]},
                ]
                for field in metadata_fields:
                    properties.append({"name": field, "dataType": ["text"]})
                class_obj = {
                    "class": run.collection_name,
                    "vectorizer": vector_cfg.vectorizer,
                    "properties": properties,
                }
                if vector_cfg.inverted_index_config:
                    class_obj["invertedIndexConfig"] = vector_cfg.inverted_index_config
                if vector_cfg.module_config:
                    class_obj["moduleConfig"] = vector_cfg.module_config
                client.schema.create_class(class_obj)

            batch_size = max(1, vector_cfg.batch_size)
            client.batch.configure(batch_size=batch_size, timeout_retries=3)
            with client.batch as batch:
                if progress_callback:
                    progress_callback(0, total_units)
                for idx, unit in enumerate(translation_units, start=1):
                    data_object = {"source": unit.source, "target": unit.target, **unit.metadata}
                    batch.add_data_object(
                        data_object=data_object,
                        class_name=run.collection_name,
                        uuid=generate_uuid5(run.collection_name, f"{unit.source}::{unit.target}"),
                    )
                    if idx % batch_size == 0 or idx == total_units:
                        logger.info(
                            "BM25 seeding progress for '%s': %d/%d objects queued.",
                            run.collection_name,
                            idx,
                            total_units,
                        )
                        if progress_callback:
                            progress_callback(idx, total_units)

            logger.info("Seeded BM25 collection '%s' with %d translation units.", run.collection_name, total_units)
            self._seeded_collections.add(key)
        except Exception as exc:  # pragma: no cover - network guard
            raise ConfigError(f"Failed to seed BM25 collection '{run.collection_name}': {exc}") from exc

    @staticmethod
    def resolve_language_code(language: str | None, default: str = "en") -> str:
        if not language:
            return default
        primary = language.split("-", 1)[0].strip().lower()
        return primary or default

    def _resolve_remote_provider(self, model_cfg: ModelConfig) -> str:
        provider = (model_cfg.provider or model_cfg.loader or "").lower()
        if provider in {"openai", "fireworks"}:
            return provider
        raise ConfigError(
            f"Remote embeddings require provider 'openai' or 'fireworks' (got '{provider or 'unset'}'). "
            "Set model.provider or model.loader accordingly."
        )

    def embedding_price(self, provider: str, model: str) -> float | None:
        price = EMBEDDING_PRICE_PER_1K.get((provider, model))
        if price is not None:
            return float(price)
        return None

    def build_remote_embedding_functions(
        self,
        *,
        model_cfg: ModelConfig,
        index_batch_size: int,
        query_batch_size: int,
        normalize_embeddings: bool,
        logger: logging.Logger,
    ) -> tuple[
        Callable[[Sequence[str]], np.ndarray],
        Callable[[str], np.ndarray],
        Callable[[Sequence[str]], np.ndarray],
        EmbeddingUsage,
        Callable[[], int],
    ]:
        provider = self._resolve_remote_provider(model_cfg)
        api_key_env = model_cfg.api_key_env or ("OPENAI_API_KEY" if provider == "openai" else "FIREWORKS_API_KEY")
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ConfigError(
                f"{provider.title()} embeddings require {api_key_env} to be set in the environment."
            )

        base_url = model_cfg.api_base
        if provider == "fireworks" and not base_url:
            base_url = "https://api.fireworks.ai/inference/v1"

        # Silence per-request HTTP logs from the OpenAI/httpx client; callers control their own logging.
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore.http11").setLevel(logging.WARNING)

        logger.info(
            "Using remote embedding provider=%s model=%s base_url=%s (batch=%d/%d).",
            provider,
            model_cfg.name,
            base_url or "default",
            index_batch_size,
            query_batch_size,
        )

        client = OpenAI(api_key=api_key, base_url=base_url)
        usage = EmbeddingUsage(provider=provider, model=model_cfg.name, api_base=base_url)
        vector_dim: List[int] = []

        def _normalize(matrix: np.ndarray) -> np.ndarray:
            return self.normalize_numpy(matrix) if normalize_embeddings else matrix

        def encode_documents(texts: Sequence[str]) -> np.ndarray:
            if not texts:
                dim = vector_dim[0] if vector_dim else 0
                return np.empty((0, dim), dtype=np.float32)

            total = len(texts)
            progress_next = 0.001  # log every 0.1%
            processed = 0
            batches: List[np.ndarray] = []
            for start in range(0, len(texts), max(1, index_batch_size)):
                chunk = list(texts[start : start + max(1, index_batch_size)])
                response = client.embeddings.create(model=model_cfg.name, input=chunk)
                usage.record_usage(response)
                vectors = [item.embedding for item in response.data]
                if vectors and not vector_dim:
                    vector_dim.append(len(vectors[0]))
                batches.append(np.asarray(vectors, dtype=np.float32))
                processed += len(chunk)
                if total and processed / total >= progress_next:
                    logger.info(
                        "Remote embedding progress: %d/%d (%.1f%%)",
                        processed,
                        total,
                        min(100.0, (processed / total) * 100.0),
                    )
                    progress_next += 0.001

            matrix = np.vstack(batches) if batches else np.empty((0, 0), dtype=np.float32)
            return _normalize(matrix)

        def encode_query(text: str) -> np.ndarray:
            response = client.embeddings.create(model=model_cfg.name, input=[text])
            usage.record_usage(response)
            vectors = [item.embedding for item in response.data]
            if vectors and not vector_dim:
                vector_dim.append(len(vectors[0]))
            matrix = np.asarray(vectors, dtype=np.float32)
            matrix = _normalize(matrix)
            return matrix.reshape(-1)

        def encode_query_batch(texts: Sequence[str]) -> np.ndarray:
            if not texts:
                dim = vector_dim[0] if vector_dim else 0
                return np.empty((0, dim), dtype=np.float32)

            batches: List[np.ndarray] = []
            total = len(texts)
            for start in range(0, total, max(1, query_batch_size)):
                chunk = list(texts[start : start + max(1, query_batch_size)])
                response = client.embeddings.create(model=model_cfg.name, input=chunk)
                usage.record_usage(response)
                vectors = [item.embedding for item in response.data]
                if vectors and not vector_dim:
                    vector_dim.append(len(vectors[0]))
                batches.append(np.asarray(vectors, dtype=np.float32))

            matrix = np.vstack(batches) if batches else np.empty((0, 0), dtype=np.float32)
            return _normalize(matrix)

        def _dim() -> int:
            return vector_dim[0] if vector_dim else 0

        return encode_documents, encode_query, encode_query_batch, usage, _dim

    def build_hf_embedding_functions(
        self,
        *,
        model_cfg: ModelConfig,
        model_type: ModelType,
        device: str,
        index_batch_size: int,
        query_batch_size: int,
        normalize_embeddings: bool,
        logger: logging.Logger,
    ) -> tuple[Callable[[Sequence[str]], np.ndarray], Callable[[str], np.ndarray]]:
        model_name = model_cfg.name
        loader = (model_cfg.loader or "").lower()
        torch_device = torch.device(device)

        logger.info(
            "Loading Hugging Face model '%s' (type=%s, loader=%s) on device=%s",
            model_name,
            model_type.value,
            loader or "default",
            device,
        )

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            if tokenizer.eos_token:
                tokenizer.pad_token = tokenizer.eos_token
            else:
                tokenizer.add_special_tokens({"pad_token": "<pad>"})

        if model_type is ModelType.SEQ2SEQ:
            base_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            base_model.resize_token_embeddings(len(tokenizer))
            encoder = base_model.get_encoder()
            encoder.to(torch_device)
            encoder.eval()
            hidden_dim = encoder.config.d_model

            def _forward(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                with torch.inference_mode():
                    outputs = encoder(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        return_dict=True,
                    )
                    hidden_states = outputs.last_hidden_state
                return hidden_states

        elif model_type is ModelType.DECODER_ONLY:
            base_model = AutoModelForCausalLM.from_pretrained(model_name)
            base_model.resize_token_embeddings(len(tokenizer))
            base_model.to(torch_device)
            base_model.eval()
            hidden_dim = base_model.config.hidden_size

            def _forward(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                with torch.inference_mode():
                    outputs = base_model(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs.get("attention_mask"),
                        output_hidden_states=True,
                        return_dict=True,
                    )
                    hidden_states = outputs.hidden_states[-1]
                return hidden_states

        else:
            base_model = AutoModel.from_pretrained(model_name)
            if hasattr(base_model, "resize_token_embeddings"):
                base_model.resize_token_embeddings(len(tokenizer))
            base_model.to(torch_device)
            base_model.eval()
            hidden_dim = base_model.config.hidden_size

            def _forward(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                with torch.inference_mode():
                    outputs = base_model(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs.get("attention_mask"),
                        return_dict=True,
                    )
                    hidden_states = outputs.last_hidden_state
                return hidden_states

        def _tokenize_batch(texts: Sequence[str]) -> dict[str, torch.Tensor]:
            batch = tokenizer(
                list(texts),
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            if "attention_mask" not in batch:
                batch["attention_mask"] = torch.ones_like(batch["input_ids"])
            if tokenizer.pad_token_id is not None:
                batch["attention_mask"] = batch["attention_mask"].to(torch.long)
            return {key: value.to(torch_device) for key, value in batch.items()}

        def _encode_texts(texts: Sequence[str], batch_size: int) -> np.ndarray:
            if not texts:
                return np.empty((0, hidden_dim), dtype=np.float32)
            vectors: List[np.ndarray] = []
            for start in range(0, len(texts), batch_size):
                chunk = texts[start : start + batch_size]
                inputs = _tokenize_batch(chunk)
                hidden_states = _forward(inputs)
                pooled = self.masked_mean(hidden_states, inputs.get("attention_mask"))
                batch_vectors = pooled.to(torch.float32).cpu().numpy()
                if normalize_embeddings:
                    batch_vectors = self.normalize_numpy(batch_vectors)
                vectors.append(batch_vectors)
            return np.vstack(vectors) if vectors else np.empty((0, hidden_dim), dtype=np.float32)

        def encode_documents(texts: Sequence[str]) -> np.ndarray:
            return _encode_texts(texts, index_batch_size)

        def encode_query(text: str) -> np.ndarray:
            vectors = _encode_texts([text], query_batch_size)
            return vectors.reshape(-1)

        return encode_documents, encode_query

    @staticmethod
    def validate_seeded_vectors(
        client: weaviate.Client,
        run: ExperimentRun,
        translation_units: Sequence[TranslationUnit],
        embeddings: np.ndarray,
        logger: logging.Logger,
        *,
        max_checks: int = 2,
    ) -> None:
        if embeddings.size == 0 or not translation_units:
            return

        checks = min(max_checks, len(translation_units))
        successful = 0

        for idx in range(checks):
            vector = embeddings[idx]
            unit = translation_units[idx]
            try:
                response = (
                    client.query.get(run.collection_name, ["source", "target"])
                    .with_near_vector({"vector": vector.tolist()})
                    .with_additional(["distance", "certainty"])
                    .with_limit(1)
                    .do()
                )
            except Exception as exc:  # pragma: no cover - network guard
                logger.warning(
                    "Skipping vector validation for '%s' due to query error: %s",
                    run.collection_name,
                    exc,
                )
                return

            hits = (
                response.get("data", {})
                .get("Get", {})
                .get(run.collection_name, [])
            )
            if not hits:
                logger.warning(
                    "Vector validation returned no results for seed check #%d (expected source='%s').",
                    idx + 1,
                    unit.source,
                )
                continue

            hit = hits[0]
            retrieved_source = hit.get("source")
            if retrieved_source == unit.source:
                successful += 1
                continue

            additional = hit.get("_additional", {}) or {}
            distance = additional.get("distance")
            certainty = additional.get("certainty")

            def _fmt(value: object) -> object:
                if isinstance(value, (float, int, np.floating)):  # type: ignore[arg-type]
                    return f"{float(value):.4f}"
                return value

            logger.warning(
                "Vector validation mismatch for seed check #%d: expected source='%s', got source='%s' (distance=%s, certainty=%s).",
                idx + 1,
                unit.source,
                retrieved_source,
                _fmt(distance),
                _fmt(certainty),
            )

        if successful:
            logger.info(
                "Validated %d/%d seeded vectors via nearVector spot-check for collection '%s'.",
                successful,
                checks,
                run.collection_name,
            )

    @staticmethod
    def query_weaviate_candidates(
        *,
        client: weaviate.Client,
        run: ExperimentRun,
        query_vector: np.ndarray,
        limit: int,
        logger: logging.Logger,
        return_properties: Sequence[str] | None = None,
    ) -> List[dict[str, object]]:
        properties = ["source", "target"]
        if return_properties:
            for field in return_properties:
                if field not in properties:
                    properties.append(field)
        try:
            response = (
                client.query.get(run.collection_name, properties)
                .with_near_vector({"vector": query_vector.tolist()})
                .with_additional(["distance", "certainty"])
                .with_limit(limit)
                .do()
            )
        except Exception as exc:  # pragma: no cover - network guard
            logger.warning(
                "Weaviate query failed for collection '%s': %s",
                run.collection_name,
                exc,
            )
            return []

        hits = (
            response.get("data", {})
            .get("Get", {})
            .get(run.collection_name, [])
            if isinstance(response, dict)
            else []
        )

        candidates: List[dict[str, object]] = []
        for hit in hits:
            additional = hit.get("_additional", {}) or {}
            certainty_raw = additional.get("certainty")
            distance_raw = additional.get("distance")

            certainty: Optional[float] = None
            distance: Optional[float] = None
            if isinstance(certainty_raw, (int, float, np.floating)):
                certainty = float(certainty_raw)
            if isinstance(distance_raw, (int, float, np.floating)):
                distance = float(distance_raw)

            score = 0.0
            if certainty is not None:
                score = certainty
            elif distance is not None:
                score = 1.0 - distance

            candidate: dict[str, object] = {
                "source": hit.get("source", ""),
                "target": hit.get("target", ""),
                "semantic_score": float(score),
                "semantic_certainty": certainty,
                "semantic_distance": distance,
            }
            for field in properties:
                if field in {"source", "target"}:
                    continue
                candidate[field] = hit.get(field, "")
            candidates.append(candidate)
        return candidates

    @staticmethod
    def query_weaviate_top1(
        client: weaviate.Client,
        run: ExperimentRun,
        query_vector: np.ndarray,
        logger: logging.Logger,
    ) -> Optional[tuple[str, str, float, Optional[float], Optional[float]]]:
        try:
            response = (
                client.query.get(run.collection_name, ["source", "target"])
                .with_near_vector({"vector": query_vector.tolist()})
                .with_additional(["distance", "certainty"])
                .with_limit(1)
                .do()
            )
        except Exception as exc:  # pragma: no cover - network guard
            logger.warning(
                "Weaviate query failed for collection '%s': %s",
                run.collection_name,
                exc,
            )
            return None

        hits = (
            response.get("data", {})
            .get("Get", {})
            .get(run.collection_name, [])
            if isinstance(response, dict)
            else []
        )
        if not hits:
            logger.warning(
                "Weaviate query returned no results for collection '%s'.",
                run.collection_name,
            )
            return None

        hit = hits[0]
        additional = hit.get("_additional", {}) or {}
        distance_raw = additional.get("distance")
        certainty_raw = additional.get("certainty")

        score = 0.0
        if certainty_raw is not None:
            try:
                score = float(certainty_raw)
            except (TypeError, ValueError):
                score = 0.0
        elif distance_raw is not None:
            try:
                score = 1.0 - float(distance_raw)
            except (TypeError, ValueError):
                score = 0.0

        def _coerce(value: object) -> Optional[float]:
            if isinstance(value, (float, int, np.floating)):  # type: ignore[arg-type]
                return float(value)
            return None

        return (
            hit.get("source", ""),
            hit.get("target", ""),
            score,
            _coerce(distance_raw),
            _coerce(certainty_raw),
        )

    @staticmethod
    def query_bm25_topk(
        *,
        client: weaviate.Client,
        run: ExperimentRun,
        query_text: str,
        top_k: int,
        logger: logging.Logger,
        return_properties: Sequence[str] | None = None,
    ) -> List[dict[str, object]]:
        properties = ["source", "target"]
        if return_properties:
            for field in return_properties:
                if field not in properties:
                    properties.append(field)
        try:
            response = (
                client.query.get(run.collection_name, properties)
                .with_bm25(query=query_text, properties=["source"])
                .with_additional(["score"])
                .with_limit(top_k)
                .do()
            )
        except Exception as exc:  # pragma: no cover - network guard
            raise ConfigError(f"BM25 query failed for collection '{run.collection_name}': {exc}") from exc

        hits = (
            response.get("data", {})
            .get("Get", {})
            .get(run.collection_name, [])
            if isinstance(response, dict)
            else []
        )

        candidates: List[dict[str, object]] = []
        for hit in hits:
            additional = hit.get("_additional", {}) or {}
            score_raw = additional.get("score", 0.0)
            score = 0.0
            if isinstance(score_raw, (int, float, np.floating)):
                score = float(score_raw)
            elif isinstance(score_raw, str):
                try:
                    score = float(score_raw)
                except ValueError:
                    score = 0.0
            candidate: dict[str, object] = {
                "source": hit.get("source", ""),
                "target": hit.get("target", ""),
                "bm25_raw_score": score,
                "bm25_score": score,
            }
            for field in properties:
                if field in {"source", "target"}:
                    continue
                candidate[field] = hit.get(field, "")
            candidates.append(candidate)
        return candidates

    @staticmethod
    def normalize_method_scores(
        candidates: Sequence[dict[str, object]],
        score_key: str,
        normalized_key: str,
    ) -> None:
        values: List[float] = []
        for candidate in candidates:
            raw = candidate.get(score_key)
            if isinstance(raw, (int, float, np.floating)):
                values.append(float(raw))
        if not values:
            for candidate in candidates:
                candidate[normalized_key] = 0.0
            return
        min_value = min(values)
        max_value = max(values)
        if max_value == min_value:
            for candidate in candidates:
                candidate[normalized_key] = 1.0
            return
        span = max_value - min_value
        for candidate in candidates:
            raw = candidate.get(score_key)
            if isinstance(raw, (int, float, np.floating)):
                candidate[normalized_key] = (float(raw) - min_value) / span
            else:
                candidate[normalized_key] = 0.0

    def apply_reranker(
        self,
        *,
        query_text: str,
        candidates: List[dict[str, object]],
        config: RerankerConfig,
        logger: logging.Logger,
    ) -> tuple[List[dict[str, object]], float]:
        if not candidates:
            return candidates, 0.0

        model = self._load_reranker(config, logger)
        pairs = [(query_text, candidate.get("source", "")) for candidate in candidates]

        start = time.perf_counter()
        try:
            scores = model.predict(pairs, batch_size=config.batch_size)
        except Exception as exc:  # pragma: no cover - dependency guard
            elapsed = time.perf_counter() - start
            logger.warning("Reranker '%s' inference failed: %s", config.model_name, exc)
            return candidates, elapsed
        elapsed = time.perf_counter() - start

        for candidate, score in zip(candidates, scores):
            candidate["reranker_score"] = float(score)
        candidates.sort(key=lambda item: item.get("reranker_score", 0.0), reverse=True)
        return candidates, elapsed

    def process_candidates(
        self,
        *,
        query_text: str,
        candidates: List[dict[str, object]],
        top_k: int,
        base_sort_key: str,
        apply_reranker: bool,
        reranker_cfg: RerankerConfig | None,
        logger: logging.Logger,
        reranked_sort_key: str = "reranker_score",
    ) -> CandidatePipelineResult:
        """Shared rerank/sort/trim helper to keep strategy logic in sync."""

        final_candidates = list(candidates)
        rerank_latency = 0.0
        sort_key = base_sort_key

        if apply_reranker:
            if reranker_cfg is None:
                raise ConfigError("Reranker configuration is required when reranking is enabled.")
            final_candidates, rerank_latency = self.apply_reranker(
                query_text=query_text,
                candidates=final_candidates,
                config=reranker_cfg,
                logger=logger,
            )
            sort_key = reranked_sort_key

        final_candidates = sorted(final_candidates, key=lambda item: item.get(sort_key, 0.0), reverse=True)
        if len(final_candidates) > top_k:
            final_candidates = final_candidates[:top_k]

        return CandidatePipelineResult(
            candidates=final_candidates,
            rerank_latency=rerank_latency,
            sort_key=sort_key,
        )

    def _load_reranker(self, config: RerankerConfig, logger: logging.Logger):
        cached = self._rerankers.get(config.model_name)
        if cached is not None:
            return cached

        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ConfigError(
                "Reranker support requires 'sentence-transformers'. Install it via 'pip install sentence-transformers'."
            ) from exc

        device = resolve_device(config.device, logger=logger)
        logger.info("Loading reranker '%s' on device=%s", config.model_name, device)
        model = CrossEncoder(config.model_name, device=device)
        self._rerankers[config.model_name] = model
        return model

    def compose_run_metrics(
        self,
        *,
        run: ExperimentRun,
        top_k: int,
        candidate_pool_size: int,
        total_queries: int,
        retrieval_latencies: Sequence[float],
        rerank_latencies: Sequence[float],
        total_latencies: Sequence[float],
        index_time_seconds: float,
        pipeline: str,
        query_embedding_dim: int,
        index_performed: bool,
        results_per_query: Sequence[int],
        extra: Dict[str, object] | None = None,
    ) -> Dict[str, object]:
        metrics: Dict[str, object] = {
            "experiment": run.experiment.name,
            "model_name": run.experiment.model.name,
            "matching_mode": run.experiment.matching_mode.value,
            "seed": run.seed,
            "vector_collection": run.collection_name,
            "vector_store_url": run.experiment.vector_store.url,
            "pipeline": pipeline,
            "top_k": top_k,
            "candidate_pool_size": candidate_pool_size,
            "total_queries": total_queries,
            "index_time_seconds": self.maybe_round(index_time_seconds),
            "index_performed": index_performed,
            "query_embedding_dim": query_embedding_dim,
            "retrieval_latency_seconds": self.summarize_series(retrieval_latencies),
            "total_latency_seconds": self.summarize_series(total_latencies),
        }
        metrics["rerank_latency_seconds"] = self.summarize_series(rerank_latencies)
        metrics["results_per_query"] = self.summarize_series(results_per_query)
        empty_results = sum(1 for count in results_per_query if count == 0)
        metrics["empty_result_queries"] = int(empty_results)
        metrics["total_predictions_recorded"] = int(sum(results_per_query))
        total_runtime = index_time_seconds + sum(total_latencies)
        metrics["total_runtime_seconds"] = self.maybe_round(total_runtime)
        metrics["average_queries_per_second"] = self.maybe_round(
            total_queries / total_runtime if total_runtime > 0 else 0.0
        )
        if extra:
            metrics.update(extra)
        return metrics

    @staticmethod
    def summarize_series(values: Sequence[float]) -> Dict[str, float]:
        if not values:
            return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
        array = np.asarray(values, dtype=np.float64)
        summary = {
            "count": int(array.size),
            "mean": float(np.mean(array)),
            "p50": float(np.percentile(array, 50)),
            "p95": float(np.percentile(array, 95)),
            "max": float(np.max(array)),
        }
        return {key: round(value, 6) if isinstance(value, float) else value for key, value in summary.items()}

    @staticmethod
    def maybe_round(value: object, digits: int = 6) -> object:
        if isinstance(value, (int, float, np.floating)):
            return round(float(value), digits)
        if value is None:
            return ""
        return value

    @staticmethod
    def masked_mean(hidden_states: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
        if attention_mask is None:
            return hidden_states.mean(dim=1)
        mask = attention_mask.unsqueeze(-1).type_as(hidden_states)
        summed = (hidden_states * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        return summed / counts

    @staticmethod
    def normalize_numpy(matrix: np.ndarray) -> np.ndarray:
        if matrix.size == 0:
            return matrix
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return matrix / norms
