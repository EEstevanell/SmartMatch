"""Dataclasses and utilities for experiment-driven retrieval runs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import yaml

from tm_retrieval.config import ConfigError, PensieveConfig

try:  # pragma: no cover - optional dependency guard
    import pycountry
except ImportError:  # pragma: no cover - optional dependency guard
    pycountry = None


DEFAULT_WEAVIATE_URL = "http://localhost:8080"
DEFAULT_PROMPT_TEMPLATE = "{text}"


class ModelType(str, Enum):
    """Supported high-level model families for retrieval experiments."""

    FUZZY = "fuzzy"
    BM25 = "bm25"
    TRANSFORMER = "transformer"
    SENTENCE_EMBEDDING = "sentence-embedding"
    DECODER_ONLY = "decoder-only"
    SEQ2SEQ = "seq2seq"
    # TODO: support traditional word embeddings alongside sentence embeddings.
    # TODO: support LLM-powered embeddings across decoder-only and encoder-decoder backends.

    @classmethod
    def from_value(cls, value: str) -> "ModelType":
        try:
            return cls(value.lower())
        except ValueError as exc:  # pragma: no cover - defensive guard
            allowed = ", ".join(sorted(member.value for member in cls))
            raise ConfigError(f"Invalid model.type '{value}'. Expected one of: {allowed}") from exc


class MatchingMode(str, Enum):
    """Experiment-level matching strategies."""

    STANDARD = "standard"
    HYBRID = "hybrid"
    RERANK = "rerank"

    @classmethod
    def from_value(cls, value: str) -> "MatchingMode":
        try:
            return cls(value.lower())
        except ValueError as exc:  # pragma: no cover - defensive guard
            allowed = ", ".join(sorted(member.value for member in cls))
            raise ConfigError(f"Invalid matching_mode '{value}'. Expected one of: {allowed}") from exc


def _parse_bool(value: object, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y"}:
            return True
        if normalized in {"false", "0", "no", "n"}:
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    raise ConfigError(f"Invalid boolean for '{field_name}': {value!r}")


def _parse_float(value: object, *, field_name: str, allow_zero: bool = False) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid numeric value for '{field_name}': {value!r}") from exc
    if not allow_zero and parsed <= 0:
        raise ConfigError(f"'{field_name}' must be greater than 0.")
    if allow_zero and parsed < 0:
        raise ConfigError(f"'{field_name}' must be non-negative.")
    return parsed


def _normalize_optional_str(value: object | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_country_code(value: object | None) -> str | None:
    code = _normalize_optional_str(value)
    if not code:
        return None
    code = code.upper()

    if len(code) == 2:
        if pycountry is None:
            raise ConfigError(
                "telemetry.country_code provided as ISO-2 but the 'pycountry' dependency is missing. "
                "Install tm-retrieval with its dependencies or provide an ISO-3 code."
            )
        country = pycountry.countries.get(alpha_2=code)
        if country is None:
            raise ConfigError(f"Unknown ISO alpha-2 country code '{code}' for telemetry.country_code.")
        return country.alpha_3

    if len(code) == 3:
        if pycountry is not None:
            country = pycountry.countries.get(alpha_3=code)
            if country is None:
                raise ConfigError(f"Unknown ISO alpha-3 country code '{code}' for telemetry.country_code.")
        return code

    raise ConfigError("telemetry.country_code must be a 2- or 3-letter ISO code.")


@dataclass(slots=True)
class TelemetryConfig:
    """Default telemetry sampling behavior baked into experiment configs."""

    enabled: bool = True
    sampling_interval_seconds: float = 1.0
    include_cpu_metrics: bool = True
    include_gpu_metrics: bool = True
    include_emissions: bool = True
    watchdog_timeout_seconds: float = 30.0
    max_overhead_ratio: float = 0.05
    country_code: str | None = None
    region: str | None = None
    cloud_provider: str | None = None
    cloud_region: str | None = None
    power_usage_effectiveness: float | None = None

    MIN_INTERVAL_SECONDS = 0.2

    @classmethod
    def from_dict(cls, data: Dict[str, Any] | None) -> "TelemetryConfig":
        config_defined = data is not None
        data = data or {}
        defaults = cls()

        enabled_raw = data.get("enabled", defaults.enabled)
        enabled = _parse_bool(enabled_raw, field_name="telemetry.enabled")
        if config_defined and not enabled:
            raise ConfigError("telemetry.enabled must be True whenever telemetry is configured in an experiment.")

        interval_raw = data.get("sampling_interval_seconds", defaults.sampling_interval_seconds)
        interval = _parse_float(interval_raw, field_name="telemetry.sampling_interval_seconds")
        if interval < cls.MIN_INTERVAL_SECONDS:
            raise ConfigError(
                f"telemetry.sampling_interval_seconds must be >= {cls.MIN_INTERVAL_SECONDS} seconds."
            )

        include_cpu = _parse_bool(data.get("include_cpu_metrics", defaults.include_cpu_metrics), field_name="telemetry.include_cpu_metrics")
        include_gpu = _parse_bool(data.get("include_gpu_metrics", defaults.include_gpu_metrics), field_name="telemetry.include_gpu_metrics")
        include_emissions = _parse_bool(
            data.get("include_emissions", defaults.include_emissions),
            field_name="telemetry.include_emissions",
        )

        watchdog_raw = data.get("watchdog_timeout_seconds", defaults.watchdog_timeout_seconds)
        watchdog = _parse_float(watchdog_raw, field_name="telemetry.watchdog_timeout_seconds")

        overhead_raw = data.get("max_overhead_ratio", defaults.max_overhead_ratio)
        overhead = float(overhead_raw)
        if overhead <= 0 or overhead >= 1:
            raise ConfigError("telemetry.max_overhead_ratio must be between 0 and 1 (exclusive).")

        pue_raw = data.get("power_usage_effectiveness", defaults.power_usage_effectiveness)
        pue = None
        if pue_raw is not None:
            pue = _parse_float(pue_raw, field_name="telemetry.power_usage_effectiveness")

        return cls(
            enabled=enabled,
            sampling_interval_seconds=interval,
            include_cpu_metrics=include_cpu,
            include_gpu_metrics=include_gpu,
            include_emissions=include_emissions,
            watchdog_timeout_seconds=watchdog,
            max_overhead_ratio=overhead,
            country_code=_normalize_country_code(data.get("country_code", defaults.country_code)),
            region=_normalize_optional_str(data.get("region", defaults.region)),
            cloud_provider=_normalize_optional_str(data.get("cloud_provider", defaults.cloud_provider)),
            cloud_region=_normalize_optional_str(data.get("cloud_region", defaults.cloud_region)),
            power_usage_effectiveness=pue,
        )

    def apply_overrides(self, overrides: "TelemetryRuntimeOptions | None") -> "TelemetryConfig":
        if overrides is None:
            return self
        updated = replace(self)
        if overrides.enabled is not None:
            updated.enabled = overrides.enabled
        if overrides.sampling_interval_seconds is not None:
            interval = overrides.sampling_interval_seconds
            if interval < self.MIN_INTERVAL_SECONDS:
                raise ConfigError(
                    f"telemetry interval override must be >= {self.MIN_INTERVAL_SECONDS} seconds (got {interval})."
                )
            updated.sampling_interval_seconds = interval
        if overrides.country_code is not None:
            updated.country_code = _normalize_country_code(overrides.country_code)
        if overrides.region is not None:
            updated.region = overrides.region
        if overrides.cloud_provider is not None:
            updated.cloud_provider = overrides.cloud_provider
        if overrides.cloud_region is not None:
            updated.cloud_region = overrides.cloud_region
        if overrides.power_usage_effectiveness is not None:
            updated.power_usage_effectiveness = overrides.power_usage_effectiveness
        return updated


@dataclass(slots=True)
class TelemetryRuntimeOptions:
    """Per-run overrides supplied via CLI flags."""

    enabled: bool | None = None
    sampling_interval_seconds: float | None = None
    country_code: str | None = None
    region: str | None = None
    cloud_provider: str | None = None
    cloud_region: str | None = None
    power_usage_effectiveness: float | None = None

    def has_overrides(self) -> bool:
        return any(
            value is not None
            for value in (
                self.enabled,
                self.sampling_interval_seconds,
                self.country_code,
                self.region,
                self.cloud_provider,
                self.cloud_region,
                self.power_usage_effectiveness,
            )
        )


@dataclass(slots=True)
class ModelConfig:
    """Configuration for a single retrieval model."""

    type: ModelType
    name: str
    loader: str | None = None
    device: str | None = None
    batch_size: int | None = None
    query_batch_size: int | None = None
    document_prompt: str = DEFAULT_PROMPT_TEMPLATE
    query_prompt: str = DEFAULT_PROMPT_TEMPLATE
    normalize_embeddings: bool = True
    provider: str | None = None
    api_key_env: str | None = None
    api_base: str | None = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        try:
            model_type = ModelType.from_value(data["type"])
            model_name = str(data["model_name"])
        except KeyError as exc:  # pragma: no cover - defensive guard
            raise ConfigError(f"Missing model configuration key: {exc}") from exc

        loader = data.get("loader")
        device = data.get("device")
        batch_size_raw = data.get("batch_size")
        batch_size: int | None
        if batch_size_raw is None:
            batch_size = None
        else:
            try:
                batch_size = int(batch_size_raw)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"Invalid model.batch_size value: {batch_size_raw!r}") from exc
            if batch_size <= 0:
                raise ConfigError("model.batch_size must be a positive integer.")

        query_batch_size_raw = data.get("query_batch_size")
        query_batch_size: int | None
        if query_batch_size_raw is None:
            query_batch_size = None
        else:
            try:
                query_batch_size = int(query_batch_size_raw)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"Invalid model.query_batch_size value: {query_batch_size_raw!r}") from exc
            if query_batch_size <= 0:
                raise ConfigError("model.query_batch_size must be a positive integer.")

        document_prompt_raw = data.get("document_prompt", DEFAULT_PROMPT_TEMPLATE)
        if document_prompt_raw is None:
            document_prompt = DEFAULT_PROMPT_TEMPLATE
        else:
            document_prompt = str(document_prompt_raw)
        if "{text}" not in document_prompt:
            raise ConfigError("model.document_prompt must include '{text}' placeholder.")

        query_prompt_raw = data.get("query_prompt", DEFAULT_PROMPT_TEMPLATE)
        if query_prompt_raw is None:
            query_prompt = DEFAULT_PROMPT_TEMPLATE
        else:
            query_prompt = str(query_prompt_raw)
        if "{text}" not in query_prompt:
            raise ConfigError("model.query_prompt must include '{text}' placeholder.")

        normalize_raw = data.get("normalize_embeddings", True)
        if isinstance(normalize_raw, bool):
            normalize_embeddings = normalize_raw
        elif isinstance(normalize_raw, str):
            normalized = normalize_raw.strip().lower()
            if normalized in {"true", "1", "yes", "y"}:
                normalize_embeddings = True
            elif normalized in {"false", "0", "no", "n"}:
                normalize_embeddings = False
            else:
                raise ConfigError(
                    f"Invalid model.normalize_embeddings value: {normalize_raw!r}. Expected boolean."
                )
        elif isinstance(normalize_raw, (int, float)):
            normalize_embeddings = bool(normalize_raw)
        else:
            raise ConfigError(
                f"Invalid model.normalize_embeddings type: {type(normalize_raw).__name__}. Expected bool."
            )
        provider = data.get("provider")
        if provider is not None:
            provider = str(provider).lower()
            allowed = {"hf", "huggingface", "openai", "fireworks", "bm25", "okapi"}
            if provider not in allowed:
                raise ConfigError(f"Invalid model.provider '{provider}'. Expected one of: {', '.join(sorted(allowed))}")

        return cls(
            type=model_type,
            name=model_name,
            loader=str(loader) if loader else None,
            device=str(device) if device else None,
            batch_size=batch_size,
            query_batch_size=query_batch_size,
            document_prompt=document_prompt,
            query_prompt=query_prompt,
            normalize_embeddings=normalize_embeddings,
            provider=provider,
            api_key_env=str(data.get("api_key_env")) if data.get("api_key_env") else None,
            api_base=str(data.get("api_base")) if data.get("api_base") else None,
        )


@dataclass(slots=True)
class RerankerConfig:
    """Optional reranking model applied on top of retrieved candidates."""

    model_name: str
    batch_size: int = 16
    device: str | None = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RerankerConfig":
        if not data:
            raise ConfigError("reranker configuration cannot be empty.")
        try:
            model_name = str(data["model_name"])
        except KeyError as exc:  # pragma: no cover - defensive guard
            raise ConfigError("reranker.model_name is required when reranker is configured.") from exc
        batch_size_default = cls.__dataclass_fields__["batch_size"].default  # type: ignore[index]
        batch_size_raw = data.get("batch_size", batch_size_default)
        try:
            batch_size = int(batch_size_raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid reranker.batch_size value: {batch_size_raw!r}") from exc
        if batch_size <= 0:
            raise ConfigError("reranker.batch_size must be a positive integer.")

        device = data.get("device")
        if device is not None:
            device = str(device)
        return cls(model_name=model_name, batch_size=batch_size, device=device)


@dataclass(slots=True)
class RetrievalConfig:
    """Retrieval-time options shared across experiment types."""

    top_k: int = 5
    candidate_pool_size: Optional[int] = None
    fusion_weights: Dict[str, float] = field(default_factory=dict)
    include_latency_metrics: bool = True
    reranker: Optional[RerankerConfig] = None

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "RetrievalConfig":
        data = data or {}
        defaults = cls()

        top_k_raw = data.get("top_k", defaults.top_k)
        try:
            top_k = int(top_k_raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid retrieval.top_k value: {top_k_raw!r}") from exc
        if top_k <= 0:
            raise ConfigError("retrieval.top_k must be a positive integer.")

        pool_raw = data.get("candidate_pool_size")
        if pool_raw is None:
            candidate_pool_size = None
        else:
            try:
                candidate_pool_size = int(pool_raw)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"Invalid retrieval.candidate_pool_size value: {pool_raw!r}") from exc
            if candidate_pool_size <= 0:
                raise ConfigError("retrieval.candidate_pool_size must be a positive integer.")

        fusion_raw = data.get("fusion_weights") or {}
        if not isinstance(fusion_raw, dict):
            raise ConfigError("retrieval.fusion_weights must be a mapping of method -> weight.")
        fusion_weights: Dict[str, float] = {}
        for key, value in fusion_raw.items():
            try:
                fusion_weights[str(key).lower()] = float(value)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"Invalid fusion weight for '{key}': {value!r}") from exc

        include_latency_raw = data.get("include_latency_metrics", defaults.include_latency_metrics)
        include_latency_metrics = bool(include_latency_raw)

        reranker_cfg = None
        reranker_data = data.get("reranker")
        if reranker_data:
            reranker_cfg = RerankerConfig.from_dict(reranker_data)

        instance = cls(
            top_k=top_k,
            candidate_pool_size=candidate_pool_size,
            fusion_weights=fusion_weights,
            include_latency_metrics=include_latency_metrics,
            reranker=reranker_cfg,
        )
        if instance.candidate_pool_size is not None and instance.candidate_pool_size < instance.top_k:
            raise ConfigError("retrieval.candidate_pool_size must be >= retrieval.top_k.")
        if instance.reranker is not None and instance.top_k <= 1:
            raise ConfigError("retrieval.top_k must be greater than 1 when a reranker is configured.")
        return instance

    def candidate_limit(self) -> int:
        """Number of candidates to request from base retrievers before fusion/reranking."""

        if self.candidate_pool_size is not None:
            return max(self.top_k, self.candidate_pool_size)
        if self.reranker is None:
            return self.top_k
        multiplier = 3
        return max(self.top_k, self.top_k * multiplier)

    def weight_for(self, method: str) -> float:
        return self.fusion_weights.get(method.lower(), 0.0)

    def has_fusion_weights(self) -> bool:
        return bool(self.fusion_weights)


@dataclass(slots=True)
class VectorStoreConfig:
    """Vector database settings for model index storage."""

    url: str = DEFAULT_WEAVIATE_URL
    collection_name: str | None = None
    vectorizer: str = "none"
    vector_index_type: str | None = None
    vector_index_config: Dict[str, Any] = field(default_factory=dict)
    module_config: Dict[str, Any] = field(default_factory=dict)
    inverted_index_config: Dict[str, Any] = field(default_factory=dict)
    batch_size: int = 64

    @staticmethod
    def _sanitize_collection_name(value: str) -> str:
        """Convert arbitrary strings into Weaviate-friendly class names."""
        tokens = re.findall(r"[A-Za-z0-9]+", value or "")
        if not tokens:
            return "TmRetriever"
        sanitized = "".join(token.capitalize() for token in tokens)
        if not sanitized:
            return "TmRetriever"
        if sanitized[0].isdigit():
            sanitized = f"C{sanitized}"
        return sanitized

    @classmethod
    def from_dict(cls, data: Dict[str, Any] | None, *, fallback_name: str) -> "VectorStoreConfig":
        data = data or {}
        url = str(data.get("url", DEFAULT_WEAVIATE_URL))
        raw_name = data.get("collection_name")
        collection_name = str(raw_name) if raw_name else cls._sanitize_collection_name(fallback_name)

        vectorizer = str(data.get("vectorizer", "none"))

        module_config_raw = data.get("module_config") or {}
        if not isinstance(module_config_raw, dict):
            raise ConfigError("vector_store.module_config must be a mapping object.")
        module_config = dict(module_config_raw)

        vector_index_config_raw = data.get("vector_index_config") or {}
        if not isinstance(vector_index_config_raw, dict):
            raise ConfigError("vector_store.vector_index_config must be a mapping object.")
        vector_index_config = dict(vector_index_config_raw)

        inverted_index_config_raw = data.get("inverted_index_config") or {}
        if not isinstance(inverted_index_config_raw, dict):
            raise ConfigError("vector_store.inverted_index_config must be a mapping object.")
        inverted_index_config = dict(inverted_index_config_raw)

        vector_index_type_raw = data.get("vector_index_type")
        vector_index_type = str(vector_index_type_raw) if vector_index_type_raw else None

        batch_size_raw = data.get("batch_size")
        if batch_size_raw is None:
            batch_size = 64
        else:
            try:
                batch_size = int(batch_size_raw)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"Invalid vector_store.batch_size value: {batch_size_raw!r}") from exc
            if batch_size <= 0:
                raise ConfigError("vector_store.batch_size must be a positive integer.")

        return cls(
            url=url,
            collection_name=str(collection_name),
            vectorizer=vectorizer,
            vector_index_type=vector_index_type,
            vector_index_config=vector_index_config,
            module_config=module_config,
            inverted_index_config=inverted_index_config,
            batch_size=batch_size,
        )


@dataclass(slots=True)
class DatasetLocations:
    """Input/output folders for experiment data."""

    translation_memories_path: Path
    test_data_path: Path
    output_path: Path
    source_language: str | None = None
    target_language: str | None = None
    max_test_units: int | None = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetLocations":
        try:
            tm_path = Path(data["translation_memories_path"])
            test_path = Path(data["test_data_path"])
            output_path = Path(data["output"])
        except KeyError as exc:  # pragma: no cover - defensive guard
            raise ConfigError(f"Missing dataset path configuration key: {exc}") from exc

        max_test_units_raw = data.get("max_test_units")
        max_test_units: int | None
        if max_test_units_raw is None:
            max_test_units = None
        else:
            try:
                max_test_units = int(max_test_units_raw)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"Invalid 'max_test_units' value: {max_test_units_raw!r}") from exc
            if max_test_units <= 0:
                raise ConfigError("'max_test_units' must be a positive integer.")

        return cls(
            translation_memories_path=tm_path,
            test_data_path=test_path,
            output_path=output_path,
            source_language=data.get("source_language"),
            target_language=data.get("target_language"),
            max_test_units=max_test_units,
        )


@dataclass(slots=True)
class ExperimentDefinition:
    """Single experiment definition loaded from YAML."""

    name: str
    model: ModelConfig
    matching_mode: MatchingMode
    data: DatasetLocations
    vector_store: VectorStoreConfig
    retrieval: RetrievalConfig
    seeds: Sequence[int] = field(default_factory=tuple)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    pensieve: PensieveConfig | None = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentDefinition":
        try:
            name = str(data["name"])
        except KeyError as exc:  # pragma: no cover - defensive guard
            raise ConfigError("Each experiment must define a unique 'name'") from exc

        model_cfg = ModelConfig.from_dict(data.get("model", {}))
        vector_store_cfg = VectorStoreConfig.from_dict(data.get("vector_store"), fallback_name=name)
        matching_mode = MatchingMode.from_value(data.get("matching_mode", MatchingMode.STANDARD.value))
        dataset_locations = DatasetLocations.from_dict(data.get("data", {}))
        retrieval_cfg = RetrievalConfig.from_dict(data.get("retrieval"))
        telemetry_cfg = TelemetryConfig.from_dict(data.get("telemetry"))

        seeds_raw = data.get("seeds", [])
        if not isinstance(seeds_raw, Iterable):
            raise ConfigError(f"Experiment '{name}' seeds must be a list of integers.")

        seeds: List[int] = []
        for idx, value in enumerate(seeds_raw):
            try:
                seeds.append(int(value))
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"Experiment '{name}' seed at index {idx} is not an integer: {value!r}") from exc

        pensieve_cfg = None
        pensieve_data = data.get("pensieve")
        if pensieve_data:
            pensieve_cfg = PensieveConfig.from_dict(pensieve_data)

        return cls(
            name=name,
            model=model_cfg,
            matching_mode=matching_mode,
            data=dataset_locations,
            vector_store=vector_store_cfg,
            retrieval=retrieval_cfg,
            telemetry=telemetry_cfg,
            seeds=tuple(seeds),
            pensieve=pensieve_cfg,
        )

    def iterate_runs(self) -> Iterable["ExperimentRun"]:
        """Expand the experiment definition into per-seed runs."""
        if not self.seeds:
            yield ExperimentRun(experiment=self, seed=None)
            return

        for seed in self.seeds:
            yield ExperimentRun(experiment=self, seed=seed)


@dataclass(slots=True)
class ExperimentRun:
    """Executable combination of an experiment definition with a concrete seed."""

    experiment: ExperimentDefinition
    seed: int | None

    @property
    def collection_name(self) -> str:
        """Name of the backing vector collection shared across seeds."""
        return self.experiment.vector_store.collection_name

    @property
    def retrieval(self) -> RetrievalConfig:
        return self.experiment.retrieval

    @property
    def telemetry(self) -> TelemetryConfig:
        return self.experiment.telemetry


@dataclass(slots=True)
class ExperimentSuite:
    """Container for a suite of experiments loaded from a YAML configuration."""

    experiments: Sequence[ExperimentDefinition]

    def __iter__(self):
        return iter(self.experiments)

    def expand_runs(self) -> Iterable[ExperimentRun]:
        """Yield all per-seed combinations across the experiment suite."""
        for experiment in self.experiments:
            yield from experiment.iterate_runs()


def load_experiment_suite(path: str | Path) -> ExperimentSuite:
    """Load a suite of experiments from a YAML configuration file."""
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Experiment configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    raw_experiments = payload.get("experiments")
    if not raw_experiments:
        raise ConfigError("Experiment configuration must include at least one experiment entry.")

    experiments: List[ExperimentDefinition] = []
    for entry in raw_experiments:
        experiments.append(ExperimentDefinition.from_dict(entry))

    return ExperimentSuite(experiments=tuple(experiments))
