"""YAML-backed configuration layer for TM retrieval experiments."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


class ConfigError(RuntimeError):
    """Raised when configuration data is invalid or incomplete."""


@dataclass(slots=True)
class DatasetConfig:
    path: Path
    source_field: str
    target_field: str
    metadata_fields: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetConfig":
        try:
            path = Path(data["path"])
            source_field = data["source_field"]
            target_field = data["target_field"]
        except KeyError as exc:  # pragma: no cover - defensive guard
            raise ConfigError(f"Missing dataset configuration key: {exc}") from exc

        metadata_fields = data.get("metadata_fields", []) or []
        return cls(path=path, source_field=source_field, target_field=target_field, metadata_fields=list(metadata_fields))


@dataclass(slots=True)
class LevenshteinConfig:
    top_k: int = 5
    processor: str = "WRatio"

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "LevenshteinConfig":
        data = data or {}
        defaults = cls()
        return cls(
            top_k=int(data.get("top_k", defaults.top_k)),
            processor=str(data.get("processor", defaults.processor)),
        )


@dataclass(slots=True)
class SemanticModelConfig:
    provider: str
    model_name: str
    batch_size: int = 32
    device: Optional[str] = None
    api_key_env: Optional[str] = None
    api_base: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticModelConfig":
        defaults = cls(provider="hf", model_name="intfloat/e5-base")
        provider_raw = data.get("provider", defaults.provider)
        provider = str(provider_raw).lower() if provider_raw is not None else defaults.provider
        model_name = data.get("model_name", defaults.model_name)
        allowed_providers = {"hf", "huggingface", "openai", "fireworks"}
        if provider not in allowed_providers:
            allowed = ", ".join(sorted(allowed_providers))
            raise ConfigError(f"Invalid semantic model provider '{provider}'. Expected one of: {allowed}")

        return cls(
            provider=str(provider),
            model_name=str(model_name),
            batch_size=int(data.get("batch_size", cls.__dataclass_fields__["batch_size"].default)),
            device=data.get("device"),
            api_key_env=data.get("api_key_env"),
            api_base=data.get("api_base"),
        )


@dataclass(slots=True)
class VectorDBConfig:
    host: str = "http://localhost"
    port: int = 8080
    index_name: str = "TranslationUnit"

    @property
    def url(self) -> str:
        return f"{self.host}:{self.port}"

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "VectorDBConfig":
        data = data or {}
        defaults = cls()
        return cls(
            host=str(data.get("host", defaults.host)),
            port=int(data.get("port", defaults.port)),
            index_name=str(data.get("index_name", defaults.index_name)),
        )


@dataclass(slots=True)
class SemanticConfig:
    top_k: int = 5
    model: SemanticModelConfig = field(default_factory=lambda: SemanticModelConfig(provider="hf", model_name="intfloat/e5-base"))
    vector_db: VectorDBConfig = field(default_factory=VectorDBConfig)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "SemanticConfig":
        data = data or {}
        model = SemanticModelConfig.from_dict(data.get("model", {}))
        vector_db = VectorDBConfig.from_dict(data.get("vector_db"))
        defaults = cls()
        return cls(top_k=int(data.get("top_k", defaults.top_k)), model=model, vector_db=vector_db)


@dataclass(slots=True)
class HybridConfig:
    sequence: List[str] = field(default_factory=lambda: ["levenshtein", "semantic"])

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "HybridConfig":
        data = data or {}
        defaults = cls()
        sequence = data.get("sequence") or defaults.sequence
        return cls(sequence=list(sequence))


def _coerce_bool(value: object, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y"}:
            return True
        if normalized in {"0", "false", "no", "n"}:
            return False
    raise ConfigError(f"Invalid boolean for '{field_name}': {value!r}")


@dataclass(slots=True)
class PensieveConfig:
    tm_directory: Path
    source_language: str
    target_language: str
    threshold: int = 95
    max_hits: int = 25
    use_server: bool = False
    server_url: Optional[str] = None
    okapi_home: Optional[Path] = None

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "PensieveConfig":
        if not data:
            raise ConfigError("pensieve configuration requires tm_directory, source_language, and target_language.")
        try:
            tm_directory = Path(data["tm_directory"])
            source_language = str(data["source_language"]).strip()
            target_language = str(data["target_language"]).strip()
        except KeyError as exc:  # pragma: no cover - defensive guard
            raise ConfigError(f"Missing pensieve configuration key: {exc}") from exc
        if not source_language or not target_language:
            raise ConfigError("pensieve.source_language and pensieve.target_language must be non-empty.")

        threshold_default = cls.__dataclass_fields__["threshold"].default
        threshold_raw = data.get("threshold", threshold_default)
        try:
            threshold = int(threshold_raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid pensieve.threshold: {threshold_raw!r}") from exc
        if threshold < 0 or threshold > 100:
            raise ConfigError("pensieve.threshold must be between 0 and 100.")

        max_hits_default = cls.__dataclass_fields__["max_hits"].default
        max_hits_raw = data.get("max_hits", max_hits_default)
        try:
            max_hits = int(max_hits_raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid pensieve.max_hits: {max_hits_raw!r}") from exc
        if max_hits <= 0:
            raise ConfigError("pensieve.max_hits must be a positive integer.")

        use_server_default = cls.__dataclass_fields__["use_server"].default
        use_server = _coerce_bool(data.get("use_server", use_server_default), field_name="pensieve.use_server")
        server_url = data.get("server_url")
        if use_server:
            if not server_url:
                raise ConfigError("pensieve.server_url is required when pensieve.use_server is true.")
            server_url = str(server_url).strip()
        else:
            server_url = None

        okapi_home_raw = data.get("okapi_home") or os.environ.get("OKAPI_HOME")
        okapi_home = Path(okapi_home_raw).expanduser() if okapi_home_raw else None

        return cls(
            tm_directory=tm_directory,
            source_language=source_language,
            target_language=target_language,
            threshold=threshold,
            max_hits=max_hits,
            use_server=use_server,
            server_url=server_url,
            okapi_home=okapi_home,
        )


@dataclass(slots=True)
class ExperimentConfig:
    dataset: DatasetConfig
    levenshtein: LevenshteinConfig = field(default_factory=LevenshteinConfig)
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    hybrid: HybridConfig = field(default_factory=HybridConfig)
    pensieve: Optional[PensieveConfig] = None


def load_config(path: Path | str) -> ExperimentConfig:
    """Load an experiment configuration from a YAML file."""
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    dataset_cfg = DatasetConfig.from_dict(payload.get("dataset", {}))
    levenshtein_cfg = LevenshteinConfig.from_dict(payload.get("levenshtein"))
    semantic_cfg = SemanticConfig.from_dict(payload.get("semantic"))
    hybrid_cfg = HybridConfig.from_dict(payload.get("hybrid"))
    pensieve_cfg = None
    if "pensieve" in payload and payload.get("pensieve") is not None:
        pensieve_cfg = PensieveConfig.from_dict(payload.get("pensieve") or {})

    return ExperimentConfig(
        dataset=dataset_cfg,
        levenshtein=levenshtein_cfg,
        semantic=semantic_cfg,
        hybrid=hybrid_cfg,
        pensieve=pensieve_cfg,
    )
