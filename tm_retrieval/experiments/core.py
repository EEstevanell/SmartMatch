"""Core strategy contracts and data containers for experiment runs."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Protocol, Sequence, Tuple

from tm_retrieval.dataset import TranslationUnit

from .config import ExperimentRun, MatchingMode, ModelType, RetrievalConfig


@dataclass(slots=True)
class ExperimentRunResult:
    """Holds metadata about a completed experiment run."""

    run: ExperimentRun
    predictions_path: Path
    metadata_path: Path


@dataclass(slots=True)
class CollectionStatus:
    """Represents the availability of a Weaviate collection for the current run."""

    client: object | None
    exists: bool
    object_count: int


@dataclass(slots=True)
class RunOutputs:
    """Container aggregating per-query predictions and run-level metadata."""

    rows: List[Dict[str, object]]
    metrics: Dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class RunContext:
    """Bundle of inputs passed to strategy implementations."""

    run: ExperimentRun
    translation_units: Sequence[TranslationUnit]
    test_units: Sequence[TranslationUnit]
    collection_status: CollectionStatus
    logger: logging.Logger
    retrieval: RetrievalConfig
    telemetry: Any | None = None


class BaseRunStrategy(Protocol):
    """Contract implemented by every experiment strategy."""

    name: str

    def run(self, context: RunContext) -> RunOutputs: # type: ignore
        """Execute the retrieval strategy."""


StrategyKey = Tuple[ModelType, MatchingMode]
StrategyFactory = Callable[[], BaseRunStrategy]


class StrategyRegistry:
    """Registry keeping track of available strategies."""

    def __init__(self) -> None:
        self._factories: Dict[StrategyKey, StrategyFactory] = {}

    def register(
        self,
        model_type: ModelType,
        matching_mode: MatchingMode,
        factory: StrategyFactory,
    ) -> None:
        key = (model_type, matching_mode)
        if key in self._factories:
            raise ValueError(
                f"Strategy already registered for model.type={model_type.value}, matching_mode={matching_mode.value}"
            )
        self._factories[key] = factory

    def get(self, model_type: ModelType, matching_mode: MatchingMode) -> BaseRunStrategy:
        key = (model_type, matching_mode)
        try:
            factory = self._factories[key]
        except KeyError as exc:
            raise KeyError(
                f"No strategy registered for model.type={model_type.value}, matching_mode={matching_mode.value}"
            ) from exc
        return factory()

    def available(self) -> Mapping[StrategyKey, StrategyFactory]:
        return self._factories.copy()
