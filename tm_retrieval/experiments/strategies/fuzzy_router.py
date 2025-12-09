"""Router that dispatches fuzzy runs to Levenshtein or Pensieve implementations."""

from __future__ import annotations

from ..core import BaseRunStrategy, RunContext, RunOutputs
from ..toolkit import StrategyToolkit
from .levenshtein import LevenshteinStrategy
from .pensieve_fuzzy import PensieveFuzzyStrategy


class FuzzyStrategyRouter(BaseRunStrategy):
    """Delegates to Pensieve when configured, otherwise falls back to Levenshtein."""

    name = "fuzzy-router"

    def __init__(self, toolkit: StrategyToolkit) -> None:
        self._levenshtein = LevenshteinStrategy(toolkit)
        self._pensieve = PensieveFuzzyStrategy(toolkit)

    def run(self, context: RunContext) -> RunOutputs:
        experiment = context.run.experiment
        pensieve_cfg = getattr(experiment, "pensieve", None)
        model_name = (experiment.model.name or "").strip().lower()
        if pensieve_cfg is not None or model_name in {"pensieve", "okapi", "okapi-pensieve"}:
            return self._pensieve.run(context)
        return self._levenshtein.run(context)
