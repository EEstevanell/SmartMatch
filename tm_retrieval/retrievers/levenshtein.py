"""Levenshtein-based fuzzy retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

from rapidfuzz import fuzz, process

from tm_retrieval.dataset import TranslationUnit
from tm_retrieval.retrievers.base import RetrievedUnit, Retriever


@dataclass(slots=True)
class LevenshteinRetriever(Retriever):
    processor: str = "WRatio"
    name: str = "levenshtein"

    def __post_init__(self) -> None:
        self._corpus: List[TranslationUnit] = []

    def index(self, units: Iterable[TranslationUnit]) -> None:
        self._corpus = list(units)

    def retrieve(self, query: str, top_k: int) -> list[RetrievedUnit]:
        if not self._corpus:
            return []

        choices = [unit.source for unit in self._corpus]
        scorer_map = {
            "ratio": fuzz.ratio,
            "WRatio": fuzz.WRatio,
            "token_sort_ratio": fuzz.token_sort_ratio,
            "token_set_ratio": fuzz.token_set_ratio,
        }
        processor = scorer_map.get(self.processor, fuzz.WRatio)
        matches = process.extract(
            query,
            choices,
            scorer=processor,
            limit=top_k,
        )
        return [
            RetrievedUnit(
                unit=self._corpus[idx],
                score=float(score),
                method=self.name,
            )
            for _, score, idx in matches
        ]
