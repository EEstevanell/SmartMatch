"""Hybrid retriever that chains multiple retrieval strategies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List

from tm_retrieval.dataset import TranslationUnit
from tm_retrieval.retrievers.base import RetrievedUnit, Retriever


@dataclass(slots=True)
class HybridRetriever(Retriever):
    retriever_map: Dict[str, Retriever]
    sequence: List[str] = field(default_factory=lambda: ["levenshtein", "semantic"])
    name: str = "hybrid"

    def index(self, units: Iterable[TranslationUnit]) -> None:
        for retriever in self.retriever_map.values():
            retriever.index(units)

    def retrieve(self, query: str, top_k: int) -> list[RetrievedUnit]:
        seen = set()
        results: List[RetrievedUnit] = []
        for key in self.sequence:
            retriever = self.retriever_map.get(key)
            if not retriever:
                continue
            for item in retriever.retrieve(query, top_k):
                candidate = (item.unit.source, item.unit.target)
                if candidate in seen:
                    continue
                seen.add(candidate)
                results.append(item)
                if len(results) >= top_k:
                    return results
        return results
