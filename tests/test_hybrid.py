from dataclasses import dataclass
from typing import Iterable, List

from tm_retrieval.dataset import TranslationUnit
from tm_retrieval.retrievers.base import RetrievedUnit, Retriever
from tm_retrieval.retrievers.hybrid import HybridRetriever


@dataclass
class StubRetriever(Retriever):
    name: str
    results: List[RetrievedUnit]

    def index(self, units: Iterable[TranslationUnit]) -> None:  # pragma: no cover - stub
        pass

    def retrieve(self, query: str, top_k: int) -> list[RetrievedUnit]:
        return self.results[:top_k]


def test_hybrid_combines_unique_results() -> None:
    units = [
        TranslationUnit("A", "B", {}),
        TranslationUnit("C", "D", {}),
    ]
    lev_results = [RetrievedUnit(unit=units[0], score=0.8, method="levenshtein")]
    sem_results = [RetrievedUnit(unit=units[0], score=0.9, method="semantic"), RetrievedUnit(unit=units[1], score=0.7, method="semantic")]

    hybrid = HybridRetriever(
        retriever_map={
            "levenshtein": StubRetriever(name="levenshtein", results=lev_results),
            "semantic": StubRetriever(name="semantic", results=sem_results),
        },
        sequence=["levenshtein", "semantic"],
    )

    combined = hybrid.retrieve("query", top_k=3)
    assert len(combined) == 2
    assert combined[0].unit == units[0]
    assert combined[1].unit == units[1]
