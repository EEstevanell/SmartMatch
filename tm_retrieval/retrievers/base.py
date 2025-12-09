"""Common retrieval interfaces for Translation Memory experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol

from tm_retrieval.dataset import TranslationUnit


@dataclass(slots=True)
class RetrievedUnit:
    unit: TranslationUnit
    score: float
    method: str


class Retriever(Protocol):
    """Protocol for retrieval implementations."""

    name: str

    def index(self, units: Iterable[TranslationUnit]) -> None:
        """Load translation units into the retriever."""

    def retrieve(self, query: str, top_k: int) -> list[RetrievedUnit]:
        """Return the top-k most relevant translation units for the query."""
