"""Semantic retrieval backed by Weaviate and Hugging Face encoders."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Iterable, List, Optional

import weaviate
from weaviate.util import generate_uuid5

from tm_retrieval.dataset import TranslationUnit
from tm_retrieval.config import ConfigError
from tm_retrieval.retrievers.base import RetrievedUnit, Retriever
from tm_retrieval.utils.device import resolve_device

try:  # LangChain imports differ between releases
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Weaviate as WeaviateVectorStore
except ImportError:  # pragma: no cover - dependency guard
    from langchain.embeddings import HuggingFaceEmbeddings  # type: ignore
    from langchain.vectorstores import Weaviate as WeaviateVectorStore  # type: ignore


@dataclass(slots=True)
class SemanticRetriever(Retriever):
    model_name: str
    weaviate_url: str
    index_name: str = "TranslationUnit"
    batch_size: int = 32
    device: Optional[str] = None
    provider: str = "hf"
    api_key_env: Optional[str] = None
    api_base: Optional[str] = None
    metadata_fields: Optional[List[str]] = None
    name: str = "semantic"

    def __post_init__(self) -> None:
        self._client = weaviate.Client(url=self.weaviate_url)
        resolved_device = resolve_device(self.device)
        if self.device and resolved_device != self.device:
            logging.getLogger("tm_retrieval.retriever.semantic").warning(
                "Requested device '%s' unavailable; using '%s' instead.",
                self.device,
                resolved_device,
            )
        self._metadata_fields = list(self.metadata_fields or [])
        provider = (self.provider or "hf").lower()
        self._embeddings = self._build_embeddings(provider=provider, device=resolved_device)
        self._vector_store: Optional[WeaviateVectorStore] = None

    def _build_embeddings(self, *, provider: str, device: str) -> object:
        if provider in {"hf", "huggingface"}:
            model_kwargs = {"device": device}
            return HuggingFaceEmbeddings(
                model_name=self.model_name,
                encode_kwargs={"batch_size": self.batch_size},
                model_kwargs=model_kwargs,
            )

        api_key_env = self.api_key_env
        default_env = {"openai": "OPENAI_API_KEY", "fireworks": "FIREWORKS_API_KEY"}
        env_var = api_key_env or default_env.get(provider)
        if env_var is None:
            raise ConfigError(f"API key environment variable is required for provider '{provider}'.")

        api_key = os.environ.get(env_var)
        if not api_key:
            raise ConfigError(
                f"Missing API key for provider '{provider}'. "
                f"Set {env_var} before running semantic retrieval."
            )

        try:
            from openai import OpenAI
        except Exception as exc:  # pragma: no cover - dependency guard
            raise ConfigError("The 'openai' package is required for remote embeddings. Install it first.") from exc

        base_url = self.api_base
        if provider == "fireworks" and not base_url:
            base_url = "https://api.fireworks.ai/inference/v1"

        client = OpenAI(api_key=api_key, base_url=base_url)
        return _OpenAIEmbeddingAdapter(
            client=client,
            model=self.model_name,
            batch_size=max(1, self.batch_size),
        )

    def _ensure_schema(self, reset: bool = False) -> None:
        if reset and self._client.schema.exists(self.index_name):
            self._client.schema.delete_class(self.index_name)
        if self._client.schema.exists(self.index_name):
            return
        class_obj = {
            "class": self.index_name,
            "vectorizer": "none",
            "properties": [
                {"name": "source", "dataType": ["text"]},
                {"name": "target", "dataType": ["text"]},
            ],
        }
        # Additional metadata fields are created dynamically during import.
        self._client.schema.create_class(class_obj)

    def index(self, units: Iterable[TranslationUnit]) -> None:
        self._ensure_schema(reset=True)
        self._vector_store = WeaviateVectorStore(
            client=self._client,
            index_name=self.index_name,
            text_key="source",
            embedding=self._embeddings,
            by_text=False,
            attributes=["target", *self._metadata_fields] if self._metadata_fields else ["target"],
        )

        texts: List[str] = []
        metadatas: List[dict] = []
        for unit in units:
            texts.append(unit.source)
            metadata = {"target": unit.target, **unit.metadata, "source": unit.source}
            metadatas.append(metadata)

        if not texts:
            return

        ids = [generate_uuid5(self.index_name, text) for text in texts]
        self._vector_store.add_texts(texts=texts, metadatas=metadatas, ids=ids)

    def retrieve(self, query: str, top_k: int) -> list[RetrievedUnit]:
        if not self._vector_store:
            raise RuntimeError("Vector store is not initialised. Call index() first.")

        retriever = self._vector_store.as_retriever(search_kwargs={"k": top_k, "additional": ["distance", "certainty"]})
        documents = retriever.invoke(query)

        results: List[RetrievedUnit] = []
        for doc in documents:
            metadata = dict(doc.metadata or {})
            additional = metadata.get("_additional", {})
            unit = TranslationUnit(
                source=metadata.get("source", doc.page_content),
                target=metadata.get("target", ""),
                metadata={k: v for k, v in metadata.items() if k not in {"source", "target", "_additional"}},
            )
            score = 0.0
            if "certainty" in additional and additional["certainty"] is not None:
                score = float(additional["certainty"])
            elif "distance" in additional and additional["distance"] is not None:
                score = 1.0 - float(additional["distance"])
            results.append(RetrievedUnit(unit=unit, score=score, method=self.name))
        return results


class _OpenAIEmbeddingAdapter:
    """Lightweight adapter exposing OpenAI-compatible embeddings to LangChain stores."""

    def __init__(self, *, client, model: str, batch_size: int) -> None:
        self._client = client
        self._model = model
        self._batch_size = max(1, batch_size)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        if not texts:
            return vectors

        for start in range(0, len(texts), self._batch_size):
            chunk = texts[start : start + self._batch_size]
            response = self._client.embeddings.create(model=self._model, input=chunk)
            vectors.extend([item.embedding for item in response.data])
        return vectors

    def embed_query(self, text: str) -> List[float]:
        embeddings = self.embed_documents([text])
        return embeddings[0] if embeddings else []
