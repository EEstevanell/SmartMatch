"""Pensieve TM retrieval powered by the Okapi Framework connector."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

from tm_retrieval.dataset import TranslationUnit
from tm_retrieval.retrievers.base import RetrievedUnit, Retriever

try:  # Optional dependency; instantiated lazily.
    import jpype
    import jpype.imports  # noqa: F401
    from jpype import JClass, JException
except ImportError:  # pragma: no cover - dependency guard
    jpype = None
    JClass = None  # type: ignore[assignment]
    JException = Exception


LOGGER = logging.getLogger("tm_retrieval.retrievers.pensieve")


class PensieveUnavailableError(RuntimeError):
    """Raised when the Pensieve connector prerequisites are missing."""


def _gather_jars(okapi_home: Path | None) -> list[str]:
    if okapi_home is None:
        raise PensieveUnavailableError(
            "OKAPI_HOME is not configured. Export OKAPI_HOME or set pensieve.okapi_home in the YAML config."
        )
    lib_dir = okapi_home / "lib"
    if not lib_dir.exists():
        raise PensieveUnavailableError(
            f"Unable to find Okapi libraries under {lib_dir}. Follow the official quickstart at "
            "https://okapiframework.org/wiki/index.php?title=Pensieve_TM."
        )
    jars = sorted(str(path) for path in lib_dir.rglob("*.jar"))
    if not jars:
        raise PensieveUnavailableError(
            f"No JARs were discovered under {lib_dir}. Verify that OKAPI_HOME points to the okapi-apps bundle."
        )
    return jars


_JVM_LOCK = threading.Lock()
_JVM_STARTED = False


def _ensure_jvm(okapi_home: Path | None) -> None:
    global _JVM_STARTED  # noqa: PLW0603
    if jpype is None:
        raise PensieveUnavailableError(
            "The 'jpype1' dependency is required for Pensieve retrieval. Install tm-retrieval with jpype support."
        )
    if jpype.isJVMStarted():
        _JVM_STARTED = True
        return
    with _JVM_LOCK:
        if _JVM_STARTED:
            return
        jars = _gather_jars(okapi_home)
        classpath = os.pathsep.join(jars)
        try:
            jpype.startJVM(classpath=classpath, convertStrings=True)
        except (JException, OSError) as exc:  # pragma: no cover - runtime guard
            raise PensieveUnavailableError(f"Unable to start JVM for Okapi connectors: {exc}") from exc
        _JVM_STARTED = True


def _normalize_query(text: str) -> str:
    return " ".join(text.split())


@dataclass(slots=True)
class PensieveRetriever(Retriever):
    """In-process Pensieve TM retriever backed by Okapi's PensieveTMConnector."""

    tm_directory: Path
    source_language: str
    target_language: str
    threshold: int = 0
    max_hits: int = 10
    okapi_home: Optional[Path] = None
    use_server: bool = False
    server_url: Optional[str] = None
    name: str = "pensieve"

    def __post_init__(self) -> None:
        self._connector = None
        self._lock = threading.Lock()
        if self.use_server and not self.server_url:
            raise PensieveUnavailableError("pensieve.server_url must be provided when use_server is true.")

    def index(self, units: Iterable[TranslationUnit]) -> None:  # noqa: D401 - no indexing required
        """Pensieve retrieves from pre-built `.pentm` stores so indexing is a no-op."""
        if not self.use_server and not self.tm_directory.exists():
            raise PensieveUnavailableError(
                f"Pensieve TM directory not found: {self.tm_directory}. "
                "Run scripts/build_pensieve_tm.py before querying."
            )

    def retrieve(self, query: str, top_k: int) -> list[RetrievedUnit]:
        query = _normalize_query(query)
        if not query:
            return []

        connector = self._ensure_connector()
        limit = max(1, min(self.max_hits, top_k))
        connector.setMaximumHits(limit)
        results_count = connector.query(query)
        if results_count == 0:
            return []

        outputs: List[RetrievedUnit] = []
        seen = set()
        while connector.hasNext() and len(outputs) < top_k:
            raw = connector.next()
            if raw is None:
                break
            source = ""
            target = ""
            if hasattr(raw, "source") and raw.source is not None:
                source = str(raw.source.toText())
            if hasattr(raw, "target") and raw.target is not None:
                target = str(raw.target.toText())
            candidate = (source, target)
            if candidate in seen:
                continue
            seen.add(candidate)
            score = float(raw.getFuzzyScore()) if hasattr(raw, "getFuzzyScore") else 0.0
            outputs.append(
                RetrievedUnit(
                    unit=TranslationUnit(source=source, target=target, metadata={}),
                    score=score,
                    method="okapi-pensieve",
                )
            )
        return outputs

    def _ensure_connector(self):
        if self._connector is not None:
            return self._connector
        with self._lock:
            if self._connector is not None:
                return self._connector
            _ensure_jvm(self.okapi_home)
            connector_cls = JClass("net.sf.okapi.connectors.pensieve.PensieveTMConnector")
            params_cls = JClass("net.sf.okapi.connectors.pensieve.Parameters")
            locale_cls = JClass("net.sf.okapi.common.LocaleId")

            params = params_cls()
            params.setUseServer(bool(self.use_server))
            if self.use_server:
                params.setHost(str(self.server_url))
            else:
                params.setDbDirectory(str(self.tm_directory))

            connector = connector_cls()
            connector.setParameters(params)
            connector.setMaximumHits(max(1, self.max_hits))
            connector.setThreshold(self.threshold)
            src_locale = locale_cls.fromString(self.source_language)
            trg_locale = locale_cls.fromString(self.target_language)
            connector.setLanguages(src_locale, trg_locale)
            if not self.use_server:
                connector.setRootDirectory(str(self.tm_directory.parent))
            connector.open()
            self._connector = connector
            return connector

    def __del__(self) -> None:  # pragma: no cover - defensive cleanup
        try:
            if self._connector is not None:
                self._connector.close()
        except Exception:
            pass
