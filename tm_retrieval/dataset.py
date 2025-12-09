"""Dataset utilities for Translation Memory experiments."""

from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple


@dataclass(slots=True)
class TranslationUnit:
    source: str
    target: str
    metadata: dict[str, str]


def _read_csv(path: Path, source_field: str, target_field: str, metadata_fields: Sequence[str]) -> Iterator[TranslationUnit]:
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            metadata = {field: row[field] for field in metadata_fields if field in row}
            yield TranslationUnit(source=row[source_field], target=row[target_field], metadata=metadata)


def _read_jsonl(path: Path, source_field: str, target_field: str, metadata_fields: Sequence[str]) -> Iterator[TranslationUnit]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            metadata = {field: record.get(field) for field in metadata_fields if field in record}
            yield TranslationUnit(source=record[source_field], target=record[target_field], metadata=metadata)


def load_units(
    path: Path | str,
    source_field: str,
    target_field: str,
    metadata_fields: Sequence[str] | None = None,
) -> List[TranslationUnit]:
    """Load translation units from CSV or JSON Lines files."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(file_path)

    metadata_fields = metadata_fields or []
    suffix = file_path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        reader: Iterable[TranslationUnit] = _read_csv(file_path, source_field, target_field, metadata_fields)
    elif suffix in {".jsonl", ".ndjson"}:
        reader = _read_jsonl(file_path, source_field, target_field, metadata_fields)
    else:
        raise ValueError(f"Unsupported dataset format: {suffix}")

    return list(reader)


XML_LANG_KEY = "{http://www.w3.org/XML/1998/namespace}lang"


def _normalize_lang(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    return value.replace("_", "-").lower()


def _language_matches(candidate: str, target: Optional[str]) -> bool:
    if target is None:
        return True
    candidate_norm = _normalize_lang(candidate)
    target_norm = _normalize_lang(target)
    if not candidate_norm or not target_norm:
        return False
    if candidate_norm == target_norm:
        return True
    candidate_base = candidate_norm.split("-", 1)[0]
    target_base = target_norm.split("-", 1)[0]
    return candidate_base == target_base


def _select_language(
    segments: dict[str, str],
    preferred: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    if not segments:
        return None, None
    preferred_norm = _normalize_lang(preferred)
    if preferred_norm:
        # Exact match first.
        if preferred_norm in segments:
            return preferred_norm, segments[preferred_norm]
        # Fallback to same language family (e.g., en vs en-gb).
        preferred_base = preferred_norm.split("-", 1)[0]
        for lang, text in segments.items():
            if lang.split("-", 1)[0] == preferred_base:
                return lang, text
        return None, None
    # No preference provided; return the first available language.
    lang, text = next(iter(segments.items()))
    return lang, text


def _iter_tmx_units(
    path: Path,
    source_language: Optional[str] = None,
    target_language: Optional[str] = None,
) -> Iterator[TranslationUnit]:
    try:
        tree = ET.parse(path)
    except ET.ParseError as exc:  # pragma: no cover - defensive guard
        raise ValueError(f"Invalid TMX file: {path}") from exc

    root = tree.getroot()
    header = root.find("header")
    srclang = header.attrib.get("srclang") if header is not None else None
    base_source_lang = _normalize_lang(source_language or srclang)
    base_target_lang = _normalize_lang(target_language)

    body = root.find("body")
    if body is None:
        return

    for tu in body.findall("tu"):
        segments: dict[str, str] = {}
        for tuv in tu.findall("tuv"):
            raw_lang = tuv.attrib.get(XML_LANG_KEY) or tuv.attrib.get("lang") or ""
            lang = _normalize_lang(raw_lang)
            seg = tuv.find("seg")
            if not lang or seg is None or seg.text is None:
                continue
            text = seg.text.strip()
            if text:
                segments[lang] = text

        if not segments:
            continue

        source_lang, source_text = _select_language(segments, base_source_lang)
        target_lang, target_text = _select_language(segments, base_target_lang)

        if not source_text or not target_text:
            continue
        if source_lang == target_lang:
            continue

        metadata = {
            "source_lang": source_lang or "",
            "target_lang": target_lang or "",
            "origin_file": path.name,
        }
        yield TranslationUnit(source=source_text, target=target_text, metadata={k: v for k, v in metadata.items() if v})


def load_tmx_units(
    path: Path | str,
    source_language: Optional[str] = None,
    target_language: Optional[str] = None,
) -> List[TranslationUnit]:
    """Load translation units from TMX files located at the provided path."""
    resource = Path(path)
    if not resource.exists():
        raise FileNotFoundError(resource)

    if resource.is_file():
        if resource.suffix.lower() != ".tmx":
            raise ValueError(f"Unsupported TMX file: {resource}")
        return list(_iter_tmx_units(resource, source_language=source_language, target_language=target_language))

    units: List[TranslationUnit] = []
    for tmx_file in sorted(resource.rglob("*.tmx")):
        units.extend(_iter_tmx_units(tmx_file, source_language=source_language, target_language=target_language))

    if not units:
        raise ValueError(f"No TMX files found under {resource}")

    return units
