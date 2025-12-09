"""Helpers for loading Translation Memory prediction CSV files."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {"seed", "input_source", "reference_target", "matched_source", "matched_target"}


@dataclass(slots=True)
class MetricSample:
    """Triple used by MT quality metrics."""

    seed: str
    source: str
    translation: str
    reference: str
    tm_source: str

    def to_mapping(self) -> dict[str, str]:
        """Return the src/mt/ref dict expected by COMET."""
        return {"src": self.source, "mt": self.translation, "ref": self.reference}


@dataclass(slots=True)
class CandidatePool:
    """All ranked candidates for a (seed, input_source) pair."""

    seed: str
    source: str
    reference: str
    candidates: List[MetricSample]

    def top_candidates(self, limit: int | None = None) -> List[MetricSample]:
        if limit is None:
            return list(self.candidates)
        if limit <= 0:
            return []
        return self.candidates[:limit]


def _validate_header(fieldnames: Iterable[str | None], path: Path) -> None:
    header = {field for field in fieldnames if field}
    missing = REQUIRED_COLUMNS - header
    if missing:
        missing_fields = ", ".join(sorted(missing))
        raise ValueError(f"{path} is missing required columns: {missing_fields}")


def load_top_matches(path: Path | str) -> List[MetricSample]:
    """Load the first (top-ranked) retrieval result for every (seed, input_source) pair."""

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    samples: List[MetricSample] = []
    seen: set[Tuple[str, str]] = set()
    dropped = 0

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{csv_path} has no header row")
        _validate_header(reader.fieldnames, csv_path)

        for row in reader:
            seed_value = (row.get("seed") or "").strip()
            source_text = (row.get("input_source") or "").strip()
            translation = (row.get("matched_target") or "").strip()
            tm_source = (row.get("matched_source") or "").strip()
            reference = (row.get("reference_target") or "").strip()

            if not seed_value or not source_text or not translation or not reference or not tm_source:
                dropped += 1
                continue

            key = (seed_value, source_text)
            if key in seen:
                continue

            seen.add(key)
            samples.append(
                MetricSample(
                    seed=seed_value,
                    source=source_text,
                    translation=translation,
                    reference=reference,
                    tm_source=tm_source,
                )
            )

    if dropped:
        logger.warning("Dropped %d incomplete rows from %s", dropped, csv_path)

    return samples


def _parse_optional_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def load_candidate_pools(path: Path | str, max_rank: int | None = None) -> List[CandidatePool]:
    """Load ranked candidates grouped per query up to ``max_rank`` per query."""

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    grouped: Dict[Tuple[str, str], Dict[str, object]] = {}
    row_index = 0
    invalid_rows = 0
    skipped_candidates = 0
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{csv_path} has no header row")
        _validate_header(reader.fieldnames, csv_path)

        for row in reader:
            row_index += 1
            seed_value = (row.get("seed") or "").strip()
            source_text = (row.get("input_source") or "").strip()
            reference = (row.get("reference_target") or "").strip()
            translation = (row.get("matched_target") or "").strip()
            tm_source = (row.get("matched_source") or "").strip()

            if not seed_value or not source_text:
                invalid_rows += 1
                continue

            key = (seed_value, source_text)
            bucket = grouped.setdefault(key, {"order": row_index, "rows": []})
            bucket.setdefault("reference", reference)
            if reference and not bucket.get("reference"):
                bucket["reference"] = reference

            if not translation or not reference or not tm_source:
                skipped_candidates += 1
                continue

            rows_list = bucket["rows"]  # type: ignore[assignment]
            assert isinstance(rows_list, list)
            fallback_rank = len(rows_list) + 1
            rank_value = _parse_optional_int(row.get("rank")) or fallback_rank
            rows_list.append(
                (
                    rank_value,
                    row_index,
                    MetricSample(
                        seed=seed_value,
                        source=source_text,
                        translation=translation,
                        reference=reference,
                        tm_source=tm_source,
                    ),
                )
            )

    pools_with_order: List[Tuple[int, CandidatePool]] = []
    for (seed_value, source_text), metadata in grouped.items():
        rows_list = metadata["rows"]  # type: ignore[assignment]
        assert isinstance(rows_list, list)
        if not rows_list:
            continue
        rows_list.sort(key=lambda item: (item[0], item[1]))
        samples = [entry[2] for entry in rows_list]
        if max_rank is not None and max_rank > 0:
            samples = samples[:max_rank]
        reference = samples[0].reference
        pools_with_order.append(
            (
                int(metadata.get("order", 0)),
                CandidatePool(
                    seed=seed_value,
                    source=source_text,
                    reference=reference,
                    candidates=samples,
                ),
            )
        )

    pools_with_order.sort(key=lambda item: item[0])
    pools = [pool for _, pool in pools_with_order]

    if invalid_rows:
        logger.warning("Dropped %d rows missing seed/source from %s", invalid_rows, csv_path)
    if skipped_candidates:
        logger.warning(
            "Skipped %d candidates missing translations or references from %s",
            skipped_candidates,
            csv_path,
        )

    return pools
