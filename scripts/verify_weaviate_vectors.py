#!/usr/bin/env python3
"""Inspect a Weaviate collection and confirm vectors are persisted."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any, Dict, List

import numpy as np
import weaviate


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default="http://localhost:8080",
        help="Weaviate endpoint URL (default: %(default)s).",
    )
    parser.add_argument(
        "--class",
        dest="class_name",
        required=True,
        help="Name of the Weaviate class to inspect.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Number of sample objects to fetch (default: %(default)s).",
    )
    parser.add_argument(
        "--expect-dim",
        type=int,
        default=None,
        help="Expected embedding dimensionality; exits non-zero if a mismatch is found.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _meta_count(payload: Dict[str, Any], class_name: str) -> int:
    try:
        aggregate = payload["data"]["Aggregate"][class_name]
        if not aggregate:
            return 0
        return int(aggregate[0]["meta"]["count"])
    except Exception:  # pragma: no cover - defensive logging aid
        return 0


def _vector_norm(vector: List[float]) -> float:
    arr = np.array(vector, dtype=np.float32)
    return float(np.linalg.norm(arr))


def main() -> int:
    args = _parse_args()
    _setup_logging(args.verbose)
    logger = logging.getLogger("verify_weaviate_vectors")

    logger.info("Connecting to Weaviate at %s", args.url)
    client = weaviate.Client(url=args.url)

    if not client.schema.exists(args.class_name):
        logger.error("Collection '%s' does not exist.", args.class_name)
        return 1

    logger.info("Collection '%s' exists; fetching object count.", args.class_name)
    aggregate = client.query.aggregate(args.class_name).with_meta_count().do()
    count = _meta_count(aggregate, args.class_name)
    logger.info("Collection '%s' currently stores %d objects.", args.class_name, count)

    if count == 0:
        logger.warning("Collection '%s' is empty; nothing to inspect.", args.class_name)
        return 0

    limit = max(1, min(args.limit, count))
    logger.info("Fetching %d sample objects with vectors.", limit)
    response = (
        client.query.get(args.class_name, ["source", "target"])
        .with_additional(["id", "vector", "distance", "certainty"])
        .with_limit(limit)
        .do()
    )
    results = response.get("data", {}).get("Get", {}).get(args.class_name, [])
    if not results:
        logger.error("No objects returned from sample query; response=%s", response)
        return 2

    dim_mismatch = False
    for idx, obj in enumerate(results, start=1):
        additional = obj.get("_additional", {}) or {}
        vector = additional.get("vector")
        if vector is None:
            logger.error("Object #%d is missing '_additional.vector'. Full payload: %s", idx, obj)
            continue
        norm = _vector_norm(vector)
        vector_dim = len(vector)
        logger.info(
            "Object #%d | id=%s | source=%r | target=%r | vector_dim=%d | ||v||=%.4f | distance=%s | certainty=%s",
            idx,
            additional.get("id"),
            obj.get("source", "")[:80],
            obj.get("target", "")[:80],
            vector_dim,
            norm,
            additional.get("distance"),
            additional.get("certainty"),
        )
        if args.expect_dim is not None and vector_dim != args.expect_dim:
            dim_mismatch = True
            logger.error("Vector dimension mismatch for object #%d: expected %d, got %d", idx, args.expect_dim, vector_dim)

    logger.info("Inspection complete.")
    return 3 if dim_mismatch else 0


if __name__ == "__main__":
    sys.exit(main())
