#!/usr/bin/env python3
"""Quick sanity check for intfloat/e5-base sentence embeddings."""

from __future__ import annotations

import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer, util

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from tm_retrieval.utils.device import resolve_device
except Exception:  # pragma: no cover - fallback when package is unavailable
    resolve_device = None


def main() -> None:
    model_name = "intfloat/e5-base"
    device = "mps"
    if resolve_device is not None:
        device = resolve_device("mps")
    model = SentenceTransformer(model_name, device=device)

    passages = [
        "passage: Machine translation memories store aligned sentence pairs for reuse.",
        "passage: The weather is sunny with scattered clouds.",
        "passage: Translation memories boost localisation efficiency across product releases.",
    ]
    query = "query: How do translation memories help localisation workflows?"

    passage_embeddings = model.encode(passages, convert_to_tensor=True, normalize_embeddings=True)
    query_embedding = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)

    similarities = util.cos_sim(query_embedding, passage_embeddings).cpu().numpy().reshape(-1)

    print(f"Model: {model_name} (device={device})")
    print(f"Query: {query}")
    for idx, (text, score) in enumerate(zip(passages, similarities), start=1):
        print(f"{idx}. score={score:.4f} text={text}")


if __name__ == "__main__":
    main()
