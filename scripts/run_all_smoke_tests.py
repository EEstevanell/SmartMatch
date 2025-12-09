#!/usr/bin/env python3
"""Execute every experiment smoke test sequentially with console reporting."""

from __future__ import annotations

import argparse
import os
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Sequence

from run_experiment_utils import run_experiment


@dataclass(slots=True)
class SmokeTest:
    name: str
    config_path: str
    dependency_check: Callable[[], bool] | None = None


def _laser_available() -> bool:
    try:
        from laserembeddings import Laser  # noqa: F401

        return True
    except Exception as exc:
        print(f"[SKIP] LASER dependencies unavailable: {exc}")
        return False


def _heavy_models_enabled() -> bool:
    return os.environ.get("RUN_HEAVY_SMOKE_TESTS") == "1"


def _llama_available() -> bool:
    if not _heavy_models_enabled():
        print("[SKIP] LLaMA smoke test disabled. Set RUN_HEAVY_SMOKE_TESTS=1 to enable.")
        return False
    token = os.environ.get("HUGGINGFACEHUB_API_TOKEN") or os.environ.get("HF_TOKEN")
    if token is None:
        print("[SKIP] LLaMA smoke test requires a Hugging Face token (set HUGGINGFACEHUB_API_TOKEN).")
        return False
    return True


def _pensieve_ready() -> bool:
    if not os.environ.get("OKAPI_HOME"):
        print("[SKIP] Pensieve smoke test requires OKAPI_HOME to point at the okapi-apps bundle.")
        return False
    try:
        import jpype  # noqa: F401
    except Exception as exc:
        print(f"[SKIP] Pensieve smoke test skipped because jpype1 is missing: {exc}")
        return False
    tm_dir = Path(os.environ.get("PENSIEVE_TM_DIR", "outputs/pensieve/sample_tm.pentm"))
    if not tm_dir.exists():
        print(f"[SKIP] Pensieve smoke test skipped because TM directory {tm_dir} does not exist.")
        return False
    return True


def _remote_tests_enabled() -> bool:
    return os.environ.get("RUN_REMOTE_PROVIDER_SMOKE_TESTS") == "1"


def _openai_ready() -> bool:
    if not _remote_tests_enabled():
        print("[SKIP] OpenAI smoke test disabled. Set RUN_REMOTE_PROVIDER_SMOKE_TESTS=1 to enable.")
        return False
    if not os.environ.get("OPENAI_API_KEY"):
        print("[SKIP] OpenAI smoke test requires OPENAI_API_KEY.")
        return False
    return True


def _fireworks_ready() -> bool:
    if not _remote_tests_enabled():
        print("[SKIP] Fireworks smoke test disabled. Set RUN_REMOTE_PROVIDER_SMOKE_TESTS=1 to enable.")
        return False
    if not os.environ.get("FIREWORKS_API_KEY"):
        print("[SKIP] Fireworks smoke test requires FIREWORKS_API_KEY.")
        return False
    return True


TESTS: Sequence[SmokeTest] = (
    SmokeTest("bm25", "configs/bm25.yaml"),
    SmokeTest("levenshtein", "configs/levenshtein.yaml"),
    SmokeTest("hybrid_levenshtein_bm25", "configs/hybrid_levenshtein_bm25.yaml"),
    SmokeTest("e5_multilingual", "configs/e5_multilingual.yaml"),
    SmokeTest("universal_sentence_encoder", "configs/universal_sentence_encoder.yaml"),
    SmokeTest("laser", "configs/laser.yaml", dependency_check=_laser_available),
    SmokeTest("labse", "configs/labse.yaml"),
    SmokeTest("sbert", "configs/sbert.yaml"),
    SmokeTest("mpnet", "configs/mpnet.yaml"),
    SmokeTest("minilm", "configs/minilm.yaml"),
    SmokeTest("m3_embedding", "configs/m3_embedding.yaml"),
    SmokeTest("bge_m3", "configs/bge_m3.yaml"),
    SmokeTest("t5_seq2seq", "configs/t5_seq2seq.yaml"),
    SmokeTest("llama31_decoder", "configs/llama31.yaml", dependency_check=_llama_available),
    SmokeTest("pensieve_okapi", "configs/okapi_fuzzy.yaml", dependency_check=_pensieve_ready),
    SmokeTest("openai_embedding_small", "configs/openai_embedding_small.yaml", dependency_check=_openai_ready),
    SmokeTest("fireworks_qwen_embedding", "configs/fireworks_qwen_embedding.yaml", dependency_check=_fireworks_ready),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite prediction outputs.")
    args = parser.parse_args()

    successes: List[str] = []
    skipped: List[str] = []
    failures: List[tuple[str, str]] = []

    for test in TESTS:
        print(f"\n=== Running smoke test: {test.name} ({test.config_path}) ===")
        if test.dependency_check is not None and not test.dependency_check():
            skipped.append(test.name)
            continue

        try:
            results = run_experiment(test.config_path, overwrite=args.overwrite)
            for result in results:
                seed = "none" if result.run.seed is None else str(result.run.seed)
                print(f"[OK] {result.run.experiment.name} seed={seed} -> {result.predictions_path}")
            successes.append(test.name)
        except SystemExit as exc:
            failures.append((test.name, str(exc)))
            print(f"[FAIL] {test.name}: {exc}")
        except Exception:  # pragma: no cover - defensive guard
            message = traceback.format_exc()
            failures.append((test.name, message))
            print(f"[FAIL] {test.name}:\n{message}")

    print("\n=== Smoke Test Summary ===")
    if successes:
        print(f"✅ Passed ({len(successes)}): {', '.join(successes)}")
    if skipped:
        print(f"⚠️  Skipped ({len(skipped)}): {', '.join(skipped)}")
    if failures:
        print(f"❌ Failed ({len(failures)}):")
        for name, msg in failures:
            print(f"  - {name}: {msg.strip().splitlines()[-1] if msg else 'unknown error'}")

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
