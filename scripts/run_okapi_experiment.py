#!/usr/bin/env python3
"""Cross-platform helper to build Pensieve TMs and run Okapi experiments."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/okapi_fuzzy.yaml",
        help="Path to the experiment YAML (default: configs/okapi_fuzzy.yaml).",
    )
    parser.add_argument(
        "--experiment",
        default=None,
        help="Experiment name to run (default: first entry in the YAML).",
    )
    parser.add_argument("--source-field", default="source", help="Source column when building from CSV/JSONL.")
    parser.add_argument("--target-field", default="target", help="Target column when building from CSV/JSONL.")
    parser.add_argument(
        "--force-build",
        action="store_true",
        help="Rebuild the Pensieve TM even if it already exists.",
    )
    parser.add_argument(
        "--tm-only",
        action="store_true",
        help="Only build the Pensieve TM; skip tm-retrieval execution.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow tm-retrieval to overwrite existing prediction files (default: keep).",
    )
    parser.add_argument(
        "--okapi-home",
        help="Override OKAPI_HOME for this run (defaults to environment variable).",
    )
    parser.add_argument(
        "--java-home",
        help="Override JAVA_HOME for this run (defaults to environment variable).",
    )
    parser.add_argument(
        "--tm-directory",
        help="Override pensieve.tm_directory defined in the YAML.",
    )
    parser.add_argument(
        "tm_retrieval_args",
        nargs=argparse.REMAINDER,
        help="Additional flags to forward to tm-retrieval (prefix with '--').",
    )
    return parser.parse_args()


def _load_experiment(config_path: Path, experiment_name: Optional[str]) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    experiments = payload.get("experiments") or []
    if not experiments:
        raise SystemExit(f"[ERROR] No experiments defined in {config_path}.")

    if experiment_name:
        for entry in experiments:
            if str(entry.get("name")) == experiment_name:
                return entry
        raise SystemExit(f"[ERROR] Experiment '{experiment_name}' not found in {config_path}.")
    return experiments[0]


def _resolve_path(base: Path, value: str | Path) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    return (base / candidate).resolve()


def _ensure_env(okapi_home: Optional[str], java_home: Optional[str]) -> None:
    resolved_okapi = okapi_home or os.environ.get("OKAPI_HOME")
    if not resolved_okapi:
        raise SystemExit("[ERROR] OKAPI_HOME is not set. Provide --okapi-home or export the variable.")
    okapi_path = Path(resolved_okapi).expanduser().resolve()
    if not okapi_path.exists():
        raise SystemExit(f"[ERROR] OKAPI_HOME directory not found: {okapi_path}")
    os.environ["OKAPI_HOME"] = str(okapi_path)

    resolved_java = java_home or os.environ.get("JAVA_HOME")
    if resolved_java:
        java_path = Path(resolved_java).expanduser().resolve()
        if not java_path.exists():
            raise SystemExit(f"[ERROR] JAVA_HOME directory not found: {java_path}")
        os.environ["JAVA_HOME"] = str(java_path)


def _build_pensieve_tm(
    *,
    dataset_path: Path,
    tm_directory: Path,
    source_field: str,
    target_field: str,
    source_lang: str,
    target_lang: str,
    metadata_fields: list[str],
    force: bool,
) -> None:
    args = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "build_pensieve_tm.py"),
        "--dataset",
        str(dataset_path),
        "--source-field",
        source_field,
        "--target-field",
        target_field,
        "--source-language",
        source_lang,
        "--target-language",
        target_lang,
        "--tm-directory",
        str(tm_directory),
    ]
    for field in metadata_fields:
        args.extend(["--metadata-field", field])
    if force:
        args.append("--force")

    print(f"[okapi] Building Pensieve TM at {tm_directory} from {dataset_path}")
    subprocess.run(args, check=True)


def _run_tm_retrieval(config_path: Path, overwrite: bool, extra: list[str]) -> None:
    cmd = [sys.executable, "-m", "tm_retrieval.cli", "experiments", "run", str(config_path)]
    if not overwrite:
        cmd.append("--no-overwrite")
    if extra:
        if extra[0] == "--":
            extra = extra[1:]
        cmd.extend(extra)
    print(f"[okapi] Running tm-retrieval: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> int:
    args = _parse_args()
    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = (REPO_ROOT / config_path).resolve()
    if not config_path.exists():
        raise SystemExit(f"[ERROR] Config file not found: {config_path}")

    experiment = _load_experiment(config_path, args.experiment)
    data_cfg = experiment.get("data") or {}
    pensieve_cfg = experiment.get("pensieve") or {}

    dataset_path = data_cfg.get("translation_memories_path")
    test_path = data_cfg.get("test_data_path")
    if not dataset_path or not test_path:
        raise SystemExit("[ERROR] data.translation_memories_path and data.test_data_path must be set in the config.")

    config_base = config_path.parent
    dataset_path = _resolve_path(config_base, dataset_path)
    test_path = _resolve_path(config_base, test_path)

    override_tm_dir = args.tm_directory or pensieve_cfg.get("tm_directory")
    if not override_tm_dir:
        raise SystemExit("[ERROR] pensieve.tm_directory must be defined in the YAML or via --tm-directory.")
    tm_directory = _resolve_path(config_base, override_tm_dir)

    source_lang = pensieve_cfg.get("source_language") or data_cfg.get("source_language")
    target_lang = pensieve_cfg.get("target_language") or data_cfg.get("target_language")
    if not source_lang or not target_lang:
        raise SystemExit("[ERROR] source/target languages must be defined (pensieve.* or data.*).")

    metadata_fields = data_cfg.get("metadata_fields") or []
    if not isinstance(metadata_fields, list):
        metadata_fields = list(metadata_fields)

    _ensure_env(args.okapi_home, args.java_home)

    print(f"[okapi] Conda env: {os.environ.get('CONDA_DEFAULT_ENV', 'unknown')}")
    print(f"[okapi] OKAPI_HOME={os.environ.get('OKAPI_HOME')}")
    print(f"[okapi] JAVA_HOME={os.environ.get('JAVA_HOME', '(unset)')}")
    print(f"[okapi] Translation memories (train): {dataset_path}")
    print(f"[okapi] Test segments: {test_path}")
    print(f"[okapi] Language pair: {source_lang} -> {target_lang}")
    print(f"[okapi] Pensieve TM cache: {tm_directory}")

    if not dataset_path.exists():
        raise SystemExit(f"[ERROR] Dataset path not found: {dataset_path}")
    if not test_path.exists():
        print(f"[WARN] Test data path does not exist yet: {test_path}")

    need_build = args.force_build or not tm_directory.exists()
    if need_build:
        _build_pensieve_tm(
            dataset_path=dataset_path,
            tm_directory=tm_directory,
            source_field=args.source_field,
            target_field=args.target_field,
            source_lang=source_lang,
            target_lang=target_lang,
            metadata_fields=list(metadata_fields),
            force=args.force_build,
        )
    else:
        print(f"[okapi] Reusing existing Pensieve TM at {tm_directory}")

    if args.tm_only:
        print("[okapi] TM build complete; skipping tm-retrieval run.")
        return 0

    _run_tm_retrieval(config_path, overwrite=args.overwrite, extra=list(args.tm_retrieval_args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
