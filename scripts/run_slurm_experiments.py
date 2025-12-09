"""Execute one or more experiment suites sequentially with resilient error handling."""

from __future__ import annotations

import argparse
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tm_retrieval.config import ConfigError
from tm_retrieval.experiments import ExperimentRunner, load_experiment_suite


@dataclass(slots=True)
class RunResult:
    config_path: Path
    success: bool
    message: str = ""

    def summary_line(self) -> str:
        status = "✅" if self.success else "❌"
        return f"{status} {self.config_path} {self.message}".rstrip()


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute one or more tm-retrieval experiment configs sequentially.",
    )
    parser.add_argument(
        "configs",
        nargs="+",
        help="Paths to experiment YAML files.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Abort immediately when a configuration fails.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing prediction outputs (default: preserve).",
    )
    return parser.parse_args(list(argv))


def run_config(runner: ExperimentRunner, config_path: Path, overwrite: bool) -> RunResult:
    try:
        suite = load_experiment_suite(config_path)
        runner.run_suite(suite, overwrite=overwrite)
    except ConfigError as err:
        return RunResult(config_path=config_path, success=False, message=f"(config) {err}")
    except Exception as err:  # pragma: no cover - defensive logging
        traceback.print_exc()
        return RunResult(config_path=config_path, success=False, message=f"(runtime) {err}")
    return RunResult(config_path=config_path, success=True)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])

    runner = ExperimentRunner()
    results: List[RunResult] = []

    for raw_path in args.configs:
        resolved = Path(raw_path).resolve()
        print(f"[orchestrator] Running config: {resolved}", flush=True)
        result = run_config(runner, resolved, overwrite=args.overwrite)
        print(f"[orchestrator] {result.summary_line()}", flush=True)
        results.append(result)
        if args.stop_on_error and not result.success:
            print("[orchestrator] stop-on-error enabled; aborting.", file=sys.stderr)
            break

    successes = sum(1 for item in results if item.success)
    failures = len(results) - successes

    print(
        f"[orchestrator] Completed {len(results)} config(s): "
        f"{successes} succeeded, {failures} failed.",
        flush=True,
    )

    return 0 if failures == 0 else 1


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(main())
