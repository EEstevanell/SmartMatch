#!/usr/bin/env python3
"""CLI launcher for the Streamlit TM retrieval UI."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Sequence, Tuple


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


DEFAULT_CONFIG = os.environ.get("UI_CONFIG", "configs/suite.yaml")
DEFAULT_WEAVIATE_URL = os.environ.get("WEAVIATE_URL", "http://localhost:8080")
DEFAULT_WAIT_SECONDS = _env_int("UI_WAIT_SECONDS", 90)
DEFAULT_PORT = os.environ.get("UI_PORT", "8501")


def _wait_for_weaviate(url: str, timeout_seconds: int) -> Tuple[bool, str | None]:
    """Poll the Weaviate readiness endpoint until it responds or times out."""
    if not url:
        return True, None
    ready_url = url.rstrip("/") + "/v1/.well-known/ready"
    deadline = time.monotonic() + max(timeout_seconds, 0)
    last_error: str | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(ready_url, timeout=3.0) as response:
                if response.status == 200:
                    return True, None
                last_error = f"HTTP {response.status}"
        except urllib.error.URLError as exc:
            last_error = str(exc)
        time.sleep(2)
    return False, last_error or f"Timed out waiting for {ready_url}"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Launch the TM retrieval Streamlit UI.")
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="Path to the experiment suite YAML (default: UI_CONFIG or configs/suite.yaml).",
    )
    parser.add_argument(
        "--weaviate-url",
        default=DEFAULT_WEAVIATE_URL,
        help="Weaviate base URL to probe before starting the UI.",
    )
    parser.add_argument(
        "--wait-seconds",
        type=int,
        default=DEFAULT_WAIT_SECONDS,
        help="Maximum seconds to wait for Weaviate readiness (default: UI_WAIT_SECONDS or 90).",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Skip waiting for Weaviate readiness.",
    )
    parser.add_argument(
        "--port",
        default=str(DEFAULT_PORT),
        help="Port to bind the Streamlit server to (default: UI_PORT or 8501).",
    )
    args, extra = parser.parse_known_args(argv)

    if not args.no_wait:
        ready, error = _wait_for_weaviate(args.weaviate_url, args.wait_seconds)
        if not ready:
            hint = error or "Readiness probe did not return HTTP 200"
            raise SystemExit(f"Weaviate is unavailable at {args.weaviate_url}: {hint}")

    env = os.environ.copy()
    env.setdefault("UI_CONFIG", str(args.config))
    env.setdefault("WEAVIATE_URL", str(args.weaviate_url))
    env.setdefault("UI_PORT", str(args.port))

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "tm_retrieval/ui/app.py",
        "--server.port",
        str(args.port),
        "--server.address",
        "0.0.0.0",
        "--",
        "--config",
        str(args.config),
    ]
    command.extend(extra)

    subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
