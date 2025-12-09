"""Helpers for ensuring a Weaviate instance is available."""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

READY_ENDPOINT = "/v1/.well-known/ready"


def _default_probe(url: str, *, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return 200 <= response.status < 300
    except urllib.error.URLError:
        return False


def _default_waiter(
    url: str,
    *,
    probe: Callable[[str], bool] | None = None,
    timeout_seconds: float = 60.0,
    interval: float = 2.0,
    logger: Optional[logging.Logger] = None,
) -> bool:
    probe_fn = probe or _default_probe
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if probe_fn(url):
            if logger is not None:
                logger.info("Weaviate became ready at %s.", url)
            return True
        time.sleep(interval)
    if logger is not None:
        logger.warning("Timed out waiting for Weaviate readiness at %s.", url)
    return False


def _default_starter(compose_file: Path, *, logger: Optional[logging.Logger] = None) -> None:
    docker_path = shutil.which("docker")
    compose_path = shutil.which("docker-compose")

    commands: list[list[str]] = []
    if docker_path is not None:
        version_cmd = [docker_path, "compose", "version"]
        version_check = subprocess.run(version_cmd, capture_output=True, text=True, check=False)
        if version_check.returncode == 0:
            commands.append([docker_path, "compose", "-f", str(compose_file), "up", "-d", "weaviate"])
    if compose_path is not None:
        commands.append([compose_path, "-f", str(compose_file), "up", "-d", "weaviate"])

    if not commands:
        raise RuntimeError("Neither 'docker compose' nor 'docker-compose' is available on PATH.")

    last_error: RuntimeError | None = None
    for command in commands:
        if logger is not None:
            logger.info("Starting Weaviate via: %s", " ".join(command))
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode == 0:
            return
        last_error = RuntimeError(
            f"Command {' '.join(command)} failed "
            f"(exit={result.returncode}, stdout={result.stdout.strip()}, stderr={result.stderr.strip()})"
        )
    assert last_error is not None  # for type checkers
    raise last_error


def ensure_weaviate_service(
    url: str,
    *,
    project_root: Path | str | None = None,
    logger: Optional[logging.Logger] = None,
    probe: Callable[[str], bool] | None = None,
    starter: Callable[[Path], None] | None = None,
    waiter: Callable[..., bool] | None = None,
) -> bool:
    """Ensure a Weaviate instance is reachable at the provided URL.

    When the URL targets localhost and the service is unavailable, the function attempts to start
    the container using docker compose within the project root.
    """

    probe_fn: Callable[[str], bool] = probe or _default_probe
    ready_url = f"{url.rstrip('/')}{READY_ENDPOINT}"
    if probe_fn(ready_url):
        return True

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host not in {"localhost", "127.0.0.1"}:
        if logger is not None:
            logger.warning("Weaviate at %s is unreachable and not local; skipping auto-start.", url)
        return False

    root_path = Path(project_root) if project_root is not None else Path.cwd()
    compose_file = root_path / "docker-compose.yaml"
    if not compose_file.exists():
        if logger is not None:
            logger.warning("docker-compose.yaml not found at %s; cannot auto-start Weaviate.", compose_file)
        return False

    starter_fn: Callable[[Path], None]
    if starter is None:
        def starter_fn(path: Path) -> None:
            _default_starter(path, logger=logger)
    else:
        starter_fn = starter

    try:
        starter_fn(compose_file)
    except Exception as exc:
        if logger is not None:
            logger.error("Failed to start Weaviate via docker compose: %s", exc)
        return False

    waiter_fn = waiter or _default_waiter
    return bool(waiter_fn(ready_url, probe=probe_fn, logger=logger))


__all__ = ["ensure_weaviate_service"]
