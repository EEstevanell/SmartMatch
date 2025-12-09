from pathlib import Path

import pytest

from tm_retrieval.utils.weaviate_service import ensure_weaviate_service


def test_ensure_weaviate_service_returns_true_when_ready(tmp_path: Path) -> None:
    called = {"start": False, "wait": False}

    def fake_probe(url: str, *, timeout: float = 3.0) -> bool:  # noqa: ARG001
        return True

    def fake_start(_: Path) -> None:
        called["start"] = True

    def fake_wait(
        url: str,
        *,
        probe,
        timeout_seconds: float = 60.0,
        interval: float = 2.0,
        logger=None,
    ) -> bool:  # noqa: ARG001
        called["wait"] = True
        return True

    result = ensure_weaviate_service(
        "http://localhost:8080",
        project_root=tmp_path,
        probe=fake_probe,
        starter=fake_start,
        waiter=fake_wait,
    )

    assert result is True
    assert called["start"] is False
    assert called["wait"] is False


def test_ensure_weaviate_service_remote_unreachable(tmp_path: Path) -> None:
    def fake_probe(url: str, *, timeout: float = 3.0) -> bool:  # noqa: ARG001
        return False

    start_called = False

    def fake_start(_: Path) -> None:
        nonlocal start_called
        start_called = True

    result = ensure_weaviate_service(
        "http://example.com:8080",
        project_root=tmp_path,
        probe=fake_probe,
        starter=fake_start,
        waiter=lambda *args, **kwargs: True,  # pragma: no cover - not expected to run
    )

    assert result is False
    assert start_called is False


def test_ensure_weaviate_service_local_start_success(tmp_path: Path) -> None:
    compose = tmp_path / "docker-compose.yaml"
    compose.write_text("services: {}\n")

    calls: list[Path] = []

    def fake_probe(url: str, *, timeout: float = 3.0) -> bool:  # noqa: ARG001
        return False

    def fake_start(path: Path) -> None:
        calls.append(path)

    def fake_wait(
        url: str,
        *,
        probe,
        timeout_seconds: float = 60.0,
        interval: float = 2.0,
        logger=None,
    ) -> bool:  # noqa: ARG001
        assert probe is fake_probe
        return True

    result = ensure_weaviate_service(
        "http://127.0.0.1:8080",
        project_root=tmp_path,
        probe=fake_probe,
        starter=fake_start,
        waiter=fake_wait,
    )

    assert result is True
    assert calls == [compose]


def test_ensure_weaviate_service_local_missing_compose(tmp_path: Path) -> None:
    result = ensure_weaviate_service(
        "http://localhost:8080",
        project_root=tmp_path,
        probe=lambda *args, **kwargs: False,
        starter=lambda path: pytest.fail(f"Starter called unexpectedly with {path}"),
        waiter=lambda *args, **kwargs: True,  # pragma: no cover - not expected
    )

    assert result is False
