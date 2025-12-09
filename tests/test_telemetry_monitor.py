"""Tests for telemetry sampling utilities."""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import pytest

from tm_retrieval.experiments.config import TelemetryConfig
from tm_retrieval.utils import telemetry


def _make_config(**overrides) -> TelemetryConfig:
    base = TelemetryConfig(
        enabled=True,
        sampling_interval_seconds=0.1,
        include_cpu_metrics=True,
        include_gpu_metrics=False,
        include_emissions=True,
        watchdog_timeout_seconds=5.0,
        max_overhead_ratio=0.5,
    )
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


def test_null_monitor_marks_disabled() -> None:
    config = TelemetryConfig(enabled=False)
    monitor = telemetry.build_monitor(config)
    monitor.start()
    monitor.stop()
    report = monitor.build_report(total_queries=0, total_predictions=0)
    assert report["telemetry_disabled"] is True
    assert report["reason"] == "disabled"


def test_monitor_collects_basic_stats(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _make_config()
    tracker_calls = []

    class _StubTracker:
        def __init__(self, **_: object) -> None:
            tracker_calls.append("init")
            self.final_emissions_data = None

        def start(self) -> None:
            tracker_calls.append("start")

        def stop(self) -> None:
            tracker_calls.append("stop")
            self.final_emissions_data = SimpleNamespace(
                emissions=0.001,
                cpu_energy=0.002,
                gpu_energy=0.0,
                energy_consumed=0.002,
            )

    monkeypatch.setattr(telemetry, "EmissionsTracker", _StubTracker)
    monkeypatch.setattr(telemetry, "OfflineEmissionsTracker", _StubTracker)

    monitor = telemetry.TelemetryMonitor(config=config, logger=logging.getLogger(__name__))
    monitor.start()
    with monitor.track_phase("ingest"):
        time.sleep(0.15)
    monitor.stop()

    report = monitor.build_report(total_queries=1, total_predictions=1)
    assert report["telemetry_disabled"] is False
    assert "ingest" in report["phases"]
    ingest = report["phases"]["ingest"]
    assert ingest["invocations"] == 1
    assert report["run"]["wall_time_seconds"] >= 0
    assert tracker_calls.count("start") >= 1
