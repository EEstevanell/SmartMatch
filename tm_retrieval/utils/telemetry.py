"""Sampling utilities for energy and utilisation telemetry."""

from __future__ import annotations

import contextlib
import logging
import platform
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Optional

import psutil

from tm_retrieval.experiments.config import TelemetryConfig

try:  # pragma: no cover - optional GPU dependency
    import pynvml
except ImportError:  # pragma: no cover - optional GPU dependency
    pynvml = None

try:  # pragma: no cover - optional dependency
    from codecarbon import EmissionsTracker, OfflineEmissionsTracker
    from codecarbon.output import EmissionsData
except ImportError:  # pragma: no cover - optional dependency
    EmissionsTracker = None
    OfflineEmissionsTracker = None
    EmissionsData = None


def _round(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


@dataclass(slots=True)
class TelemetrySample:
    """Single snapshot emitted by the sampling loop."""

    process_cpu_percent: float | None = None
    system_cpu_percent: float | None = None
    rss_bytes: int | None = None
    gpu_util_percent: float | None = None
    gpu_mem_mb: float | None = None


@dataclass(slots=True)
class PhaseSampleAccumulator:
    """Aggregates wall time, samples, and emissions per phase."""

    name: str
    invocations: int = 0
    wall_time_seconds: float = 0.0
    cpu_process_pct_sum: float = 0.0
    cpu_process_pct_max: float = 0.0
    cpu_system_pct_sum: float = 0.0
    cpu_system_pct_max: float = 0.0
    cpu_samples: int = 0
    rss_peak_bytes: int = 0
    gpu_util_sum: float = 0.0
    gpu_samples: int = 0
    gpu_mem_peak_mb: float = 0.0
    cpu_energy_kwh: float = 0.0
    gpu_energy_kwh: float = 0.0
    total_energy_kwh: float = 0.0
    emissions_kg: float = 0.0

    def record_sample(self, sample: TelemetrySample) -> None:
        if sample.process_cpu_percent is not None:
            self.cpu_samples += 1
            self.cpu_process_pct_sum += sample.process_cpu_percent
            self.cpu_process_pct_max = max(self.cpu_process_pct_max, sample.process_cpu_percent)
        if sample.system_cpu_percent is not None:
            self.cpu_system_pct_sum += sample.system_cpu_percent
            self.cpu_system_pct_max = max(self.cpu_system_pct_max, sample.system_cpu_percent)
        if sample.rss_bytes is not None:
            self.rss_peak_bytes = max(self.rss_peak_bytes, sample.rss_bytes)
        if sample.gpu_util_percent is not None:
            self.gpu_samples += 1
            self.gpu_util_sum += sample.gpu_util_percent
        if sample.gpu_mem_mb is not None:
            self.gpu_mem_peak_mb = max(self.gpu_mem_peak_mb, sample.gpu_mem_mb)

    def apply_emissions(self, data: EmissionsData | None) -> None:
        if data is None:
            return
        self.emissions_kg += getattr(data, "emissions", 0.0) or 0.0
        self.cpu_energy_kwh += getattr(data, "cpu_energy", 0.0) or 0.0
        self.gpu_energy_kwh += getattr(data, "gpu_energy", 0.0) or 0.0
        self.total_energy_kwh += getattr(data, "energy_consumed", 0.0) or 0.0

    def to_dict(self) -> Dict[str, object]:
        cpu_mean = self.cpu_process_pct_sum / self.cpu_samples if self.cpu_samples else 0.0
        sys_mean = self.cpu_system_pct_sum / self.cpu_samples if self.cpu_samples else 0.0
        gpu_mean = self.gpu_util_sum / self.gpu_samples if self.gpu_samples else 0.0
        rss_mb = self.rss_peak_bytes / (1024 * 1024)
        return {
            "name": self.name,
            "invocations": self.invocations,
            "wall_time_seconds": _round(self.wall_time_seconds),
            "cpu_process_percent_mean": _round(cpu_mean),
            "cpu_process_percent_max": _round(self.cpu_process_pct_max),
            "cpu_system_percent_mean": _round(sys_mean),
            "cpu_system_percent_max": _round(self.cpu_system_pct_max),
            "rss_peak_mb": _round(rss_mb, digits=3),
            "gpu_util_percent_mean": _round(gpu_mean),
            "gpu_memory_mb_peak": _round(self.gpu_mem_peak_mb, digits=3),
            "cpu_energy_kwh": _round(self.cpu_energy_kwh, digits=9),
            "gpu_energy_kwh": _round(self.gpu_energy_kwh, digits=9),
            "total_energy_kwh": _round(self.total_energy_kwh, digits=9),
            "emissions_kg": _round(self.emissions_kg, digits=9),
            "sample_count": self.cpu_samples,
        }


class TelemetryError(RuntimeError):
    """Raised when telemetry sampling cannot complete."""


class _PhaseScope(contextlib.AbstractContextManager):
    def __init__(self, monitor: "TelemetryMonitor", name: str):
        self._monitor = monitor
        self._name = name
        self._start = 0.0
        self._tracker = None

    def __enter__(self):
        if not self._monitor.enabled:
            return self
        self._start = time.perf_counter()
        self._monitor._enter_phase(self._name)
        self._tracker = self._monitor._start_phase_tracker(self._name)
        return self

    def __exit__(self, exc_type, exc, exc_tb):
        if not self._monitor.enabled:
            return False
        duration = time.perf_counter() - self._start
        emissions_data = None
        if self._tracker is not None:
            try:
                self._tracker.stop()
            except Exception as tracker_exc:  # pragma: no cover - defensive log
                self._monitor._logger.warning("Telemetry tracker error for phase '%s': %s", self._name, tracker_exc)
            else:
                emissions_data = getattr(self._tracker, "final_emissions_data", None)
        self._monitor._exit_phase(self._name, duration, emissions_data)
        return False


class NullTelemetryMonitor:
    """No-op helper used when telemetry is disabled."""

    enabled = False

    def __init__(self, config: TelemetryConfig, reason: str = "disabled"):
        self._config = config
        self._reason = reason

    def start(self) -> None:  # pragma: no cover - trivial
        return

    def stop(self) -> None:  # pragma: no cover - trivial
        return

    def track_phase(self, _: str) -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()

    def build_report(self, *, total_queries: int, total_predictions: int) -> Dict[str, object]:
        return {
            "telemetry_disabled": True,
            "reason": self._reason,
            "sampling_interval_seconds": self._config.sampling_interval_seconds,
            "total_queries": total_queries,
            "total_predictions": total_predictions,
        }


class TelemetryMonitor:
    """Background sampler feeding per-phase telemetry reports."""

    def __init__(self, config: TelemetryConfig, logger: Optional[logging.Logger] = None) -> None:
        self.config = config
        self.enabled = config.enabled
        self._logger = logger or logging.getLogger(__name__)
        self._process = psutil.Process()
        self._process.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None)
        self._lock = threading.Lock()
        self._phase_metrics: Dict[str, PhaseSampleAccumulator] = {}
        self._phase_stack: list[str] = []
        self._run_phase = PhaseSampleAccumulator(name="run")
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_sample_perf: float | None = None
        self._sampling_overhead = 0.0
        self._fatal_error: Exception | None = None
        self._started_at: float | None = None
        self._stopped_at: float | None = None
        self._nvml_handles: list = []
        self._nvml_initialized = False
        self._environment = self._collect_environment()
        self._run_tracker = None

    def _collect_environment(self) -> Dict[str, object]:
        metadata: Dict[str, object] = {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "processor": platform.processor(),
            "logical_cpus": psutil.cpu_count(logical=True),
            "physical_cpus": psutil.cpu_count(logical=False),
            "pid": self._process.pid,
        }
        if self.config.include_gpu_metrics and pynvml is not None:
            try:
                pynvml.nvmlInit()
                self._nvml_initialized = True
                device_count = pynvml.nvmlDeviceGetCount()
                gpus = []
                for idx in range(device_count):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
                    self._nvml_handles.append(handle)
                    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    name = pynvml.nvmlDeviceGetName(handle)
                    gpus.append(
                        {
                            "index": idx,
                            "name": name.decode() if isinstance(name, bytes) else name,
                            "memory_total_mb": round(info.total / (1024 * 1024), 3),
                        }
                    )
                metadata["gpu_count"] = device_count
                metadata["gpus"] = gpus
                driver_version = pynvml.nvmlSystemGetDriverVersion()
                nvml_version = pynvml.nvmlSystemGetNVMLVersion()
                metadata["nvidia_driver_version"] = (
                    driver_version.decode() if isinstance(driver_version, bytes) else driver_version
                )
                metadata["nvml_version"] = (
                    nvml_version.decode() if isinstance(nvml_version, bytes) else nvml_version
                )
            except Exception as exc:  # pragma: no cover - hardware guard
                self._logger.warning("Unable to initialize NVML: %s", exc)
                self._nvml_handles = []
                self._nvml_initialized = False
        else:
            metadata["gpu_count"] = 0
            metadata["gpus"] = []
        return metadata

    def start(self) -> None:
        if not self.enabled:
            return
        if self._thread and self._thread.is_alive():  # pragma: no cover - defensive guard
            raise TelemetryError("Telemetry monitor already running.")
        self._started_at = time.perf_counter()
        self._last_sample_perf = self._started_at
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._sampling_loop, name="TelemetrySampler", daemon=True)
        self._thread.start()
        if self.config.include_emissions:
            self._run_tracker = self._build_tracker("run")
            if self._run_tracker is not None:
                try:
                    self._run_tracker.start()
                except Exception as exc:  # pragma: no cover - dependency guard
                    self._logger.warning("Unable to start telemetry tracker: %s", exc)
                    self._run_tracker = None

    def stop(self) -> None:
        if not self.enabled:
            return
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2 * self.config.sampling_interval_seconds)
        self._stopped_at = time.perf_counter()
        if self._run_tracker is not None:
            try:
                self._run_tracker.stop()
            except Exception as exc:  # pragma: no cover - dependency guard
                self._logger.warning("Unable to stop telemetry tracker: %s", exc)
            else:
                emissions_data = getattr(self._run_tracker, "final_emissions_data", None)
                self._run_phase.apply_emissions(emissions_data)
        if self._nvml_initialized and pynvml is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:  # pragma: no cover - cleanup guard
                pass
        if self._fatal_error is not None:
            raise TelemetryError(f"Telemetry sampling failed: {self._fatal_error}") from self._fatal_error

    def track_phase(self, name: str) -> contextlib.AbstractContextManager[None]:
        if not self.enabled:
            return contextlib.nullcontext()
        return _PhaseScope(self, name)

    def _enter_phase(self, name: str) -> None:
        with self._lock:
            self._phase_stack.append(name)
            accumulator = self._phase_metrics.setdefault(name, PhaseSampleAccumulator(name=name))
            accumulator.invocations += 1

    def _exit_phase(self, name: str, duration: float, emissions: EmissionsData | None) -> None:
        with self._lock:
            accumulator = self._phase_metrics.setdefault(name, PhaseSampleAccumulator(name=name))
            accumulator.wall_time_seconds += max(0.0, duration)
            accumulator.apply_emissions(emissions)
            if self._phase_stack and self._phase_stack[-1] == name:
                self._phase_stack.pop()

    def _start_phase_tracker(self, phase_name: str):
        if not self.config.include_emissions:
            return None
        tracker = self._build_tracker(phase_name)
        if tracker is None:
            return None
        try:
            tracker.start()
        except Exception as exc:  # pragma: no cover - dependency guard
            self._logger.warning("Failed to start CodeCarbon tracker for phase '%s': %s", phase_name, exc)
            return None
        return tracker

    def _build_tracker(self, phase_name: str):
        if EmissionsTracker is None or OfflineEmissionsTracker is None:
            return None
        kwargs = {
            "measure_power_secs": self.config.sampling_interval_seconds,
            "save_to_file": False,
            "log_level": "error",
            "tracking_mode": "process",
            "experiment_id": phase_name,
        }
        if self.config.country_code or self.config.region or self.config.cloud_provider:
            tracker_cls = OfflineEmissionsTracker
            kwargs.update(
                {
                    "country_iso_code": self.config.country_code,
                    "region": self.config.region,
                    "cloud_provider": self.config.cloud_provider,
                    "cloud_region": self.config.cloud_region,
                }
            )
            if self.config.power_usage_effectiveness is not None:
                kwargs["pue"] = self.config.power_usage_effectiveness
        else:
            tracker_cls = EmissionsTracker
        return tracker_cls(**kwargs)

    def _sampling_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                loop_start = time.perf_counter()
                self._collect_sample()
                overhead = time.perf_counter() - loop_start
                self._sampling_overhead += overhead
                wait_time = self.config.sampling_interval_seconds - overhead
                if wait_time > 0:
                    self._stop_event.wait(wait_time)
        except Exception as exc:  # pragma: no cover - defensive guard
            self._fatal_error = exc
            self._stop_event.set()

    def _collect_sample(self) -> None:
        cpu_process = self._process.cpu_percent(interval=None)
        system_cpu = psutil.cpu_percent(interval=None)
        rss_bytes = self._process.memory_info().rss
        gpu_util = None
        gpu_mem_mb = None
        if self.config.include_gpu_metrics and self._nvml_handles:
            util_sum = 0.0
            mem_peak = 0.0
            count = 0
            for handle in self._nvml_handles:
                try:
                    rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                except Exception:  # pragma: no cover - hardware guard
                    continue
                util_sum += getattr(rates, "gpu", 0.0)
                mem_peak = max(mem_peak, mem.used / (1024 * 1024))
                count += 1
            if count:
                gpu_util = util_sum / count
                gpu_mem_mb = mem_peak

        sample = TelemetrySample(
            process_cpu_percent=cpu_process,
            system_cpu_percent=system_cpu,
            rss_bytes=rss_bytes,
            gpu_util_percent=gpu_util,
            gpu_mem_mb=gpu_mem_mb,
        )
        with self._lock:
            self._run_phase.record_sample(sample)
            active_phase = self._phase_stack[-1] if self._phase_stack else None
            if active_phase:
                accumulator = self._phase_metrics.setdefault(active_phase, PhaseSampleAccumulator(name=active_phase))
                accumulator.record_sample(sample)

    def build_report(self, *, total_queries: int, total_predictions: int) -> Dict[str, object]:
        if not self.enabled:
            return NullTelemetryMonitor(self.config).build_report(
                total_queries=total_queries,
                total_predictions=total_predictions,
            )
        total_runtime = 0.0
        if self._started_at is not None and self._stopped_at is not None:
            total_runtime = max(0.0, self._stopped_at - self._started_at)
            self._run_phase.wall_time_seconds = total_runtime
        overhead_ratio = (self._sampling_overhead / total_runtime) if total_runtime > 0 else 0.0
        overhead_within = overhead_ratio <= self.config.max_overhead_ratio if total_runtime > 0 else True
        phases = {name: metrics.to_dict() for name, metrics in sorted(self._phase_metrics.items())}
        run_stats = self._run_phase.to_dict()
        total_energy = run_stats.get("total_energy_kwh", 0.0)
        derived = {
            "energy_per_query_kwh": _round(total_energy / total_queries, digits=9)
            if total_queries
            else 0.0,
            "energy_per_hit_kwh": _round(total_energy / total_predictions, digits=9)
            if total_predictions
            else 0.0,
        }
        return {
            "telemetry_disabled": False,
            "telemetry_overhead_seconds": _round(self._sampling_overhead),
            "telemetry_overhead_ratio": _round(overhead_ratio),
            "telemetry_overhead_within_sla": overhead_within,
            "sampling_interval_seconds": self.config.sampling_interval_seconds,
            "watchdog_timeout_seconds": self.config.watchdog_timeout_seconds,
            "environment": self._environment,
            "phases": phases,
            "run": run_stats,
            "derived_metrics": derived,
            "total_queries": total_queries,
            "total_predictions": total_predictions,
        }


def build_monitor(config: TelemetryConfig, logger: Optional[logging.Logger] = None):
    """Factory returning a real or null monitor depending on config."""

    if not config.enabled:
        return NullTelemetryMonitor(config=config)
    return TelemetryMonitor(config=config, logger=logger)
