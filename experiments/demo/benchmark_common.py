"""Shared helpers for the demo CPU and offline asset benchmarks."""

import importlib.metadata
import math
import os
import platform
import resource
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scribr.synthesis import Instrument

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_PARAMETERS_PATH = (
    REPO_ROOT
    / "experiments"
    / "algorithmic"
    / "artifacts"
    / "tuning"
    / "best_parameters.json"
)

DEFAULT_CNN_CHECKPOINT = (
    REPO_ROOT
    / "experiments"
    / "deep_learning"
    / "logmel_cnn"
    / "artifacts"
    / "logmel-cnn-tuning-20261203-233435"
    / "final"
    / "best.pt"
)

DEFAULT_INSTRUMENTS = (
    Instrument.PIANO,
    Instrument.ACOUSTIC_GUITAR,
    Instrument.ELECTRIC_GUITAR,
    Instrument.VIOLIN,
)

FULL_REFERENCE_EXAMPLES = 22_060
PRESETS_PER_EXAMPLE = len(DEFAULT_INSTRUMENTS)
FULL_REFERENCE_COMBINATIONS = FULL_REFERENCE_EXAMPLES * PRESETS_PER_EXAMPLE

SPECTROGRAM_NUM_FRAMES = 736

# Recommendation thresholds for the initial global evaluation-worker cap.
WORKER_CAP_MEMORY_FRACTION = 0.70
WORKER_CAP_MIN_PARALLEL_EFFICIENCY = 0.60


def summarize_latencies(values: Sequence[float]) -> dict[str, Any]:
    """Summarize latency samples in seconds.

    The p95 value uses the nearest-rank definition so small benchmark
    samples still produce a value present in the data.
    """
    count = len(values)
    total = float(sum(values))

    if count == 0:
        return {
            "count": 0,
            "total_seconds": 0.0,
            "mean_seconds": None,
            "median_seconds": None,
            "p95_seconds": None,
            "max_seconds": None,
        }

    ordered = sorted(float(value) for value in values)
    median = (
        ordered[count // 2]
        if count % 2
        else (ordered[count // 2 - 1] + ordered[count // 2]) / 2.0
    )
    p95_index = min(count - 1, math.ceil(0.95 * count) - 1)

    return {
        "count": count,
        "total_seconds": total,
        "mean_seconds": total / count,
        "median_seconds": median,
        "p95_seconds": ordered[p95_index],
        "max_seconds": ordered[-1],
    }


def summarize_stages(
    latencies: Mapping[str, Sequence[float]],
) -> dict[str, dict[str, Any]]:
    """Summarize each named workload's latency samples."""
    return {
        name: summarize_latencies(samples)
        for name, samples in latencies.items()
    }


def peak_rss_mib() -> float:
    """Return this process's peak resident set size in MiB."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return float(usage) / divisor


def total_memory_mib() -> float | None:
    """Return total system memory in MiB when the platform exposes it."""
    meminfo = Path("/proc/meminfo")

    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        return float(parts[1]) / 1024.0
                    except ValueError:
                        return None

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        page_count = os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None

    return float(page_size * page_count) / (1024.0 * 1024.0)


def collect_environment(*, label: str | None = None) -> dict[str, Any]:
    """Collect host, toolchain, and package metadata for a report."""
    packages = {
        name: _package_version(name)
        for name in (
            "torch",
            "torchaudio",
            "librosa",
            "numpy",
            "scipy",
            "pyfluidsynth",
            "matplotlib",
            "verovio",
            "boto3",
        )
    }

    return {
        "label": label,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "processor": _processor_model(),
        "logical_cpus": os.cpu_count(),
        "total_memory_mib": total_memory_mib(),
        "git_commit": _git_revision(),
        "packages": packages,
    }


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _processor_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")

    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                _, _, value = line.partition(":")
                if value.strip():
                    return value.strip()

    processor = platform.processor().strip()
    return processor or platform.machine()


def _git_revision() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None

    if result.returncode != 0:
        return None

    return result.stdout.strip() or None
