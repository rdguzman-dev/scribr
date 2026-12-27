"""CPU evaluation benchmark for the demo worker instance.

The benchmark measures the CPU-only portions of an evaluation job: the pYIN
transcriber, the log-mel CNN transcriber, and prediction-audio rendering. It
runs the same sample of test-split examples at each requested worker-process
concurrency level and reports per-stage latency, process memory, throughput,
and worker scaling.
"""

import multiprocessing
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from experiments.common.json import read_json, write_json
from experiments.deep_learning.common.checkpoint import load_checkpoint
from experiments.deep_learning.common.spec import TrainingConfig
from experiments.deep_learning.logmel_cnn.pipeline import (
    build_features,
    build_model,
)
from scribr.algorithmic import AlgorithmicConfig, AlgorithmicTranscriber
from scribr.data import MelodyDataset
from scribr.deep_learning.common import DeepLearningTranscriber
from scribr.representation import Melody
from scribr.synthesis import Instrument, Synthesizer
from scribr.wav import decode_wav, encode_wav, write_wav

from .benchmark_common import (
    DEFAULT_CNN_CHECKPOINT,
    DEFAULT_INSTRUMENTS,
    DEFAULT_PARAMETERS_PATH,
    WORKER_CAP_MEMORY_FRACTION,
    WORKER_CAP_MIN_PARALLEL_EFFICIENCY,
    collect_environment,
    peak_rss_mib,
    summarize_stages,
)

WORKLOADS = ("pyin", "cnn_inference", "prediction_audio_render")


@dataclass(frozen=True, slots=True)
class EvaluationBenchmarkOptions:
    """Configuration for one evaluation benchmark run.

    Attributes:
        data_root: Dataset root; `None` uses `MelodyDataset`'s default.
        soundfont: SoundFont used to render reference sample fixtures and
            prediction audio.
        parameters_path: pYIN tuning JSON accepted by
            `AlgorithmicConfig`.
        checkpoint_path: CNN checkpoint to load on CPU.
        config_path: Adjacent CNN `config.json` checked against the
            checkpoint.
        examples: Number of test-split examples to benchmark. Presets are
            assigned round-robin across the four demo instruments.
        worker_counts: Worker-process counts to benchmark.
        warmup_rounds: Untimed warmup passes before timed work in each
            worker.
        torch_threads: Intra-op CPU threads per worker process.
        label: Optional instance label for the report.
    """

    soundfont: Path
    data_root: Path | None = None
    parameters_path: Path = DEFAULT_PARAMETERS_PATH
    checkpoint_path: Path = DEFAULT_CNN_CHECKPOINT
    config_path: Path | None = None
    examples: int = 64
    worker_counts: tuple[int, ...] = (1, 2, 4)
    warmup_rounds: int = 2
    torch_threads: int = 1
    label: str | None = None

    def __post_init__(self) -> None:
        if self.examples < 1:
            raise ValueError("examples must be at least 1")

        if not self.worker_counts or any(
            count < 1 for count in self.worker_counts
        ):
            raise ValueError("worker_counts must contain positive integers")

        if self.warmup_rounds < 0:
            raise ValueError("warmup_rounds must be non-negative")

        if self.torch_threads < 1:
            raise ValueError("torch_threads must be at least 1")

        if self.config_path is None:
            object.__setattr__(
                self,
                "config_path",
                self.checkpoint_path.with_name("config.json"),
            )


def prepare_evaluation_fixtures(
    options: EvaluationBenchmarkOptions,
    directory: Path,
) -> dict[str, Any]:
    """Render a reproducible sample of pre-rendered reference audio.

    The sample is the leading `options.examples` test-split records with the
    four presets assigned round-robin. Rendering happens before the timed
    evaluation workloads because production evaluation reads pre-rendered
    reference audio.
    """
    started = time.perf_counter()
    dataset = MelodyDataset(
        split="test",
        root=options.data_root,
        max_examples=options.examples,
    )
    synthesizers = {
        instrument: Synthesizer(
            options.soundfont,
            program=instrument.program,
        )
        for instrument in DEFAULT_INSTRUMENTS
    }
    tasks: list[dict[str, Any]] = []
    directory.mkdir(parents=True, exist_ok=True)

    for index, example in enumerate(dataset):
        if index >= options.examples:
            break

        instrument = DEFAULT_INSTRUMENTS[index % len(DEFAULT_INSTRUMENTS)]
        synthesizer = synthesizers[instrument]
        audio = synthesizer.synthesize(example.melody)
        example_id = f"{index:05d}"
        wav_path = directory / f"{example_id}-{instrument.value}.wav"
        write_wav(audio, synthesizer.sample_rate, wav_path)
        tasks.append(
            {
                "index": index,
                "example_id": example_id,
                "instrument": instrument.value,
                "wav": str(wav_path),
                "sample_rate": synthesizer.sample_rate,
                "tempo": synthesizer.tempo,
            }
        )

    if len(tasks) != options.examples:
        raise ValueError(
            f"test split yielded {len(tasks)} example(s), expected "
            f"{options.examples}"
        )

    elapsed = time.perf_counter() - started
    write_json(
        {
            "examples": options.examples,
            "fixture_preparation_seconds": elapsed,
            "tasks": tasks,
        },
        directory / "fixture.json",
    )

    return {
        "tasks": tasks,
        "fixture_preparation_seconds": elapsed,
    }


def load_pyin_transcriber(parameters_path: Path) -> AlgorithmicTranscriber:
    """Load the tuned pYIN configuration into an `AlgorithmicTranscriber`."""
    data = read_json(parameters_path)

    if not isinstance(data, dict):
        raise ValueError("pYIN parameters JSON must be an object")

    return AlgorithmicTranscriber(AlgorithmicConfig(**data))


def load_cnn_transcriber(
    checkpoint_path: Path,
    config_path: Path,
) -> DeepLearningTranscriber:
    """Load the pinned CNN checkpoint and validate its adjacent config."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"CNN checkpoint not found: {checkpoint_path}")

    if not config_path.is_file():
        raise FileNotFoundError(f"CNN config not found: {config_path}")

    config, features, model = load_checkpoint(
        checkpoint_path,
        build_features=build_features,
        build_model=build_model,
    )
    adjacent = TrainingConfig.load(config_path)

    if adjacent != config:
        raise ValueError(
            "the adjacent CNN config does not match the checkpoint config"
        )

    return DeepLearningTranscriber(
        model,
        features,
        training_tempo=config.synthesis.tempo,
        device="cpu",
    )


def run_evaluation_worker(config: dict[str, Any]) -> dict[str, Any]:
    """Run one worker process's assigned evaluation workload.

    Each timed task decodes one fixture, runs pYIN, runs the CNN, and renders
    the predicted melody to WAV bytes. Warmup work is not included in the
    latency samples.
    """
    worker_started = time.perf_counter()

    import torch

    torch.set_num_threads(int(config["torch_threads"]))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    pyin = load_pyin_transcriber(Path(config["parameters_path"]))
    cnn = load_cnn_transcriber(
        Path(config["checkpoint_path"]),
        Path(config["config_path"]),
    )
    soundfont = Path(config["soundfont"])
    synthesizers = {
        Instrument(instrument): Synthesizer(
            soundfont,
            program=Instrument(instrument).program,
        )
        for instrument in DEFAULT_INSTRUMENTS
    }
    startup_seconds = time.perf_counter() - worker_started
    peak_after_init_mib = peak_rss_mib()
    tasks = config["tasks"]
    warmup_rounds = int(config["warmup_rounds"])

    if tasks and warmup_rounds:
        first = tasks[0]
        audio, sample_rate = decode_wav(Path(first["wav"]).read_bytes())
        tempo = float(first["tempo"])
        instrument = Instrument(first["instrument"])

        for _ in range(warmup_rounds):
            warmup_pyin = pyin.transcribe(audio, sample_rate, tempo)
            warmup_cnn = cnn.transcribe(audio, sample_rate, tempo)
            _render_prediction_audio(
                warmup_cnn if warmup_cnn.notes else warmup_pyin,
                instrument,
                synthesizers,
            )

    latencies: dict[str, list[float]] = {
        name: [] for name in WORKLOADS
    }
    work_started = time.perf_counter()

    for task in tasks:
        audio, sample_rate = decode_wav(Path(task["wav"]).read_bytes())
        tempo = float(task["tempo"])
        instrument = Instrument(task["instrument"])

        started = time.perf_counter()
        pyin_melody = pyin.transcribe(audio, sample_rate, tempo)
        latencies["pyin"].append(time.perf_counter() - started)

        started = time.perf_counter()
        cnn_melody = cnn.transcribe(audio, sample_rate, tempo)
        latencies["cnn_inference"].append(time.perf_counter() - started)

        render_melody = cnn_melody if cnn_melody.notes else pyin_melody
        started = time.perf_counter()
        _render_prediction_audio(render_melody, instrument, synthesizers)
        latencies["prediction_audio_render"].append(
            time.perf_counter() - started
        )

    work_seconds = time.perf_counter() - work_started

    return {
        "tasks": len(tasks),
        "startup_seconds": startup_seconds,
        "work_seconds": work_seconds,
        "peak_rss_after_init_mib": peak_after_init_mib,
        "peak_rss_mib": peak_rss_mib(),
        "latencies": latencies,
    }


def _render_prediction_audio(
    melody: Melody,
    instrument: Instrument,
    synthesizers: dict[Instrument, Synthesizer],
) -> bytes:
    synthesizer = synthesizers[instrument]
    samples = synthesizer.synthesize(melody)
    return encode_wav(samples, synthesizer.sample_rate)


def _split_tasks(
    tasks: Sequence[dict[str, Any]],
    worker_count: int,
) -> list[list[dict[str, Any]]]:
    if worker_count < 1:
        raise ValueError("worker_count must be at least 1")

    if worker_count > len(tasks):
        raise ValueError(
            f"worker_count {worker_count} exceeds task count {len(tasks)}"
        )

    return [list(tasks[index::worker_count]) for index in range(worker_count)]


def summarize_worker_run(
    worker_count: int,
    wall_seconds_including_startup: float,
    results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Combine worker process results into one concurrency-level summary."""
    total_tasks = sum(int(result["tasks"]) for result in results)
    workload_samples = {
        name: [
            latency
            for result in results
            for latency in result["latencies"][name]
        ]
        for name in WORKLOADS
    }
    workloads = summarize_stages(workload_samples)
    total_task_seconds = sum(
        stage["total_seconds"] for stage in workloads.values()
    )
    worker_work_seconds = max(
        (float(result["work_seconds"]) for result in results),
        default=0.0,
    )
    jobs_per_second = (
        total_tasks / worker_work_seconds
        if worker_work_seconds > 0 and total_tasks
        else None
    )
    worker_peaks = [
        float(result["peak_rss_mib"]) for result in results
    ]
    worker_init_peaks = [
        float(result["peak_rss_after_init_mib"]) for result in results
    ]

    return {
        "workers": worker_count,
        "tasks": total_tasks,
        "wall_seconds_including_startup": wall_seconds_including_startup,
        "worker_work_seconds": worker_work_seconds,
        "worker_startup_seconds_max": max(
            (float(result["startup_seconds"]) for result in results),
            default=0.0,
        ),
        "total_task_seconds": total_task_seconds,
        "mean_job_cpu_seconds": (
            total_task_seconds / total_tasks if total_tasks else None
        ),
        "jobs_per_second": jobs_per_second,
        "workloads": workloads,
        "memory": {
            "max_worker_peak_rss_mib": max(worker_peaks, default=0.0),
            "sum_worker_peak_rss_mib": sum(worker_peaks),
            "sum_worker_peak_rss_after_init_mib": sum(worker_init_peaks),
        },
        "per_worker": [
            {
                "worker_index": index,
                "tasks": int(result["tasks"]),
                "startup_seconds": float(result["startup_seconds"]),
                "work_seconds": float(result["work_seconds"]),
                "peak_rss_after_init_mib": float(
                    result["peak_rss_after_init_mib"]
                ),
                "peak_rss_mib": float(result["peak_rss_mib"]),
                "workloads": summarize_stages(result["latencies"]),
            }
            for index, result in enumerate(results)
        ],
    }


def annotate_concurrency_scaling(
    runs: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Add speedup and parallel efficiency relative to one worker."""
    base = next(
        (run for run in runs if int(run["workers"]) == 1),
        None,
    )
    baseline_jobs = (
        base.get("jobs_per_second") if base is not None else None
    )
    annotated: list[dict[str, Any]] = []

    for run in runs:
        entry = dict(run)
        workers = int(run["workers"])
        jobs = run.get("jobs_per_second")

        if workers == 1:
            entry["speedup_vs_single"] = 1.0
            entry["parallel_efficiency"] = 1.0
        elif baseline_jobs and jobs:
            speedup = float(jobs) / float(baseline_jobs)
            entry["speedup_vs_single"] = speedup
            entry["parallel_efficiency"] = speedup / workers
        else:
            entry["speedup_vs_single"] = None
            entry["parallel_efficiency"] = None

        annotated.append(entry)

    return annotated


def recommend_worker_cap(
    runs: Sequence[dict[str, Any]],
    *,
    total_memory_mib: float | None,
) -> dict[str, Any]:
    """Recommend a worker cap from measured throughput and memory.

    A concurrency level is acceptable when the aggregate peak RSS of its
    worker processes uses at most `WORKER_CAP_MEMORY_FRACTION` of host
    memory and, for more than one worker, parallel efficiency is at least
    `WORKER_CAP_MIN_PARALLEL_EFFICIENCY`. The largest acceptable tested
    level is returned. This covers CPU and memory only; provider latency
    and queue waiting are evaluated separately.
    """
    evaluations: list[dict[str, Any]] = []
    accepted_workers: list[int] = []

    for run in sorted(runs, key=lambda item: int(item["workers"])):
        workers = int(run["workers"])
        memory_mib = float(run["memory"]["sum_worker_peak_rss_mib"])
        memory_ok = (
            total_memory_mib is None
            or memory_mib <= WORKER_CAP_MEMORY_FRACTION * total_memory_mib
        )
        efficiency = run.get("parallel_efficiency")

        if workers == 1:
            efficiency = 1.0
            efficiency_ok = True
        else:
            efficiency_ok = (
                efficiency is not None
                and float(efficiency)
                >= WORKER_CAP_MIN_PARALLEL_EFFICIENCY
            )

        accepted = memory_ok and efficiency_ok

        if accepted:
            accepted_workers.append(workers)

        evaluations.append(
            {
                "workers": workers,
                "sum_worker_peak_rss_mib": memory_mib,
                "memory_within_limit": memory_ok,
                "parallel_efficiency": efficiency,
                "efficiency_within_limit": efficiency_ok,
                "accepted": accepted,
            }
        )

    recommended = max(accepted_workers) if accepted_workers else None
    memory_limit_mib = (
        total_memory_mib * WORKER_CAP_MEMORY_FRACTION
        if total_memory_mib is not None
        else None
    )

    return {
        "recommended_cap": recommended,
        "memory_fraction_limit": WORKER_CAP_MEMORY_FRACTION,
        "min_parallel_efficiency": WORKER_CAP_MIN_PARALLEL_EFFICIENCY,
        "total_memory_mib": total_memory_mib,
        "memory_limit_mib": memory_limit_mib,
        "evaluations": evaluations,
    }


def run_evaluation_benchmark(
    options: EvaluationBenchmarkOptions,
) -> dict[str, Any]:
    """Run the full CPU evaluation benchmark across concurrency levels."""
    if max(options.worker_counts) > options.examples:
        raise ValueError(
            "worker_counts cannot exceed the number of benchmark examples"
        )

    environment = collect_environment(label=options.label)

    with tempfile.TemporaryDirectory(prefix="scribr-eval-bench-") as temp:
        fixture = prepare_evaluation_fixtures(options, Path(temp))
        tasks = fixture["tasks"]
        runs: list[dict[str, Any]] = []

        for worker_count in options.worker_counts:
            chunks = _split_tasks(tasks, worker_count)
            context = multiprocessing.get_context("spawn")
            worker_configs = [
                {
                    "tasks": chunk,
                    "parameters_path": str(options.parameters_path),
                    "checkpoint_path": str(options.checkpoint_path),
                    "config_path": str(options.config_path),
                    "soundfont": str(options.soundfont),
                    "warmup_rounds": options.warmup_rounds,
                    "torch_threads": options.torch_threads,
                }
                for chunk in chunks
            ]
            started = time.perf_counter()

            with context.Pool(processes=worker_count) as pool:
                results = pool.map(
                    run_evaluation_worker,
                    worker_configs,
                )

            wall_seconds = time.perf_counter() - started
            runs.append(
                summarize_worker_run(worker_count, wall_seconds, results)
            )

    scaled_runs = annotate_concurrency_scaling(runs)
    recommendation = recommend_worker_cap(
        scaled_runs,
        total_memory_mib=environment.get("total_memory_mib"),
    )

    return {
        "kind": "evaluation",
        "environment": environment,
        "options": {
            "data_root": (
                str(options.data_root)
                if options.data_root is not None
                else None
            ),
            "soundfont": str(options.soundfont),
            "parameters_path": str(options.parameters_path),
            "checkpoint_path": str(options.checkpoint_path),
            "config_path": str(options.config_path),
            "examples": options.examples,
            "worker_counts": list(options.worker_counts),
            "warmup_rounds": options.warmup_rounds,
            "torch_threads": options.torch_threads,
        },
        "fixture": {
            "examples": options.examples,
            "fixture_preparation_seconds": fixture[
                "fixture_preparation_seconds"
            ],
            "tasks": [
                {
                    "index": task["index"],
                    "example_id": task["example_id"],
                    "instrument": task["instrument"],
                }
                for task in tasks
            ],
        },
        "runs": scaled_runs,
        "recommendation": recommendation,
    }
