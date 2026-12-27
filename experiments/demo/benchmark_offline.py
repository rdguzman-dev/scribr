"""Offline reference-asset benchmark for the temporary EC2 build instance.

The benchmark runs one or more test-split examples through every demo preset
and measures reference synthesis, ground-truth score rendering, static
log-mel spectrogram rendering, and optional direct-to-S3 object writes. It
reports per-stage latency, process memory, and an extrapolation to the full
88,240 example + preset build.
"""

import hashlib
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from experiments.human_baseline.musicxml import musicxml, render_svg
from scribr.data import MelodyDataset
from scribr.deep_learning.logmel_cnn import (
    DEFAULT_F_MAX,
    DEFAULT_F_MIN,
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_N_MELS,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_TOP_DB,
)
from scribr.representation import Melody
from scribr.synthesis import Instrument, Synthesizer
from scribr.wav import encode_wav

from .benchmark_common import (
    DEFAULT_INSTRUMENTS,
    FULL_REFERENCE_COMBINATIONS,
    FULL_REFERENCE_EXAMPLES,
    SPECTROGRAM_NUM_FRAMES,
    collect_environment,
    peak_rss_mib,
    summarize_stages,
)

STAGES = (
    "reference_synthesis",
    "score_render",
    "spectrogram_render",
    "s3_write",
    "s3_write_wav",
    "s3_write_png",
    "s3_write_svg",
)


@dataclass(frozen=True, slots=True)
class OfflineBenchmarkOptions:
    """Configuration for one offline reference-asset benchmark run.

    Attributes:
        soundfont: SoundFont used for reference synthesis.
        data_root: Dataset root; `None` uses `MelodyDataset`'s default.
        examples: Number of test-split examples to render at all four
            presets.
        s3_bucket: Destination bucket for direct-to-S3 write measurements.
            `None` disables uploads and reports compute timings only.
        s3_prefix: S3 key prefix for benchmark objects.
        s3_region: Optional AWS region override for the S3 client.
        label: Optional instance label for the report.
    """

    soundfont: Path
    data_root: Path | None = None
    examples: int = 16
    s3_bucket: str | None = None
    s3_prefix: str = "benchmarks/reference-assets"
    s3_region: str | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        if self.examples < 1:
            raise ValueError("examples must be at least 1")

        if self.s3_bucket is not None and not self.s3_bucket.strip():
            raise ValueError("s3_bucket must be non-empty when provided")

        if not self.s3_prefix.strip():
            raise ValueError("s3_prefix must be non-empty")


def build_synthesizers(soundfont: Path) -> dict[Instrument, Synthesizer]:
    """Build one reference `Synthesizer` per demo preset."""
    return {
        instrument: Synthesizer(
            soundfont,
            program=instrument.program,
        )
        for instrument in DEFAULT_INSTRUMENTS
    }


def render_reference_score_svg(
    example_id: str,
    melody: Melody,
) -> bytes:
    """Render a black-and-white ground-truth score SVG in memory."""
    document = musicxml(
        f"Example {example_id} — reference",
        melody,
        [],
        [],
    )
    svg = render_svg(
        document,
        match_offsets=False,
        show_errors=False,
    )
    return svg.encode("utf-8")


def render_spectrogram_png(
    audio: np.ndarray,
    sample_rate: int,
    *,
    title: str,
    num_frames: int = SPECTROGRAM_NUM_FRAMES,
) -> bytes:
    """Render a static log-mel spectrogram PNG in memory."""
    if sample_rate != DEFAULT_SAMPLE_RATE:
        raise ValueError(
            f"expected {DEFAULT_SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
        )

    import librosa
    import librosa.display
    import torch
    import torchaudio
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=DEFAULT_N_FFT,
        hop_length=DEFAULT_HOP_LENGTH,
        n_mels=DEFAULT_N_MELS,
        f_min=DEFAULT_F_MIN,
        f_max=DEFAULT_F_MAX,
    )
    to_db = torchaudio.transforms.AmplitudeToDB(
        stype="power",
        top_db=DEFAULT_TOP_DB,
    )
    waveform = torch.as_tensor(audio, dtype=torch.float32)
    mel_db = np.asarray(to_db(mel(waveform)).numpy(), dtype=np.float32)
    current_frames = mel_db.shape[-1]

    if current_frames < num_frames:
        fill = float(mel_db.min()) if mel_db.size else 0.0
        mel_db = np.pad(
            mel_db,
            ((0, 0), (0, num_frames - current_frames)),
            mode="constant",
            constant_values=fill,
        )
    elif current_frames > num_frames:
        mel_db = mel_db[..., :num_frames]

    figure = Figure(figsize=(12, 5))
    FigureCanvasAgg(figure)
    axes = figure.add_subplot(1, 1, 1)
    image = librosa.display.specshow(
        mel_db,
        sr=sample_rate,
        hop_length=DEFAULT_HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        fmin=DEFAULT_F_MIN,
        fmax=DEFAULT_F_MAX,
        cmap="magma",
        ax=axes,
    )
    axes.set_title(title)
    axes.set_xlabel("Time (s)")
    axes.set_ylabel("Frequency (Hz)")
    figure.colorbar(image, ax=axes, format="%+2.0f dB", label="Power (dB)")
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=150)
    return buffer.getvalue()


def _make_s3_client(region_name: str | None) -> Any:
    try:
        import boto3  # ty: ignore[import-not-found]
    except ImportError as error:
        raise ImportError(
            "boto3 is required for direct-to-S3 benchmark writes; run with "
            "`uv run --with boto3 ...` or pass no --s3-bucket to skip S3"
        ) from error

    kwargs: dict[str, Any] = {}
    if region_name is not None:
        kwargs["region_name"] = region_name
    return boto3.client("s3", **kwargs)


def _put_s3_object(
    client: Any,
    *,
    bucket: str,
    key: str,
    body: bytes,
    content_type: str,
) -> None:
    client.put_object(
        Bucket=bucket,
        Key=key,
        Body=body,
        ContentType=content_type,
    )


def _record_latency(
    latencies: dict[str, list[float]],
    name: str,
    started: float,
) -> None:
    latencies[name].append(time.perf_counter() - started)


def _mean_seconds(
    stages: dict[str, dict[str, Any]],
    name: str,
) -> float | None:
    stage = stages.get(name)
    if not stage:
        return None
    value = stage.get("mean_seconds")
    return None if value is None else float(value)


def estimate_full_build(
    stages: dict[str, dict[str, Any]],
    sizes: dict[str, float | None],
    *,
    s3_enabled: bool,
) -> dict[str, Any]:
    """Extrapolate measured per-stage latency to the full asset build."""
    combinations = FULL_REFERENCE_COMBINATIONS
    examples = FULL_REFERENCE_EXAMPLES
    objects = combinations * 2 + examples

    synthesis = _mean_seconds(stages, "reference_synthesis")
    score = _mean_seconds(stages, "score_render")
    spectrogram = _mean_seconds(stages, "spectrogram_render")
    compute_parts = {
        "reference_synthesis": (
            synthesis * combinations if synthesis is not None else None
        ),
        "score_render": (
            score * examples if score is not None else None
        ),
        "spectrogram_render": (
            spectrogram * combinations if spectrogram is not None else None
        ),
    }
    compute_seconds = sum(
        value for value in compute_parts.values() if value is not None
    )
    s3_parts: dict[str, float | None] = {
        "s3_write_wav": None,
        "s3_write_png": None,
        "s3_write_svg": None,
    }

    if s3_enabled:
        wav_mean = _mean_seconds(stages, "s3_write_wav")
        png_mean = _mean_seconds(stages, "s3_write_png")
        svg_mean = _mean_seconds(stages, "s3_write_svg")
        s3_parts = {
            "s3_write_wav": (
                wav_mean * combinations if wav_mean is not None else None
            ),
            "s3_write_png": (
                png_mean * combinations if png_mean is not None else None
            ),
            "s3_write_svg": (
                svg_mean * examples if svg_mean is not None else None
            ),
        }

    s3_seconds = (
        sum(value for value in s3_parts.values() if value is not None)
        if s3_enabled
        else None
    )
    total_seconds = compute_seconds + (s3_seconds or 0.0)
    storage_gib = {
        "wav": _bytes_to_gib(sizes.get("wav"), combinations),
        "png": _bytes_to_gib(sizes.get("png"), combinations),
        "svg": _bytes_to_gib(sizes.get("svg"), examples),
    }
    total_storage = (
        sum(value for value in storage_gib.values() if value is not None)
        if any(value is not None for value in storage_gib.values())
        else None
    )

    return {
        "combinations": combinations,
        "examples": examples,
        "objects": objects,
        "compute_seconds": compute_seconds,
        "compute_cpu_hours": compute_seconds / 3600.0,
        "stage_seconds": {
            **compute_parts,
            **s3_parts,
        },
        "s3_write_seconds": s3_seconds,
        "total_single_process_seconds": total_seconds,
        "total_single_process_hours": total_seconds / 3600.0,
        "wall_hours_2_workers_linear": total_seconds / 2.0 / 3600.0,
        "wall_hours_4_workers_linear": total_seconds / 4.0 / 3600.0,
        "storage_gib": {
            **storage_gib,
            "total": total_storage,
        },
    }


def _bytes_to_gib(
    mean_bytes: float | None,
    count: int,
) -> float | None:
    if mean_bytes is None:
        return None
    return float(mean_bytes) * count / (1024.0 ** 3)


def _mean(values: list[int]) -> float | None:
    return float(sum(values)) / len(values) if values else None


def run_offline_benchmark(
    options: OfflineBenchmarkOptions,
) -> dict[str, Any]:
    """Run the offline reference-asset benchmark and return its report."""
    environment = collect_environment(label=options.label)
    dataset = MelodyDataset(
        split="test",
        root=options.data_root,
        max_examples=options.examples,
    )
    selected = []

    for index, example in enumerate(dataset):
        if index >= options.examples:
            break
        selected.append((f"{index:05d}", example.melody))

    if len(selected) != options.examples:
        raise ValueError(
            f"test split yielded {len(selected)} example(s), expected "
            f"{options.examples}"
        )

    synthesizers = build_synthesizers(options.soundfont)
    s3_enabled = options.s3_bucket is not None
    s3_client = (
        _make_s3_client(options.s3_region) if s3_enabled else None
    )
    base_prefix = options.s3_prefix.strip("/")
    latencies: dict[str, list[float]] = {name: [] for name in STAGES}
    sizes: dict[str, list[int]] = {"wav": [], "png": [], "svg": []}
    uploaded_keys: set[str] = set()
    deduplicated_scores = 0
    peak_after_init = peak_rss_mib()
    samples: list[dict[str, str]] = []

    for example_id, melody in selected:
        started = time.perf_counter()
        svg_bytes = render_reference_score_svg(example_id, melody)
        _record_latency(latencies, "score_render", started)
        sizes["svg"].append(len(svg_bytes))
        samples.append({"example_id": example_id})
        score_digest = hashlib.sha256(svg_bytes).hexdigest()
        score_key = f"{base_prefix}/shared/scores/{score_digest}.svg"

        if s3_enabled and score_key not in uploaded_keys:
            started = time.perf_counter()
            _put_s3_object(
                s3_client,
                bucket=options.s3_bucket,
                key=score_key,
                body=svg_bytes,
                content_type="image/svg+xml",
            )
            _record_latency(latencies, "s3_write", started)
            latencies["s3_write_svg"].append(latencies["s3_write"][-1])
            uploaded_keys.add(score_key)
        elif s3_enabled:
            deduplicated_scores += 1

        for instrument in DEFAULT_INSTRUMENTS:
            synthesizer = synthesizers[instrument]
            started = time.perf_counter()
            audio = synthesizer.synthesize(melody)
            wav_bytes = encode_wav(audio, synthesizer.sample_rate)
            _record_latency(latencies, "reference_synthesis", started)
            sizes["wav"].append(len(wav_bytes))

            started = time.perf_counter()
            png_bytes = render_spectrogram_png(
                audio,
                synthesizer.sample_rate,
                title=(
                    f"Example {example_id} ({instrument.value}): "
                    "reference log-mel spectrogram"
                ),
            )
            _record_latency(latencies, "spectrogram_render", started)
            sizes["png"].append(len(png_bytes))

            if s3_enabled:
                wav_key = (
                    f"{base_prefix}/examples/{example_id}/"
                    f"{instrument.value}/reference.wav"
                )
                started = time.perf_counter()
                _put_s3_object(
                    s3_client,
                    bucket=options.s3_bucket,
                    key=wav_key,
                    body=wav_bytes,
                    content_type="audio/wav",
                )
                _record_latency(latencies, "s3_write", started)
                latencies["s3_write_wav"].append(latencies["s3_write"][-1])

                png_key = (
                    f"{base_prefix}/examples/{example_id}/"
                    f"{instrument.value}/spectrogram.png"
                )
                started = time.perf_counter()
                _put_s3_object(
                    s3_client,
                    bucket=options.s3_bucket,
                    key=png_key,
                    body=png_bytes,
                    content_type="image/png",
                )
                _record_latency(latencies, "s3_write", started)
                latencies["s3_write_png"].append(latencies["s3_write"][-1])

    stages = summarize_stages(latencies)
    mean_sizes = {name: _mean(values) for name, values in sizes.items()}
    s3_summary = {
        "enabled": s3_enabled,
        "bucket": options.s3_bucket,
        "prefix": base_prefix if s3_enabled else None,
        "region": options.s3_region,
        "uploaded_objects": (
            len(latencies["s3_write"]) if s3_enabled else 0
        ),
        "deduplicated_scores": deduplicated_scores,
        "mean_bytes": mean_sizes,
        "total_uploaded_bytes": (
            sum(sizes["wav"]) + sum(sizes["png"]) + sum(sizes["svg"])
            if s3_enabled
            else 0
        ),
    }
    extrapolation = estimate_full_build(
        stages,
        mean_sizes,
        s3_enabled=s3_enabled,
    )

    return {
        "kind": "offline_assets",
        "environment": environment,
        "options": {
            "data_root": (
                str(options.data_root)
                if options.data_root is not None
                else None
            ),
            "soundfont": str(options.soundfont),
            "examples": options.examples,
            "combinations": options.examples
            * len(DEFAULT_INSTRUMENTS),
            "s3_bucket": options.s3_bucket,
            "s3_prefix": options.s3_prefix,
            "s3_region": options.s3_region,
        },
        "sample": {
            "examples": len(selected),
            "combinations": len(selected) * len(DEFAULT_INSTRUMENTS),
            "presets": [instrument.value for instrument in DEFAULT_INSTRUMENTS],
            "examples_selected": samples,
        },
        "stages": stages,
        "s3": s3_summary,
        "memory": {
            "peak_rss_after_init_mib": peak_after_init,
            "peak_rss_mib": peak_rss_mib(),
        },
        "extrapolation": extrapolation,
    }
