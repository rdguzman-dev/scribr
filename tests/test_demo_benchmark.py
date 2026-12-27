"""Tests for the demo CPU and offline reference-asset benchmarks."""

import sys
import types
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from experiments.demo.benchmark_common import (
    DEFAULT_INSTRUMENTS,
    collect_environment,
    peak_rss_mib,
    summarize_latencies,
)
from experiments.demo.benchmark_evaluation import (
    EvaluationBenchmarkOptions,
    _split_tasks,
    annotate_concurrency_scaling,
    load_pyin_transcriber,
    prepare_evaluation_fixtures,
    recommend_worker_cap,
    summarize_worker_run,
)
from experiments.demo.benchmark_offline import (
    OfflineBenchmarkOptions,
    build_synthesizers,
    run_offline_benchmark,
)
from experiments.demo.benchmark_report import (
    render_evaluation_report,
    write_benchmark_reports,
)
from scribr.representation import Melody, Note
from scribr.synthesis import Instrument
from scribr.wav import decode_wav


class FakeSynth:
    instances: ClassVar[list["FakeSynth"]] = []

    def __init__(self, *, gain: float, samplerate: float) -> None:
        self.gain = gain
        self.samplerate = samplerate

    def sfload(self, path: str) -> int:
        return 1

    def program_select(self, chan, sfid, bank, preset) -> None:
        pass

    def noteon(self, chan, key, vel) -> None:
        pass

    def noteoff(self, chan, key) -> None:
        pass

    def get_samples(self, frames: int) -> np.ndarray:
        return np.full(frames * 2, 1000, dtype=np.int16)

    def delete(self) -> None:
        pass


@pytest.fixture
def fake_fluidsynth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        sys.modules,
        "fluidsynth",
        types.SimpleNamespace(Synth=FakeSynth),
    )


def test_summarize_latencies_reports_nearest_rank_p95() -> None:
    stats = summarize_latencies([0.4, 0.1, 0.3, 0.2])

    assert stats["count"] == 4
    assert stats["total_seconds"] == pytest.approx(1.0)
    assert stats["mean_seconds"] == pytest.approx(0.25)
    assert stats["median_seconds"] == pytest.approx(0.25)
    assert stats["p95_seconds"] == 0.4
    assert stats["max_seconds"] == 0.4
    assert summarize_latencies([])["mean_seconds"] is None


def test_collect_environment_and_peak_memory() -> None:
    environment = collect_environment(label="test-instance")

    assert environment["label"] == "test-instance"
    assert environment["python"]
    assert environment["platform"]
    assert environment["logical_cpus"]
    assert peak_rss_mib() > 0


def test_prepare_evaluation_fixtures_round_robins_presets(
    tmp_path: Path,
    data_root: Path,
    fake_fluidsynth: None,
) -> None:
    soundfont = tmp_path / "dummy.sf2"
    soundfont.write_bytes(b"placeholder")
    options = EvaluationBenchmarkOptions(
        soundfont=soundfont,
        data_root=data_root,
        examples=2,
    )

    fixture = prepare_evaluation_fixtures(options, tmp_path / "fixture")
    tasks = fixture["tasks"]

    assert len(tasks) == 2
    assert [task["example_id"] for task in tasks] == ["00000", "00001"]
    assert [task["instrument"] for task in tasks] == [
        Instrument.PIANO.value,
        Instrument.ACOUSTIC_GUITAR.value,
    ]
    assert (tmp_path / "fixture" / "fixture.json").is_file()

    for task in tasks:
        audio, sample_rate = decode_wav(Path(task["wav"]).read_bytes())
        assert sample_rate == 22_050
        assert audio.size > 0


def test_load_pyin_transcriber_reads_parameters(tmp_path: Path) -> None:
    path = tmp_path / "parameters.json"
    path.write_text('{"silence_db": -30.0, "quantize": false}', encoding="utf-8")

    transcriber = load_pyin_transcriber(path)

    assert transcriber.config.silence_db == -30.0
    assert transcriber.config.quantize is False


def test_load_cnn_transcriber_requires_files(tmp_path: Path) -> None:
    from experiments.demo.benchmark_evaluation import load_cnn_transcriber

    with pytest.raises(FileNotFoundError, match="checkpoint"):
        load_cnn_transcriber(
            tmp_path / "missing.pt",
            tmp_path / "config.json",
        )


def test_split_tasks_preserves_every_task() -> None:
    tasks = [{"index": index} for index in range(5)]
    chunks = _split_tasks(tasks, 2)

    assert chunks == [
        [{"index": 0}, {"index": 2}, {"index": 4}],
        [{"index": 1}, {"index": 3}],
    ]
    with pytest.raises(ValueError, match="exceeds"):
        _split_tasks(tasks, 6)


def test_summarize_worker_run_and_recommend_cap() -> None:
    worker_one = {
        "tasks": 4,
        "startup_seconds": 0.1,
        "work_seconds": 1.0,
        "peak_rss_after_init_mib": 100.0,
        "peak_rss_mib": 120.0,
        "latencies": {
            "pyin": [0.1, 0.1, 0.1, 0.1],
            "cnn_inference": [0.05, 0.05, 0.05, 0.05],
            "prediction_audio_render": [0.1, 0.1, 0.1, 0.1],
        },
    }
    single = summarize_worker_run(1, 1.2, [worker_one])

    assert single["tasks"] == 4
    assert single["jobs_per_second"] == pytest.approx(4.0)
    assert single["mean_job_cpu_seconds"] == pytest.approx(0.25)
    assert single["memory"]["sum_worker_peak_rss_mib"] == 120.0
    assert (
        single["workloads"]["pyin"]["p95_seconds"] == pytest.approx(0.1)
    )

    worker_two = {
        **worker_one,
        "tasks": 2,
        "work_seconds": 0.6,
        "latencies": {
            "pyin": [0.15, 0.15],
            "cnn_inference": [0.075, 0.075],
            "prediction_audio_render": [0.15, 0.15],
        },
    }
    double = summarize_worker_run(2, 0.9, [worker_two, worker_two])
    scaled = annotate_concurrency_scaling([single, double])

    assert scaled[1]["speedup_vs_single"] == pytest.approx(5.0 / 3.0)
    assert scaled[1]["parallel_efficiency"] == pytest.approx(5.0 / 6.0)

    recommendation = recommend_worker_cap(
        scaled,
        total_memory_mib=240.0,
    )

    # Two workers use 240 MiB against a 168 MiB limit, so only one is
    # accepted despite the throughput gain.
    assert recommendation["recommended_cap"] == 1
    assert recommendation["evaluations"][1]["memory_within_limit"] is False


def test_offline_benchmark_writes_reports_with_fake_components(
    tmp_path: Path,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeSynthWrapper:
        sample_rate = 22_050

        def synthesize(self, melody: Melody) -> np.ndarray:
            return np.zeros(100, dtype=np.float32)

    uploads: list[dict[str, object]] = []

    class FakeS3:
        def put_object(self, **kwargs: object) -> dict[str, object]:
            uploads.append(kwargs)
            return {}

    monkeypatch.setattr(
        "experiments.demo.benchmark_offline.build_synthesizers",
        lambda soundfont: {
            instrument: FakeSynthWrapper()
            for instrument in DEFAULT_INSTRUMENTS
        },
    )
    monkeypatch.setattr(
        "experiments.demo.benchmark_offline.render_reference_score_svg",
        lambda example_id, melody: b"<svg/>",
    )
    monkeypatch.setattr(
        "experiments.demo.benchmark_offline.render_spectrogram_png",
        lambda audio, sample_rate, *, title, num_frames=736: b"png",
    )
    monkeypatch.setattr(
        "experiments.demo.benchmark_offline._make_s3_client",
        lambda region: FakeS3(),
    )
    options = OfflineBenchmarkOptions(
        soundfont=tmp_path / "dummy.sf2",
        data_root=data_root,
        examples=1,
        s3_bucket="test-bucket",
        s3_prefix="bench/prefix",
        s3_region="ca-central-1",
        label="build-instance",
    )

    report = run_offline_benchmark(options)

    assert report["kind"] == "offline_assets"
    assert report["stages"]["reference_synthesis"]["count"] == 4
    assert report["stages"]["score_render"]["count"] == 1
    assert report["stages"]["spectrogram_render"]["count"] == 4
    assert report["stages"]["s3_write_wav"]["count"] == 4
    assert report["stages"]["s3_write_png"]["count"] == 4
    assert report["stages"]["s3_write_svg"]["count"] == 1
    assert report["s3"]["uploaded_objects"] == 9
    assert report["extrapolation"]["combinations"] == 88_240
    assert report["memory"]["peak_rss_mib"] > 0

    keys = {upload["Key"] for upload in uploads}
    assert "bench/prefix/shared/scores/" in next(
        key for key in keys if key.endswith(".svg")
    )
    assert (
        "bench/prefix/examples/00000/piano/reference.wav" in keys
    )
    assert (
        "bench/prefix/examples/00000/violin/spectrogram.png" in keys
    )
    assert all(
        upload["Bucket"] == "test-bucket"
        for upload in uploads
    )

    json_path, markdown_path = write_benchmark_reports(
        report,
        tmp_path,
        name="offline",
    )
    assert json_path.is_file()
    assert markdown_path.is_file()
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Full 88,240-combination extrapolation" in markdown
    assert "Peak RSS after workload" in markdown


def test_offline_benchmark_skips_s3_without_bucket(
    tmp_path: Path,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeSynthWrapper:
        sample_rate = 22_050

        def synthesize(self, melody: Melody) -> np.ndarray:
            return np.zeros(100, dtype=np.float32)

    monkeypatch.setattr(
        "experiments.demo.benchmark_offline.build_synthesizers",
        lambda soundfont: {
            instrument: FakeSynthWrapper()
            for instrument in DEFAULT_INSTRUMENTS
        },
    )
    monkeypatch.setattr(
        "experiments.demo.benchmark_offline.render_reference_score_svg",
        lambda example_id, melody: b"<svg/>",
    )
    monkeypatch.setattr(
        "experiments.demo.benchmark_offline.render_spectrogram_png",
        lambda audio, sample_rate, *, title, num_frames=736: b"png",
    )
    options = OfflineBenchmarkOptions(
        soundfont=tmp_path / "dummy.sf2",
        data_root=data_root,
        examples=1,
    )

    report = run_offline_benchmark(options)

    assert report["s3"]["enabled"] is False
    assert report["s3"]["uploaded_objects"] == 0
    assert report["stages"]["s3_write"]["count"] == 0
    assert report["extrapolation"]["s3_write_seconds"] is None


def test_render_evaluation_report_includes_recommendation() -> None:
    report = {
        "kind": "evaluation",
        "environment": {
            "label": "instance",
            "logical_cpus": 2,
            "total_memory_mib": 2048.0,
            "packages": {},
        },
        "options": {"warmup_rounds": 2, "torch_threads": 1},
        "fixture": {"examples": 1, "fixture_preparation_seconds": 0.1},
        "runs": [],
        "recommendation": {
            "recommended_cap": 2,
            "memory_fraction_limit": 0.7,
            "min_parallel_efficiency": 0.6,
            "total_memory_mib": 2048.0,
            "evaluations": [],
        },
    }

    text = render_evaluation_report(report)

    assert "Recommended initial global evaluation-worker cap" in text
    assert "**2** concurrent evaluation worker(s)" in text


def test_build_synthesizers_covers_every_preset(
    tmp_path: Path,
    fake_fluidsynth: None,
) -> None:
    soundfont = tmp_path / "dummy.sf2"
    soundfont.write_bytes(b"placeholder")

    synthesizers = build_synthesizers(soundfont)

    assert tuple(synthesizers) == DEFAULT_INSTRUMENTS
    for instrument, synthesizer in synthesizers.items():
        assert synthesizer.program == instrument.program


def test_render_spectrogram_helper_accepts_synthetic_audio() -> None:
    pytest.importorskip("matplotlib")
    from experiments.demo.benchmark_offline import render_spectrogram_png

    audio = np.zeros(22_050, dtype=np.float32)
    audio[1000:2000] = 0.1

    data = render_spectrogram_png(
        audio,
        22_050,
        title="test",
        num_frames=16,
    )

    assert data.startswith(b"\x89PNG")


def test_offline_instrument_order_matches_demo_presets() -> None:
    assert [instrument.value for instrument in DEFAULT_INSTRUMENTS] == [
        "piano",
        "acoustic_guitar",
        "electric_guitar",
        "violin",
    ]
    assert Melody((Note(60, 0.0, 1.0),)).notes
