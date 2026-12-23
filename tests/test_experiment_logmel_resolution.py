"""Tests for the log-mel analysis-window comparison."""

import json
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mlflow.tracking import MlflowClient

from experiments.deep_learning.common.data import subset_fingerprint
from experiments.deep_learning.common.spec import TrainingConfig
from experiments.deep_learning.common.training import EXPERIMENT, TrainingResult
from experiments.deep_learning.logmel_cnn import resolution
from experiments.deep_learning.logmel_cnn.pipeline import build_features
from scribr.representation import Melody, MelodyExample

CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "deep_learning"
    / "logmel_cnn"
    / "config.json"
)

EpochValues = tuple[float, float | None, float | None, float | None]


def _example(index: int) -> MelodyExample:
    return MelodyExample(
        melody=Melody(),
        pitch_sequence=(21 + index % 88,) * 64,
        attributes={"index": float(index)},
    )


def _config() -> TrainingConfig:
    config = TrainingConfig.load(CONFIG_PATH)
    return replace(
        config,
        dataset=replace(config.dataset, max_examples=4, num_workers=0),
        validation=replace(
            config.validation,
            max_examples=4,
            num_workers=0,
        ),
        optimization=replace(
            config.optimization,
            batch_size=4,
            epochs=2,
            metric_examples=4,
        ),
    )


def _fake_subsets(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_load(
        spec: Any,
        *,
        root: Path | None = None,
    ) -> list[MelodyExample]:
        offset = 0 if spec.split == "train" else 1_000
        return [_example(offset + index) for index in range(spec.max_examples)]

    monkeypatch.setattr(resolution, "load_examples", fake_load)


def _fake_train(
    monkeypatch: pytest.MonkeyPatch,
    scores: dict[int, tuple[EpochValues, ...]],
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_train(
        config: TrainingConfig,
        **kwargs: Any,
    ) -> TrainingResult:
        n_fft = int(config.features["n_fft"])
        calls.append(
            {
                "config": config,
                "train_examples": kwargs["train_examples"],
                "validation_examples": kwargs["validation_examples"],
            }
        )
        epoch_scores = scores[n_fft][: config.optimization.epochs]
        history = tuple(
            {
                "epoch": epoch,
                "metrics": dict(
                    zip(
                        resolution.REPORTED_METRICS,
                        values,
                        strict=True,
                    )
                ),
            }
            for epoch, values in enumerate(epoch_scores, start=1)
        )
        artifacts_dir = Path(kwargs["artifacts_dir"])
        return TrainingResult(
            run_name=str(kwargs["run_name"]),
            artifacts_dir=artifacts_dir,
            best_metric=max(score[0] for score in epoch_scores),
            best_checkpoint=artifacts_dir / "best.pt",
            history=history,
        )

    monkeypatch.setattr(resolution, "train", fake_train)
    return calls


def test_default_arms_isolate_window_duration() -> None:
    baseline, short = resolution.resolution_arms(_config())

    assert baseline.n_fft == 2048
    assert short.n_fft == 1024
    assert baseline.window_ms == pytest.approx(92.8798, abs=1e-4)
    assert short.window_ms == pytest.approx(46.4399, abs=1e-4)
    assert short.hop_length == baseline.hop_length == 256
    assert short.hop_ms == baseline.hop_ms
    assert short.num_frames == baseline.num_frames == 690
    assert short.sample_rate == baseline.sample_rate == 22_050


def test_short_arm_preserves_feature_shape() -> None:
    config = _config()
    baseline, short = resolution.resolution_arms(config)
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.1, config.features["sample_rate"]).astype(np.float32)

    baseline_features = build_features(config.features)(audio)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        short_features = build_features({**config.features, "n_fft": short.n_fft})(
            audio
        )

    expected_shape = (config.features["n_mels"], baseline.num_frames)
    assert baseline_features.shape == expected_shape
    assert short_features.shape == expected_shape
    assert np.isfinite(short_features.numpy()).all()


def test_resolution_comparison_preserves_baseline_and_fixed_subsets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_subsets(monkeypatch)
    calls = _fake_train(
        monkeypatch,
        {
            2048: (
                (0.2, 0.5, 0.4, 0.1),
                (0.3, 0.6, 0.5, 0.15),
            ),
            1024: (
                (0.4, 0.7, 0.6, 0.3),
                (0.35, 0.65, 0.55, 0.25),
            ),
        },
    )
    config = _config()
    artifacts_dir = tmp_path / "artifacts"

    result = resolution.run_resolution_comparison(
        config,
        artifacts_dir=artifacts_dir,
        run_name="resolution-test",
    )

    assert [arm.arm.name for arm in result.arms] == ["baseline", "short"]
    assert [arm.arm.n_fft for arm in result.arms] == [2048, 1024]
    assert [arm.selected_epoch for arm in result.arms] == [2, 1]
    assert result.delta(resolution.SELECTION_METRIC) == pytest.approx(0.1)
    assert result.delta(resolution.ONSET_METRIC) == pytest.approx(0.1)
    assert result.delta(resolution.OFFSET_METRIC) == pytest.approx(0.1)
    assert result.delta(resolution.JOINT_METRIC) == pytest.approx(0.15)
    assert [call["config"].features for call in calls] == [
        config.features,
        {**config.features, "n_fft": 1024},
    ]

    for call in calls:
        arm_config = call["config"]
        assert arm_config.optimization == config.optimization
        assert arm_config.model == config.model
        assert arm_config.dataset == config.dataset
        assert arm_config.validation == config.validation

    train_examples = calls[0]["train_examples"]
    validation_examples = calls[0]["validation_examples"]
    assert calls[1]["train_examples"] == train_examples
    assert calls[1]["validation_examples"] == validation_examples
    assert all(
        arm.subset_sha256 == subset_fingerprint(train_examples) for arm in result.arms
    )
    assert all(
        arm.validation_sha256 == subset_fingerprint(validation_examples)
        for arm in result.arms
    )

    json_path, markdown_path = resolution.write_resolution_report(
        result,
        artifacts_dir=artifacts_dir,
        config=config,
    )
    data = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")
    assert data["comparison"] == "feature-resolution"
    assert data["checkpoint_metric"] == resolution.SELECTION_METRIC
    assert data["arms"][0]["window_ms"] == pytest.approx(92.8798, abs=1e-4)
    assert data["arms"][1]["window_ms"] == pytest.approx(46.4399, abs=1e-4)
    assert data["arms"][0][resolution.ONSET_METRIC] == 0.6
    assert data["arms"][0][resolution.OFFSET_METRIC] == 0.5
    assert data["arms"][0][resolution.JOINT_METRIC] == 0.15
    assert data["arms"][1][resolution.ONSET_METRIC] == 0.7
    assert data["arms"][1][resolution.OFFSET_METRIC] == 0.6
    assert data["arms"][1][resolution.JOINT_METRIC] == 0.3
    assert data["short_minus_baseline"][resolution.JOINT_METRIC] == (
        pytest.approx(0.15)
    )
    assert data["metadata"]["hop_length"] == 256
    assert data["metadata"]["num_frames"] == 690
    assert "The `baseline` arm retains `n_fft=2048`" in markdown
    assert "The `short` arm changes only `n_fft` to 1024" in markdown
    assert "`F-measure` is the joint pitch/onset/offset-aware" in markdown
    assert "| Metric | Delta |" in markdown
    assert f"| {resolution.ONSET_METRIC} | +0.1000 |" in markdown
    assert "| Epoch | Arm | F-measure_no_offset |" in markdown


def test_resolution_comparison_preserves_missing_scores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_subsets(monkeypatch)
    _fake_train(
        monkeypatch,
        {
            2048: ((0.2, 0.5, float("nan"), 0.1),),
            1024: ((0.3, None, 0.4, 0.2),),
        },
    )

    result = resolution.run_resolution_comparison(
        _config(),
        artifacts_dir=tmp_path / "artifacts",
        run_name="resolution-nan",
    )

    assert result.arms[0].selected.offset is None
    assert result.arms[1].selected.onset is None
    assert result.delta(resolution.OFFSET_METRIC) is None
    assert result.delta(resolution.ONSET_METRIC) is None
    assert result.delta(resolution.JOINT_METRIC) == pytest.approx(0.1)
    json_path, markdown_path = resolution.write_resolution_report(
        result,
        artifacts_dir=tmp_path / "artifacts",
        config=_config(),
    )
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["arms"][0][resolution.OFFSET_METRIC] is None
    assert data["short_minus_baseline"][resolution.ONSET_METRIC] is None
    assert "n/a" in markdown_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("short_n_fft", [0, 2048, 4096])
def test_short_window_must_be_positive_and_shorter(
    short_n_fft: int,
) -> None:
    with pytest.raises(ValueError, match="below the baseline"):
        resolution.resolution_arms(_config(), short_n_fft=short_n_fft)


def test_short_window_must_accommodate_the_hop() -> None:
    with pytest.raises(ValueError, match="hop_length"):
        resolution.resolution_arms(_config(), short_n_fft=128)


def test_main_writes_and_tracks_the_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_subsets(monkeypatch)
    _fake_train(
        monkeypatch,
        {
            2048: ((0.2, 0.5, 0.4, 0.1),),
            1024: ((0.4, 0.7, 0.6, 0.3),),
        },
    )
    config_path = tmp_path / "config.json"
    _config().save(config_path)
    artifacts_dir = tmp_path / "artifacts"
    tracking_uri = tmp_path / "mlflow.db"

    resolution.main(
        [
            "--config",
            str(config_path),
            "--run-name",
            "resolution-main",
            "--artifacts-dir",
            str(artifacts_dir),
            "--tracking-uri",
            str(tracking_uri),
            "--epochs",
            "1",
        ]
    )

    assert (artifacts_dir / "resolution.json").is_file()
    assert (artifacts_dir / "resolution.md").is_file()
    client = MlflowClient(tracking_uri=f"sqlite:///{tracking_uri}")
    experiment = client.get_experiment_by_name(EXPERIMENT)
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.data.tags["comparison"] == "feature-resolution"
    assert "validation.subset_sha256" in run.data.tags
    assert "baseline.subset_sha256" in run.data.params
    assert "short.subset_sha256" in run.data.params
    assert run.data.params["features.baseline_n_fft"] == "2048"
    assert run.data.params["features.short_n_fft"] == "1024"
    assert run.data.params["features.hop_length"] == "256"
    assert run.data.params["features.num_frames"] == "690"
    assert run.data.metrics["baseline/selected_Onset_F-measure"] == 0.5
    assert run.data.metrics["baseline/selected_Offset_F-measure"] == 0.4
    assert run.data.metrics["baseline/selected_F-measure"] == 0.1
    assert run.data.metrics["short/selected_Onset_F-measure"] == 0.7
    assert run.data.metrics["short/selected_Offset_F-measure"] == 0.6
    assert run.data.metrics["short/selected_F-measure"] == 0.3
    assert run.data.metrics["short_minus_baseline_F-measure"] == (pytest.approx(0.2))
    assert len(client.list_artifacts(run.info.run_id)) == 2
