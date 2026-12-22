"""Tests for the log-mel frequency-reduction comparison."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from mlflow.tracking import MlflowClient

from experiments.deep_learning.common.data import subset_fingerprint
from experiments.deep_learning.common.spec import TrainingConfig
from experiments.deep_learning.common.training import EXPERIMENT, TrainingResult
from experiments.deep_learning.logmel_cnn import frequency
from scribr.representation import Melody, MelodyExample

CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "deep_learning"
    / "logmel_cnn"
    / "config.json"
)


def _example(index: int) -> MelodyExample:
    return MelodyExample(
        melody=Melody(),
        pitch_sequence=(21 + index % 100,) * 64,
        attributes={"index": float(index)},
    )


def _config() -> TrainingConfig:
    config = TrainingConfig.load(CONFIG_PATH)
    return replace(
        config,
        dataset=replace(config.dataset, max_examples=4, num_workers=0),
        validation=replace(config.validation, max_examples=4, num_workers=0),
        optimization=replace(
            config.optimization,
            batch_size=4,
            epochs=2,
            metric_examples=4,
        ),
    )


def _fake_subsets(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_load(spec: Any, *, root: Path | None = None) -> list[MelodyExample]:
        offset = 0 if spec.split == "train" else 1_000
        return [_example(offset + index) for index in range(spec.max_examples)]

    monkeypatch.setattr(frequency, "load_examples", fake_load)


def _fake_train(
    monkeypatch: pytest.MonkeyPatch,
    scores: dict[str, tuple[float, ...]],
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_train(config: TrainingConfig, **kwargs: Any) -> TrainingResult:
        reduction = config.model["frequency_reduction"]
        calls.append(
            {
                "config": config,
                "train_examples": kwargs["train_examples"],
                "validation_examples": kwargs["validation_examples"],
            }
        )
        epoch_scores = scores[reduction][: config.optimization.epochs]
        history = tuple(
            {
                "epoch": epoch,
                "metrics": {frequency.PRIMARY_METRIC: score},
            }
            for epoch, score in enumerate(epoch_scores, start=1)
        )
        artifacts_dir = Path(kwargs["artifacts_dir"])
        return TrainingResult(
            run_name=str(kwargs["run_name"]),
            artifacts_dir=artifacts_dir,
            best_metric=max(epoch_scores),
            best_checkpoint=artifacts_dir / "best.pt",
            history=history,
        )

    monkeypatch.setattr(frequency, "train", fake_train)
    return calls


def test_frequency_comparison_preserves_baseline_and_fixed_subsets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_subsets(monkeypatch)
    calls = _fake_train(
        monkeypatch,
        {"mean": (0.2, 0.3), "learned": (0.4, 0.35)},
    )
    config = _config()
    artifacts_dir = tmp_path / "artifacts"

    result = frequency.run_frequency_comparison(
        config,
        artifacts_dir=artifacts_dir,
        run_name="frequency-test",
    )

    assert [arm.reduction for arm in result.arms] == ["mean", "learned"]
    assert [arm.best_epoch for arm in result.arms] == [2, 1]
    assert result.winner == "learned"
    assert result.learned_delta == pytest.approx(0.1)
    assert [call["config"].model["frequency_reduction"] for call in calls] == [
        "mean",
        "learned",
    ]

    for call in calls:
        arm_config = call["config"]
        assert arm_config.optimization == config.optimization
        assert arm_config.features == config.features
        assert arm_config.dataset == config.dataset
        assert arm_config.validation == config.validation
        assert {
            key: value
            for key, value in arm_config.model.items()
            if key != "frequency_reduction"
        } == {
            key: value
            for key, value in config.model.items()
            if key != "frequency_reduction"
        }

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

    json_path, markdown_path = frequency.write_frequency_report(
        result, artifacts_dir=artifacts_dir, config=config
    )
    data = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")
    assert data["comparison"] == "frequency-reduction"
    assert data["primary_metric"] == "F-measure_no_offset"
    assert data["winner"] == "learned"
    assert data["learned_delta"] == pytest.approx(0.1)
    assert data["metadata"]["early_stopping_patience"] == 20
    assert data["arms"][0]["validation_sha256"] == data["arms"][1]["validation_sha256"]
    assert "The `mean` arm reproduces the configured baseline" in markdown
    assert "Learned minus mean: +0.1000" in markdown
    assert "| Epoch | mean | learned |" in markdown


def test_frequency_comparison_reports_ties(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_subsets(monkeypatch)
    _fake_train(
        monkeypatch,
        {"mean": (0.2, 0.3), "learned": (0.1, 0.3)},
    )

    result = frequency.run_frequency_comparison(
        _config(),
        artifacts_dir=tmp_path / "artifacts",
        run_name="frequency-tie",
    )

    assert result.winner == "tie"
    assert result.learned_delta == 0.0


def test_main_writes_and_tracks_the_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_subsets(monkeypatch)
    _fake_train(
        monkeypatch,
        {"mean": (0.2, 0.3), "learned": (0.4, 0.5)},
    )
    config_path = tmp_path / "config.json"
    _config().save(config_path)
    artifacts_dir = tmp_path / "artifacts"
    tracking_uri = tmp_path / "mlflow.db"

    frequency.main(
        [
            "--config",
            str(config_path),
            "--run-name",
            "frequency-main",
            "--artifacts-dir",
            str(artifacts_dir),
            "--tracking-uri",
            str(tracking_uri),
            "--epochs",
            "1",
        ]
    )

    assert (artifacts_dir / "frequency.json").is_file()
    assert (artifacts_dir / "frequency.md").is_file()
    client = MlflowClient(tracking_uri=f"sqlite:///{tracking_uri}")
    experiment = client.get_experiment_by_name(EXPERIMENT)
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.data.tags["comparison"] == "frequency-reduction"
    assert run.data.tags["winner"] == "learned"
    assert "validation.subset_sha256" in run.data.tags
    assert "mean.subset_sha256" in run.data.params
    assert "learned.subset_sha256" in run.data.params
    assert run.data.metrics["mean/best_F-measure_no_offset"] == 0.2
    assert run.data.metrics["learned/best_F-measure_no_offset"] == 0.4
    assert run.data.metrics["learned_minus_mean"] == pytest.approx(0.2)
    assert len(client.list_artifacts(run.info.run_id)) == 2
