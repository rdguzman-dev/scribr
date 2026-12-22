"""Tests for the log-mel CNN tiny-subset overfit gate."""

import json
import math
from pathlib import Path
from typing import Any

import pytest
from mlflow.tracking import MlflowClient

from experiments.common.spec import SynthesisSpec
from experiments.deep_learning.common.spec import (
    DataSpec,
    OptimizationSpec,
    TrainingConfig,
)
from experiments.deep_learning.common.training import (
    EXPERIMENT,
    TrainingResult,
)
from experiments.deep_learning.logmel_cnn import overfit
from scribr.synthesis import Instrument


def tiny_config() -> TrainingConfig:
    return TrainingConfig(
        name="logmel_cnn",
        training_instruments=(Instrument.PIANO, Instrument.VIOLIN),
        evaluation_instruments=(Instrument.PIANO, Instrument.VIOLIN),
        dataset=DataSpec(
            split="train",
            max_examples=8,
            seed=7,
            num_workers=0,
        ),
        validation=DataSpec(
            split="validation",
            max_examples=4,
            seed=7,
            num_workers=0,
        ),
        synthesis=SynthesisSpec(
            sample_rate=22_050,
            tempo=120.0,
            velocity=80,
            gain=1.0,
            release_tail_seconds=0.5,
        ),
        features={"sample_rate": 22_050, "n_mels": 16},
        model={"channels": [4, 8], "dropout": 0.1},
        optimization=OptimizationSpec(
            seed=7,
            batch_size=2,
            epochs=1,
            learning_rate=0.001,
            weight_decay=0.001,
            min_learning_rate=0.0001,
            gradient_clip=1.0,
            log_every_steps=1,
            metric_examples=2,
            metric_interval=1,
            device="cpu",
        ),
    )


def gate_result(
    config: TrainingConfig,
    artifacts_dir: Path,
    *,
    loss: float,
    f_measure: float,
) -> overfit.OverfitResult:
    return overfit.OverfitResult(
        run_name="gate",
        artifacts_dir=artifacts_dir,
        best_checkpoint=artifacts_dir / "best.pt",
        config=config,
        epoch=1,
        loss=loss,
        train_loss=loss + 0.01,
        train_loss_unweighted=loss + 0.02,
        f_measure=f_measure,
    )


def test_run_overfit_uses_one_fixed_subset_and_cached_features(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_train(config: TrainingConfig, **kwargs: Any) -> TrainingResult:
        captured["config"] = config
        captured.update(kwargs)
        return TrainingResult(
            run_name="gate",
            artifacts_dir=tmp_path,
            best_metric=0.25,
            best_checkpoint=tmp_path / "best.pt",
            history=(
                {
                    "epoch": 3,
                    "val/loss": 0.01,
                    "train/loss": 0.02,
                    "train/loss_unweighted": 0.03,
                    "train/F-measure_no_offset": 0.25,
                },
            ),
        )

    monkeypatch.setattr(overfit, "train", fake_train)

    result = overfit.run_overfit(
        tiny_config(),
        artifacts_dir=tmp_path,
        run_name="gate",
        examples=4,
        epochs=3,
        batch_size=2,
    )

    config = captured["config"]
    assert config.dataset == config.validation
    assert config.dataset.split == "train"
    assert config.dataset.max_examples == 4
    assert config.dataset.seed == 7
    assert config.dataset.max_shards == 1
    assert config.training_instruments == (Instrument.PIANO,)
    assert config.evaluation_instruments == (Instrument.PIANO,)
    assert config.model["dropout"] == 0.0
    assert config.optimization.epochs == 3
    assert config.optimization.batch_size == 2
    assert config.optimization.weight_decay == 0.0
    assert config.optimization.min_learning_rate == 0.0
    assert config.optimization.metric_examples == 4
    assert config.optimization.metric_interval == 3
    assert config.optimization.early_stopping_patience is None
    assert captured["cache_features"] is True
    assert captured["stop_early"](
        {
            "val/loss": 0.01,
            "train/F-measure_no_offset": 0.25,
        }
    )
    assert not captured["stop_early"](
        {
            "val/loss": 0.01,
            "train/F-measure_no_offset": 0.0,
        }
    )
    assert not captured["stop_early"]({"val/loss": 0.01})
    assert result.epoch == 3
    assert result.loss == 0.01
    assert result.train_loss == 0.02
    assert result.train_loss_unweighted == 0.03
    assert result.f_measure == 0.25
    assert result.passed


@pytest.mark.parametrize(
    ("loss", "f_measure"),
    [
        (overfit.MAX_LOSS + 0.01, 0.1),
        (0.01, 0.0),
        (math.nan, 0.1),
        (0.01, math.nan),
        (math.inf, 0.1),
        (0.01, math.inf),
    ],
)
def test_gate_rejects_failed_or_non_finite_measurements(
    loss: float,
    f_measure: float,
) -> None:
    result = gate_result(
        tiny_config(),
        Path("artifacts"),
        loss=loss,
        f_measure=f_measure,
    )

    assert not result.passed


@pytest.mark.parametrize(
    ("loss", "f_measure", "expected_status", "expected_exit"),
    [
        (0.01, 0.1, "PASS", 0),
        (0.1, 0.1, "FAIL", 1),
        (0.01, 0.0, "FAIL", 1),
    ],
)
def test_main_writes_and_tracks_report_before_returning_gate_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    loss: float,
    f_measure: float,
    expected_status: str,
    expected_exit: int,
) -> None:
    config = tiny_config()
    config_path = tmp_path / "config.json"
    config.save(config_path)
    artifacts_dir = tmp_path / "artifacts"
    tracking_uri = tmp_path / "mlflow.db"

    def fake_run_overfit(
        _config: TrainingConfig,
        **_kwargs: Any,
    ) -> overfit.OverfitResult:
        return gate_result(
            config,
            artifacts_dir,
            loss=loss,
            f_measure=f_measure,
        )

    monkeypatch.setattr(overfit, "run_overfit", fake_run_overfit)

    exit_status = overfit.main(
        [
            "--config",
            str(config_path),
            "--run-name",
            "gate",
            "--artifacts-dir",
            str(artifacts_dir),
            "--tracking-uri",
            str(tracking_uri),
        ]
    )

    assert exit_status == expected_exit
    json_path = artifacts_dir / "overfit.json"
    markdown_path = artifacts_dir / "overfit.md"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")
    assert data["passed"] is (expected_exit == 0)
    assert data["final"]["loss"] == loss
    assert data["final"]["F-measure_no_offset"] == f_measure
    assert f"**{expected_status}**" in markdown
    assert "not a generalization score" in markdown

    client = MlflowClient(tracking_uri=f"sqlite:///{tracking_uri}")
    experiment = client.get_experiment_by_name(EXPERIMENT)
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.tags["gate"] == "tiny-subset-overfit"
    assert runs[0].data.tags["passed"] == str(expected_exit == 0).lower()
    assert runs[0].data.metrics["overfit/passed"] == float(expected_exit == 0)
    assert len(client.list_artifacts(runs[0].info.run_id)) == 2
