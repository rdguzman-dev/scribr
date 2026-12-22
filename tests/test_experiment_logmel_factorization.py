"""Tests for the log-mel output-factorization comparison."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from mlflow.tracking import MlflowClient

from experiments.deep_learning.common.data import subset_fingerprint
from experiments.deep_learning.common.spec import TrainingConfig
from experiments.deep_learning.common.training import EXPERIMENT, TrainingResult
from experiments.deep_learning.logmel_cnn import factorization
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

    monkeypatch.setattr(factorization, "load_examples", fake_load)


def _fake_train(
    monkeypatch: pytest.MonkeyPatch,
    scores: dict[str, tuple[tuple[float, float | None], ...]],
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_train(
        config: TrainingConfig,
        **kwargs: Any,
    ) -> TrainingResult:
        encoding = config.model["output_encoding"]
        calls.append(
            {
                "config": config,
                "train_examples": kwargs["train_examples"],
                "validation_examples": kwargs["validation_examples"],
            }
        )
        epoch_scores = scores[encoding][: config.optimization.epochs]
        history = tuple(
            {
                "epoch": epoch,
                "metrics": {
                    factorization.NO_OFFSET_METRIC: no_offset,
                    factorization.OFFSET_METRIC: offset_aware,
                },
            }
            for epoch, (no_offset, offset_aware) in enumerate(
                epoch_scores,
                start=1,
            )
        )
        artifacts_dir = Path(kwargs["artifacts_dir"])
        return TrainingResult(
            run_name=str(kwargs["run_name"]),
            artifacts_dir=artifacts_dir,
            best_metric=max(score[0] for score in epoch_scores),
            best_checkpoint=artifacts_dir / "best.pt",
            history=history,
        )

    monkeypatch.setattr(factorization, "train", fake_train)
    return calls


def test_factorization_comparison_preserves_baseline_and_fixed_subsets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_subsets(monkeypatch)
    calls = _fake_train(
        monkeypatch,
        {
            "joint": ((0.2, 0.1), (0.3, 0.15)),
            "factorized": ((0.4, 0.3), (0.35, 0.25)),
        },
    )
    config = _config()
    artifacts_dir = tmp_path / "artifacts"

    result = factorization.run_factorization_comparison(
        config,
        artifacts_dir=artifacts_dir,
        run_name="factorization-test",
    )

    assert [arm.encoding for arm in result.arms] == ["joint", "factorized"]
    assert [arm.selected_epoch for arm in result.arms] == [2, 1]
    assert result.no_offset_delta == pytest.approx(0.1)
    assert result.offset_aware_delta == pytest.approx(0.15)
    assert [
        call["config"].model["output_encoding"] for call in calls
    ] == ["joint", "factorized"]

    for call in calls:
        arm_config = call["config"]
        assert arm_config.optimization == config.optimization
        assert arm_config.features == config.features
        assert arm_config.dataset == config.dataset
        assert arm_config.validation == config.validation
        assert {
            key: value
            for key, value in arm_config.model.items()
            if key != "output_encoding"
        } == {
            key: value
            for key, value in config.model.items()
            if key != "output_encoding"
        }

    train_examples = calls[0]["train_examples"]
    validation_examples = calls[0]["validation_examples"]
    assert calls[1]["train_examples"] == train_examples
    assert calls[1]["validation_examples"] == validation_examples
    assert all(
        arm.subset_sha256 == subset_fingerprint(train_examples)
        for arm in result.arms
    )
    assert all(
        arm.validation_sha256 == subset_fingerprint(validation_examples)
        for arm in result.arms
    )

    json_path, markdown_path = factorization.write_factorization_report(
        result,
        artifacts_dir=artifacts_dir,
        config=config,
    )
    data = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")
    assert data["comparison"] == "output-factorization"
    assert data["checkpoint_metric"] == "F-measure_no_offset"
    assert data["arms"][0]["F-measure_no_offset"] == 0.3
    assert data["arms"][0]["F-measure"] == 0.15
    assert data["arms"][1]["F-measure_no_offset"] == 0.4
    assert data["arms"][1]["F-measure"] == 0.3
    assert data["factorized_minus_joint"][
        "F-measure_no_offset"
    ] == pytest.approx(0.1)
    assert data["factorized_minus_joint"]["F-measure"] == pytest.approx(0.15)
    assert "Factorized minus joint `F-measure_no_offset`: +0.1000" in markdown
    assert "Factorized minus joint `F-measure`: +0.1500" in markdown
    assert "| Epoch | joint F-measure_no_offset" in markdown


def test_factorization_comparison_preserves_missing_offset_scores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_subsets(monkeypatch)
    _fake_train(
        monkeypatch,
        {
            "joint": ((0.2, float("nan")),),
            "factorized": ((0.3, 0.1),),
        },
    )

    result = factorization.run_factorization_comparison(
        _config(),
        artifacts_dir=tmp_path / "artifacts",
        run_name="factorization-nan",
    )

    assert result.arms[0].no_offset == 0.2
    assert result.arms[0].offset_aware is None
    assert result.offset_aware_delta is None
    json_path, markdown_path = factorization.write_factorization_report(
        result,
        artifacts_dir=tmp_path / "artifacts",
        config=_config(),
    )
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["arms"][0]["F-measure"] is None
    assert data["factorized_minus_joint"]["F-measure"] is None
    assert "n/a" in markdown_path.read_text(encoding="utf-8")


def test_main_writes_and_tracks_the_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_subsets(monkeypatch)
    _fake_train(
        monkeypatch,
        {
            "joint": ((0.2, 0.1),),
            "factorized": ((0.4, 0.3),),
        },
    )
    config_path = tmp_path / "config.json"
    _config().save(config_path)
    artifacts_dir = tmp_path / "artifacts"
    tracking_uri = tmp_path / "mlflow.db"

    factorization.main(
        [
            "--config",
            str(config_path),
            "--run-name",
            "factorization-main",
            "--artifacts-dir",
            str(artifacts_dir),
            "--tracking-uri",
            str(tracking_uri),
            "--epochs",
            "1",
        ]
    )

    assert (artifacts_dir / "factorization.json").is_file()
    assert (artifacts_dir / "factorization.md").is_file()
    client = MlflowClient(tracking_uri=f"sqlite:///{tracking_uri}")
    experiment = client.get_experiment_by_name(EXPERIMENT)
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.data.tags["comparison"] == "output-factorization"
    assert "validation.subset_sha256" in run.data.tags
    assert "joint.subset_sha256" in run.data.params
    assert run.data.metrics["joint/selected_F-measure_no_offset"] == 0.2
    assert run.data.metrics["joint/selected_F-measure"] == 0.1
    assert run.data.metrics["factorized/selected_F-measure_no_offset"] == 0.4
    assert run.data.metrics["factorized/selected_F-measure"] == 0.3
    assert run.data.metrics[
        "factorized_minus_joint_F-measure_no_offset"
    ] == pytest.approx(0.2)
    assert run.data.metrics["factorized_minus_joint_F-measure"] == (
        pytest.approx(0.2)
    )
    assert len(client.list_artifacts(run.info.run_id)) == 2
