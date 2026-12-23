"""Tests for the log-mel temporal-context comparison."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from mlflow.tracking import MlflowClient

from experiments.deep_learning.common.data import subset_fingerprint
from experiments.deep_learning.common.spec import TrainingConfig
from experiments.deep_learning.common.training import EXPERIMENT, TrainingResult
from experiments.deep_learning.logmel_cnn import temporal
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

    monkeypatch.setattr(temporal, "load_examples", fake_load)


def _fake_train(
    monkeypatch: pytest.MonkeyPatch,
    scores: dict[str, tuple[EpochValues, ...]],
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_train(
        config: TrainingConfig,
        **kwargs: Any,
    ) -> TrainingResult:
        context = config.model["temporal_context"]
        calls.append(
            {
                "config": config,
                "train_examples": kwargs["train_examples"],
                "validation_examples": kwargs["validation_examples"],
            }
        )
        epoch_scores = scores[context][: config.optimization.epochs]
        history = tuple(
            {
                "epoch": epoch,
                "metrics": dict(
                    zip(
                        temporal.REPORTED_METRICS,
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

    monkeypatch.setattr(temporal, "train", fake_train)
    return calls


def test_temporal_comparison_preserves_baseline_and_fixed_subsets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_subsets(monkeypatch)
    calls = _fake_train(
        monkeypatch,
        {
            "none": (
                (0.2, 0.5, 0.4, 0.1),
                (0.3, 0.6, 0.5, 0.15),
            ),
            "bigru": (
                (0.4, 0.7, 0.6, 0.3),
                (0.35, 0.65, 0.55, 0.25),
            ),
        },
    )
    config = _config()
    artifacts_dir = tmp_path / "artifacts"

    result = temporal.run_temporal_comparison(
        config,
        artifacts_dir=artifacts_dir,
        run_name="temporal-test",
    )

    assert [arm.context for arm in result.arms] == ["none", "bigru"]
    assert [arm.selected_epoch for arm in result.arms] == [2, 1]
    assert result.delta(temporal.SELECTION_METRIC) == pytest.approx(0.1)
    assert result.delta(temporal.ONSET_METRIC) == pytest.approx(0.1)
    assert result.delta(temporal.OFFSET_METRIC) == pytest.approx(0.1)
    assert result.delta(temporal.JOINT_METRIC) == pytest.approx(0.15)
    assert [
        call["config"].model["temporal_context"] for call in calls
    ] == ["none", "bigru"]

    for call in calls:
        arm_config = call["config"]
        assert arm_config.optimization == config.optimization
        assert arm_config.features == config.features
        assert arm_config.dataset == config.dataset
        assert arm_config.validation == config.validation
        assert {
            key: value
            for key, value in arm_config.model.items()
            if key != "temporal_context"
        } == {
            key: value
            for key, value in config.model.items()
            if key != "temporal_context"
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

    json_path, markdown_path = temporal.write_temporal_report(
        result,
        artifacts_dir=artifacts_dir,
        config=config,
    )
    data = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")
    assert data["comparison"] == "temporal-context"
    assert data["checkpoint_metric"] == temporal.SELECTION_METRIC
    assert data["arms"][0][temporal.ONSET_METRIC] == 0.6
    assert data["arms"][0][temporal.OFFSET_METRIC] == 0.5
    assert data["arms"][0][temporal.JOINT_METRIC] == 0.15
    assert data["arms"][1][temporal.ONSET_METRIC] == 0.7
    assert data["arms"][1][temporal.OFFSET_METRIC] == 0.6
    assert data["arms"][1][temporal.JOINT_METRIC] == 0.3
    assert data["bigru_minus_none"][temporal.JOINT_METRIC] == (
        pytest.approx(0.15)
    )
    assert "The `none` arm retains the short temporal convolution" in markdown
    assert "`F-measure` is the joint pitch/onset/offset-aware" in markdown
    assert "| Metric | Delta |" in markdown
    assert f"| {temporal.ONSET_METRIC} | +0.1000 |" in markdown
    assert f"| none {temporal.OFFSET_METRIC} |" in markdown


def test_temporal_comparison_preserves_missing_scores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_subsets(monkeypatch)
    _fake_train(
        monkeypatch,
        {
            "none": ((0.2, 0.5, float("nan"), 0.1),),
            "bigru": ((0.3, None, 0.4, 0.2),),
        },
    )
    config = _config()

    result = temporal.run_temporal_comparison(
        config,
        artifacts_dir=tmp_path / "artifacts",
        run_name="temporal-nan",
    )

    assert result.arms[0].selected.offset is None
    assert result.arms[1].selected.onset is None
    assert result.delta(temporal.OFFSET_METRIC) is None
    assert result.delta(temporal.ONSET_METRIC) is None
    assert result.delta(temporal.JOINT_METRIC) == pytest.approx(0.1)
    json_path, markdown_path = temporal.write_temporal_report(
        result,
        artifacts_dir=tmp_path / "artifacts",
        config=config,
    )
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["arms"][0][temporal.OFFSET_METRIC] is None
    assert data["bigru_minus_none"][temporal.ONSET_METRIC] is None
    assert "n/a" in markdown_path.read_text(encoding="utf-8")


def test_main_writes_and_tracks_the_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_subsets(monkeypatch)
    _fake_train(
        monkeypatch,
        {
            "none": ((0.2, 0.5, 0.4, 0.1),),
            "bigru": ((0.4, 0.7, 0.6, 0.3),),
        },
    )
    config_path = tmp_path / "config.json"
    _config().save(config_path)
    artifacts_dir = tmp_path / "artifacts"
    tracking_uri = tmp_path / "mlflow.db"

    temporal.main(
        [
            "--config",
            str(config_path),
            "--run-name",
            "temporal-main",
            "--artifacts-dir",
            str(artifacts_dir),
            "--tracking-uri",
            str(tracking_uri),
            "--epochs",
            "1",
        ]
    )

    assert (artifacts_dir / "temporal.json").is_file()
    assert (artifacts_dir / "temporal.md").is_file()
    client = MlflowClient(tracking_uri=f"sqlite:///{tracking_uri}")
    experiment = client.get_experiment_by_name(EXPERIMENT)
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.data.tags["comparison"] == "temporal-context"
    assert "validation.subset_sha256" in run.data.tags
    assert "none.subset_sha256" in run.data.params
    assert "bigru.subset_sha256" in run.data.params
    assert run.data.params["model.temporal_hidden_size"] == "128"
    assert run.data.metrics["none/selected_Onset_F-measure"] == 0.5
    assert run.data.metrics["none/selected_Offset_F-measure"] == 0.4
    assert run.data.metrics["none/selected_F-measure"] == 0.1
    assert run.data.metrics["bigru/selected_Onset_F-measure"] == 0.7
    assert run.data.metrics["bigru/selected_Offset_F-measure"] == 0.6
    assert run.data.metrics["bigru/selected_F-measure"] == 0.3
    assert run.data.metrics["bigru_minus_none_F-measure"] == (
        pytest.approx(0.2)
    )
    assert len(client.list_artifacts(run.info.run_id)) == 2
