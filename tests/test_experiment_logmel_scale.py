"""Tests for the fixed-compute log-mel data-scale comparison."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from mlflow.tracking import MlflowClient

from experiments.deep_learning.common.data import (
    IndexedSubset,
    subset_fingerprint,
)
from experiments.deep_learning.common.spec import TrainingConfig
from experiments.deep_learning.common.training import EXPERIMENT, TrainingResult
from experiments.deep_learning.logmel_cnn import scale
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
        dataset=replace(
            config.dataset, max_examples=4, max_shards=3, num_workers=0
        ),
        validation=replace(config.validation, max_examples=4, num_workers=0),
        optimization=replace(config.optimization, batch_size=4),
    )


def _fake_subsets(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_load_indexed(
        spec: Any, *, root: Path | None = None
    ) -> IndexedSubset:
        return IndexedSubset(
            spec=spec,
            items=tuple(
                (index, _example(index))
                for index in range(spec.max_examples)
            ),
        )

    def fake_extend(
        subset: IndexedSubset, size: int, *, root: Path | None = None
    ) -> IndexedSubset:
        items = (
            *subset.items,
            *(
                (index, _example(index))
                for index in range(len(subset.items), size)
            ),
        )
        return IndexedSubset(
            spec=replace(subset.spec, max_examples=size), items=items
        )

    monkeypatch.setattr(scale, "load_indexed_examples", fake_load_indexed)
    monkeypatch.setattr(scale, "extend_indexed_subset", fake_extend)
    monkeypatch.setattr(
        scale,
        "load_examples",
        lambda spec, *, root=None: [
            _example(1_050 + index) for index in range(4)
        ],
    )


def _fake_train(
    monkeypatch: pytest.MonkeyPatch,
    scores: dict[int, float],
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_train(config: TrainingConfig, **kwargs: Any) -> TrainingResult:
        train_examples = kwargs["train_examples"]
        validation_examples = kwargs["validation_examples"]
        calls.append(
            {
                "config": config,
                "train_examples": train_examples,
                "validation_examples": validation_examples,
            }
        )
        score = scores[config.dataset.max_examples]
        epochs = config.optimization.epochs
        batch_size = config.optimization.batch_size
        steps = epochs * (
            (config.dataset.max_examples + batch_size - 1) // batch_size
        )
        record = {
            "epoch": epochs,
            "step": steps,
            "metrics": {scale.PRIMARY_METRIC: score},
            "per_instrument": {
                instrument.value: {scale.PRIMARY_METRIC: score}
                for instrument in config.evaluation_instruments
            },
        }
        artifacts_dir = Path(kwargs["artifacts_dir"])
        return TrainingResult(
            run_name=kwargs["run_name"],
            artifacts_dir=artifacts_dir,
            best_metric=score,
            best_checkpoint=artifacts_dir / "best.pt",
            history=(record,),
        )

    monkeypatch.setattr(scale, "train", fake_train)
    return calls


def test_default_comparison_arms_have_one_million_example_views() -> None:
    small, large = scale.comparison_arms()

    assert (small.train_examples, small.epochs) == (10_000, 100)
    assert (large.train_examples, large.epochs) == (100_000, 10)
    assert small.example_views == large.example_views == 1_000_000


def test_scale_comparison_preserves_nested_data_and_fixed_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_subsets(monkeypatch)
    calls = _fake_train(monkeypatch, {4: 0.2, 8: 0.3, 16: 0.4})
    config = _config()

    result = scale.run_scale_comparison(
        config,
        artifacts_dir=tmp_path / "artifacts",
        run_name="scale-test",
        small_examples=4,
        large_examples=8,
        example_views=32,
        scale_factor=2,
    )

    assert result.winner == "large"
    assert result.scaled is not None
    assert [
        call["config"].dataset.max_examples for call in calls
    ] == [4, 8, 16]
    assert [
        call["config"].optimization.epochs for call in calls
    ] == [8, 4, 8]
    assert result.arms[0].arm.example_views == 32
    assert result.arms[1].arm.example_views == 32
    assert result.arms[0].planned_steps == 8
    assert result.arms[1].planned_steps == 8
    assert result.scaled.arm.example_views == 128

    small, large, scaled = [call["train_examples"] for call in calls]
    assert large[:4] == small
    assert scaled[:8] == large
    assert all(
        call["validation_examples"] == calls[0]["validation_examples"]
        for call in calls
    )

    for call in calls:
        arm_config = call["config"]
        assert arm_config.validation == config.validation
        assert arm_config.dataset.seed == config.dataset.seed
        assert arm_config.dataset.max_shards == config.dataset.max_shards
        assert arm_config.optimization.seed == config.optimization.seed
        assert (
            arm_config.optimization.batch_size
            == config.optimization.batch_size
        )
        assert arm_config.optimization.early_stopping_patience is None

    json_path, markdown_path = scale.write_scale_report(
        result, artifacts_dir=tmp_path / "artifacts", config=config
    )
    data = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")
    assert data["winner"] == "large"
    assert data["scaled"]["train_examples"] == 16
    assert data["scaled"]["epochs"] == 8
    assert data["metadata"]["validation"] == config.validation.to_dict()
    assert data["arms"][0]["subset_sha256"] == subset_fingerprint(small)
    assert data["arms"][0]["validation_sha256"] == data["arms"][1][
        "validation_sha256"
    ]
    assert "Early stopping is disabled" in markdown
    assert "Ran `scaled` because `large` won" in markdown


@pytest.mark.parametrize(
    ("small_score", "large_score", "winner"),
    [(0.3, 0.2, "small"), (0.2, 0.2, "tie")],
)
def test_scale_up_requires_a_strict_large_arm_win(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    small_score: float,
    large_score: float,
    winner: str,
) -> None:
    _fake_subsets(monkeypatch)
    calls = _fake_train(monkeypatch, {4: small_score, 8: large_score})

    result = scale.run_scale_comparison(
        _config(),
        artifacts_dir=tmp_path / "artifacts",
        run_name="scale-test",
        small_examples=4,
        large_examples=8,
        example_views=32,
        scale_factor=2,
    )

    assert result.winner == winner
    assert result.scaled is None
    assert len(calls) == 2


def test_scale_comparison_validates_budgets(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="divisible"):
        scale.comparison_arms(
            small_examples=3, large_examples=4, example_views=10
        )

    with pytest.raises(ValueError, match="below large_examples"):
        scale.comparison_arms(small_examples=4, large_examples=4)

    with pytest.raises(ValueError, match="scale_factor"):
        scale.run_scale_comparison(
            _config(),
            artifacts_dir=tmp_path / "artifacts",
            run_name="invalid",
            scale_factor=1,
        )


def test_main_writes_and_tracks_the_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_subsets(monkeypatch)
    _fake_train(monkeypatch, {4: 0.2, 8: 0.3, 16: 0.4})
    config_path = tmp_path / "config.json"
    _config().save(config_path)
    artifacts_dir = tmp_path / "artifacts"
    tracking_uri = tmp_path / "mlflow.db"

    scale.main(
        [
            "--config",
            str(config_path),
            "--run-name",
            "scale-main",
            "--artifacts-dir",
            str(artifacts_dir),
            "--tracking-uri",
            str(tracking_uri),
            "--small-examples",
            "4",
            "--large-examples",
            "8",
            "--example-views",
            "32",
        ]
    )

    assert (artifacts_dir / "scale.json").is_file()
    assert (artifacts_dir / "scale.md").is_file()
    client = MlflowClient(tracking_uri=f"sqlite:///{tracking_uri}")
    experiment = client.get_experiment_by_name(EXPERIMENT)
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.data.tags["comparison"] == "data-scale-fixed-example-views"
    assert run.data.tags["winner"] == "large"
    assert "validation.subset_sha256" in run.data.tags
    assert "small.subset_sha256" in run.data.params
    assert "scaled.subset_sha256" in run.data.params
    assert run.data.metrics["small/best_F-measure_no_offset"] == 0.2
    assert run.data.metrics["large/best_F-measure_no_offset"] == 0.3
    assert run.data.metrics["scaled/best_F-measure_no_offset"] == 0.4
    assert len(client.list_artifacts(run.info.run_id)) == 2
