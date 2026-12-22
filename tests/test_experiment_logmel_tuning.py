"""Tests for the log-mel CNN hyperparameter tuning experiment."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from experiments.deep_learning.common.spec import TrainingConfig
from experiments.deep_learning.common.training import TrainingResult
from experiments.deep_learning.logmel_cnn import tune
from experiments.deep_learning.logmel_cnn.pipeline import (
    build_features,
    build_model,
)
from scribr.deep_learning.logmel_cnn import LogMelSpectrogram

CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "deep_learning"
    / "logmel_cnn"
    / "config.json"
)


def _config() -> TrainingConfig:
    return TrainingConfig.load(CONFIG_PATH)


def test_search_space_matches_the_tuning_protocol() -> None:
    space = tune.search_space()

    assert space["stage1"]["class_weight_power"] == [0.25, 0.5, 0.75]
    assert space["stage1"]["learning_rate"] == [3e-4, 1e-3, 3e-3]
    assert space["stage2"]["dropout"] == [0.0, 0.1, 0.2, 0.3]
    assert space["stage2"]["weight_decay"] == [0.0, 1e-4, 1e-3]
    assert space["representation"]["hop_length"] == [128, 256]
    assert space["representation"]["n_mels"] == [64, 128, 256]
    assert space["fixed"]["metric_examples"] == 2_000
    assert space["fixed"]["seed"] == 42
    assert space["fixed"]["primary_instrument"] is None
    for stage in ("stage1", "stage2", "representation", "final"):
        assert space[stage]["validation_examples"] == 2_000


def test_stage_one_trials_cover_the_full_grid() -> None:
    config = _config()
    trials = tune.stage_one_trials(config)

    assert len(trials) == 9
    assert all(trial.stage == "stage1" for trial in trials)
    assert {
        (trial.parameters.class_weight_power, trial.parameters.learning_rate)
        for trial in trials
    } == {
        (power, learning_rate)
        for power in tune.CLASS_WEIGHT_POWERS
        for learning_rate in tune.LEARNING_RATES
    }


def test_trial_parameters_only_override_tunable_fields() -> None:
    base = _config()
    parameters = tune.TrialParameters(
        class_weight_power=0.75,
        learning_rate=3e-3,
        dropout=0.2,
        weight_decay=1e-3,
        hop_length=128,
        n_mels=64,
    )

    config = parameters.apply(
        base,
        train_examples=123,
        validation_examples=45,
        epochs=7,
    )

    assert config.dataset.max_examples == 123
    assert config.dataset.seed == 42
    assert config.validation.max_examples == 45
    assert config.validation.seed == 42
    assert config.optimization.seed == 42
    assert config.optimization.epochs == 7
    assert config.optimization.learning_rate == 3e-3
    assert config.optimization.min_learning_rate == pytest.approx(3e-4)
    assert config.optimization.weight_decay == 1e-3
    assert config.optimization.class_weight_power == 0.75
    assert config.optimization.class_weights is True
    assert config.optimization.primary_instrument is None
    assert config.optimization.metric_examples == 2_000
    assert config.optimization.early_stopping_patience is None
    assert config.optimization.batch_size == base.optimization.batch_size
    assert config.optimization.gradient_clip == base.optimization.gradient_clip
    assert config.training_instruments == base.training_instruments
    assert config.evaluation_instruments == base.evaluation_instruments
    assert config.synthesis == base.synthesis
    assert config.model["channels"] == base.model["channels"]
    assert config.model["dropout"] == 0.2
    assert config.features["hop_length"] == 128
    assert config.features["n_mels"] == 64
    assert config.features["num_frames"] == round(
        base.features["num_frames"] * base.features["hop_length"] / 128
    )


@pytest.mark.parametrize("hop_length", tune.HOP_LENGTHS)
@pytest.mark.parametrize("n_mels", tune.N_MELS)
def test_tuning_configs_build_features_and_models(
    hop_length: int,
    n_mels: int,
) -> None:
    base = _config()
    parameters = replace(
        tune._default_parameters(base),
        hop_length=hop_length,
        n_mels=n_mels,
        dropout=0.2,
    )
    config = parameters.apply(
        base,
        train_examples=10,
        validation_examples=4,
        epochs=1,
    )

    features = build_features(config.features)
    model = build_model(config.model, config.features)

    assert isinstance(features, LogMelSpectrogram)
    assert features.hop_length == hop_length
    assert features.n_mels == n_mels
    assert model.n_mels == n_mels
    assert model.channels == tuple(base.model["channels"])
    assert model.classifier[0].p == pytest.approx(0.2)


def test_unique_trials_skip_parameters_already_run() -> None:
    base = _config()
    parameters = tune._default_parameters(base)
    trials = (
        tune.Trial("stage2", "first", parameters),
        tune.Trial("stage2", "other", replace(parameters, dropout=0.2)),
        tune.Trial("stage2", "duplicate", parameters),
    )
    seen: set[tuple[Any, ...]] = set()

    unique = tune._unique_trials(trials, seen)

    assert [trial.name for trial in unique] == ["first", "other"]
    assert tune._parameter_key(parameters) in seen


def test_run_tuning_writes_trial_table_and_chosen_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_train(config: TrainingConfig, **kwargs: Any) -> TrainingResult:
        artifacts_dir = Path(kwargs["artifacts_dir"])
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = artifacts_dir / "best.pt"
        checkpoint.write_bytes(b"checkpoint")
        score = (
            config.optimization.class_weight_power
            + config.optimization.learning_rate
            + config.model["dropout"] / 10.0
            + config.features["n_mels"] / 10_000.0
        )
        per_instrument = {
            instrument.value: score / (index + 1)
            for index, instrument in enumerate(
                config.evaluation_instruments
            )
        }
        record = {
            "epoch": 2,
            "metrics": {tune.PRIMARY_METRIC: score},
            "per_instrument": {
                instrument: {tune.PRIMARY_METRIC: value}
                for instrument, value in per_instrument.items()
            },
        }
        config.save(artifacts_dir / "config.json")
        (artifacts_dir / "history.json").write_text(
            json.dumps([record]), encoding="utf-8"
        )

        return TrainingResult(
            run_name=str(kwargs["run_name"]),
            artifacts_dir=artifacts_dir,
            best_metric=score,
            best_checkpoint=checkpoint,
            history=(record,),
        )

    monkeypatch.setattr(tune, "train", fake_train)
    budgets = tune.TuningBudgets(
        stage1=tune.TuningBudget(20, 4, 1),
        stage2=tune.TuningBudget(40, 4, 1),
        final=tune.TuningBudget(100, 8, 1),
    )
    artifacts_dir = tmp_path / "tuning"

    result = tune.run_tuning(
        _config(),
        artifacts_dir=artifacts_dir,
        run_name="unit",
        top_k=2,
        budgets=budgets,
        run_final=True,
        evaluate_test=False,
    )

    assert result.chosen in result.trials
    assert result.final is not None
    assert result.final.config.dataset.max_examples == 100
    assert result.chosen_config.dataset.max_examples == 100
    assert result.chosen_config.optimization.epochs == 1
    assert result.chosen_config_path.is_file()
    assert result.trials_path.is_file()
    assert result.report_json_path.is_file()
    assert result.report_markdown_path.is_file()

    chosen = TrainingConfig.load(result.chosen_config_path)
    assert chosen == result.chosen_config

    data = json.loads(result.report_json_path.read_text(encoding="utf-8"))
    assert data["search_space"]["stage1"]["class_weight_power"] == [
        0.25,
        0.5,
        0.75,
    ]
    assert data["chosen"]["parameters"][
        "class_weight_power"
    ] == result.chosen.trial.parameters.class_weight_power
    assert data["final"]["best_epoch"] == 2
    assert "Stage 1" in result.report_markdown_path.read_text(
        encoding="utf-8"
    )

    lines = result.trials_path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("stage,trial,class_weight_power")
    assert len(lines) == len(result.trials) + 1


def test_run_tuning_resume_reuses_completed_trials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_train(config: TrainingConfig, **kwargs: Any) -> TrainingResult:
        artifacts_dir = Path(kwargs["artifacts_dir"])
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = artifacts_dir / "best.pt"
        checkpoint.write_bytes(b"checkpoint")
        score = float(config.optimization.class_weight_power)
        record = {
            "epoch": 1,
            "metrics": {tune.PRIMARY_METRIC: score},
            "per_instrument": {
                instrument.value: {tune.PRIMARY_METRIC: score}
                for instrument in config.evaluation_instruments
            },
        }
        config.save(artifacts_dir / "config.json")
        (artifacts_dir / "history.json").write_text(
            json.dumps([record]), encoding="utf-8"
        )

        return TrainingResult(
            run_name=str(kwargs["run_name"]),
            artifacts_dir=artifacts_dir,
            best_metric=score,
            best_checkpoint=checkpoint,
            history=(record,),
        )

    budgets = tune.TuningBudgets(
        stage1=tune.TuningBudget(20, 4, 1),
        stage2=tune.TuningBudget(40, 4, 1),
        final=tune.TuningBudget(100, 8, 1),
    )
    artifacts_dir = tmp_path / "tuning"
    monkeypatch.setattr(tune, "train", fake_train)

    first = tune.run_tuning(
        _config(),
        artifacts_dir=artifacts_dir,
        run_name="unit",
        top_k=2,
        budgets=budgets,
        run_final=False,
        evaluate_test=False,
    )

    def fail_train(config: TrainingConfig, **kwargs: Any) -> TrainingResult:
        raise AssertionError("completed trials should be reused")

    monkeypatch.setattr(tune, "train", fail_train)

    second = tune.run_tuning(
        _config(),
        artifacts_dir=artifacts_dir,
        run_name="unit",
        top_k=2,
        budgets=budgets,
        run_final=False,
        evaluate_test=False,
        resume=True,
    )

    assert [trial.trial.name for trial in second.trials] == [
        trial.trial.name for trial in first.trials
    ]
    assert second.chosen.trial.parameters == first.chosen.trial.parameters


def test_run_tuning_can_skip_representation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trained_stages: list[str] = []

    def fake_train(config: TrainingConfig, **kwargs: Any) -> TrainingResult:
        artifacts_dir = Path(kwargs["artifacts_dir"])
        trained_stages.append(artifacts_dir.parent.name)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = artifacts_dir / "best.pt"
        checkpoint.write_bytes(b"checkpoint")
        score = 1.0
        record = {
            "epoch": 1,
            "metrics": {tune.PRIMARY_METRIC: score},
            "per_instrument": {
                instrument.value: {tune.PRIMARY_METRIC: score}
                for instrument in config.evaluation_instruments
            },
        }
        config.save(artifacts_dir / "config.json")
        (artifacts_dir / "history.json").write_text(
            json.dumps([record]), encoding="utf-8"
        )

        return TrainingResult(
            run_name=str(kwargs["run_name"]),
            artifacts_dir=artifacts_dir,
            best_metric=score,
            best_checkpoint=checkpoint,
            history=(record,),
        )

    monkeypatch.setattr(tune, "train", fake_train)
    budgets = tune.TuningBudgets(
        stage1=tune.TuningBudget(20, 4, 1),
        stage2=tune.TuningBudget(40, 4, 1),
        final=tune.TuningBudget(100, 8, 1),
    )

    result = tune.run_tuning(
        _config(),
        artifacts_dir=tmp_path / "tuning",
        run_name="unit",
        top_k=1,
        budgets=budgets,
        run_final=False,
        evaluate_test=False,
        run_representation=False,
    )

    assert "representation" not in trained_stages
    assert all(
        trial.trial.stage != "representation" for trial in result.trials
    )
    assert result.chosen.trial.stage == "stage2"


def test_run_tuning_requires_final_training_for_test_scoring() -> None:
    with pytest.raises(ValueError, match="requires run_final"):
        tune.run_tuning(
            _config(),
            artifacts_dir="unused",
            run_name="unit",
            run_final=False,
            evaluate_test=True,
        )
