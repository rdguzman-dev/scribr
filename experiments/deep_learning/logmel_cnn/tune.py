"""Tune the multi-instrument log-mel CNN in two stages.

Stage 1 screens a grid of `class_weight_power` and `learning_rate` on a
small training subset. Stage 2 re-runs the best combinations on a larger
subset, then searches `dropout` and `weight_decay` around the winning
optimizer settings. A representation-only ablation follows, varying
`hop_length` and `n_mels` with the optimizer frozen.

Every trial calls the shared training loop and becomes its own MLflow
run. Checkpoints are selected on mean validation `F-measure_no_offset`
across all four evaluation instruments, never on the test split. After
the search, the selected config trains on the full 10,000-melody subset.
The frozen checkpoint is scored on the test split once at the end.

```bash
uv run python -m experiments.deep_learning.logmel_cnn.tune
```
"""

from __future__ import annotations

import argparse
import csv
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from experiments.common.json import read_json, write_json
from experiments.common.markdown import markdown_table
from experiments.common.tracking import (
    DEFAULT_TRACKING_URI,
    git_metadata,
    log_artifact,
    log_metrics,
    log_params,
    start_run,
)
from experiments.deep_learning.common.data import (
    default_synthesizer_factory,
    load_examples,
)
from experiments.deep_learning.common.inference import (
    run_evaluation,
    write_report,
)
from experiments.deep_learning.common.spec import DataSpec, TrainingConfig
from experiments.deep_learning.common.training import (
    EXPERIMENT,
    TrainingResult,
    flatten_config,
    resolve_device,
    train,
)
from scribr.synthesis import Instrument, Synthesizer

from .pipeline import build_features, build_model

_DIR = Path(__file__).resolve().parent
_CONFIG_PATH = _DIR / "config.json"
_ARTIFACTS_DIR = _DIR / "artifacts"

PRIMARY_METRIC = "F-measure_no_offset"
SEED = 42

CLASS_WEIGHT_POWERS = (0.25, 0.5, 0.75)
LEARNING_RATES = (3e-4, 1e-3, 3e-3)
DROPOUTS = (0.0, 0.1, 0.2, 0.3)
WEIGHT_DECAYS = (0.0, 1e-4, 1e-3)
HOP_LENGTHS = (128, 256)
N_MELS = (64, 128, 256)

# Checkpoint selection uses more than the old 128-example pass, so a
# single lucky or unlucky example cannot decide the run.
METRIC_EXAMPLES = 256

STAGE1_TRAIN_EXAMPLES = 2_000
STAGE1_VALIDATION_EXAMPLES = 256
STAGE1_EPOCHS = 8
STAGE2_TRAIN_EXAMPLES = 5_000
STAGE2_VALIDATION_EXAMPLES = 256
STAGE2_EPOCHS = 10
FINAL_TRAIN_EXAMPLES = 10_000
FINAL_VALIDATION_EXAMPLES = 1_000
FINAL_EPOCHS = 30

# The previous full run trained on piano only and was scored on all four
# evaluation instruments with the old 128-example metric pass. It is the
# reference the multi-instrument search has to beat.
PIANO_ONLY_BASELINE = {
    "name": "piano-only baseline",
    "run": "logmel_cnn-20261009-002829",
    "epoch": 25,
    "metric_examples": 128,
    PRIMARY_METRIC: 0.2433,
    "piano": 0.4270,
    "acoustic_guitar": 0.2060,
    "electric_guitar": 0.2016,
    "violin": 0.1385,
}


@dataclass(frozen=True, slots=True)
class TuningBudget:
    """Data and epoch limits for one search stage.

    Attributes:
        train_examples: Training melodies drawn for each trial.
        validation_examples: Fixed validation melodies used for
            checkpoint selection.
        epochs: Training epochs per trial.
    """

    train_examples: int
    validation_examples: int
    epochs: int


@dataclass(frozen=True, slots=True)
class TuningBudgets:
    """Budgets for the two search stages and the final run."""

    stage1: TuningBudget = TuningBudget(
        STAGE1_TRAIN_EXAMPLES,
        STAGE1_VALIDATION_EXAMPLES,
        STAGE1_EPOCHS,
    )
    stage2: TuningBudget = TuningBudget(
        STAGE2_TRAIN_EXAMPLES,
        STAGE2_VALIDATION_EXAMPLES,
        STAGE2_EPOCHS,
    )
    final: TuningBudget = TuningBudget(
        FINAL_TRAIN_EXAMPLES,
        FINAL_VALIDATION_EXAMPLES,
        FINAL_EPOCHS,
    )


@dataclass(frozen=True, slots=True)
class TrialParameters:
    """The hyperparameters the tuning search is allowed to change.

    Attributes:
        class_weight_power: Exponent applied to inverse token
            frequency.
        learning_rate: Peak learning rate. The cosine schedule decays to
            10% of this value.
        dropout: Dropout probability before the classifier.
        weight_decay: AdamW weight decay.
        hop_length: Spectrogram hop in samples.
        n_mels: Number of mel channels.
    """

    class_weight_power: float
    learning_rate: float
    dropout: float
    weight_decay: float
    hop_length: int
    n_mels: int

    @property
    def min_learning_rate(self) -> float:
        """Return the cosine-schedule floor, 10% of the peak rate."""
        return self.learning_rate / 10.0

    def apply(
        self,
        config: TrainingConfig,
        *,
        train_examples: int,
        validation_examples: int,
        epochs: int,
    ) -> TrainingConfig:
        """Return `config` with this trial's overrides applied.

        The model channels, batch size, gradient clip, class weighting,
        synthesis settings, and evaluation instruments stay fixed. The
        frame count follows the chosen hop so the input still covers the
        same duration.
        """
        features = {
            **config.features,
            "hop_length": self.hop_length,
            "n_mels": self.n_mels,
            "num_frames": _num_frames_for_hop(
                config.features, self.hop_length
            ),
        }
        optimization = replace(
            config.optimization,
            seed=SEED,
            epochs=epochs,
            learning_rate=self.learning_rate,
            min_learning_rate=self.min_learning_rate,
            weight_decay=self.weight_decay,
            metric_examples=METRIC_EXAMPLES,
            class_weights=True,
            class_weight_power=self.class_weight_power,
            primary_instrument=None,
        )

        return replace(
            config,
            dataset=replace(
                config.dataset,
                max_examples=train_examples,
                seed=SEED,
            ),
            validation=replace(
                config.validation,
                max_examples=validation_examples,
                seed=SEED,
            ),
            features=features,
            model={**config.model, "dropout": self.dropout},
            optimization=optimization,
        )


@dataclass(frozen=True, slots=True)
class Trial:
    """One named point in the search.

    Attributes:
        stage: Search stage that owns the trial.
        name: Short unique name inside the stage.
        parameters: Hyperparameters the trial trains with.
    """

    stage: str
    name: str
    parameters: TrialParameters


@dataclass(frozen=True, slots=True)
class TrialResult:
    """Best validation score from one training run.

    Attributes:
        trial: The trial that was trained.
        run_name: MLflow run name.
        artifacts_dir: Directory holding the trial's checkpoints.
        checkpoint: Best validation checkpoint.
        score: Best mean validation `F-measure_no_offset`.
        best_epoch: Epoch with the best score.
        per_instrument: Per-instrument `F-measure_no_offset` at
            `best_epoch`.
        config: Full training config used by the trial.
    """

    trial: Trial
    run_name: str
    artifacts_dir: Path
    checkpoint: Path
    score: float
    best_epoch: int
    per_instrument: Mapping[str, float]
    config: TrainingConfig


@dataclass(frozen=True, slots=True)
class TuningResult:
    """Search, final run, and test evaluation from one tuning session.

    Attributes:
        run_name: Base run name shared by every trial.
        trials: Every search trial, in execution order.
        chosen: Best search trial.
        final: Final training run, or `None` when it was skipped.
        chosen_config: Config written for the final run.
        test_metrics: Overall test metrics, or an empty mapping when the
            test split was not scored.
        test_per_instrument: Per-instrument test
            `F-measure_no_offset`.
        test_examples: Number of test melodies scored, or `None` when
            the test split was not scored.
        artifacts_dir: Root output directory.
        chosen_config_path: Written `chosen_config.json`.
        trials_path: Written `trials.csv`.
        report_json_path: Written `tuning.json`.
        report_markdown_path: Written `tuning.md`.
        test_report_path: Written test report JSON, or `None`.
    """

    run_name: str
    trials: tuple[TrialResult, ...]
    chosen: TrialResult
    final: TrialResult | None
    chosen_config: TrainingConfig
    test_metrics: Mapping[str, float]
    test_per_instrument: Mapping[str, float]
    test_examples: int | None
    artifacts_dir: Path
    chosen_config_path: Path
    trials_path: Path
    report_json_path: Path
    report_markdown_path: Path
    test_report_path: Path | None


def search_space() -> dict[str, Any]:
    """Return the fixed search space in JSON-compatible form."""
    return {
        "stage1": {
            "class_weight_power": list(CLASS_WEIGHT_POWERS),
            "learning_rate": list(LEARNING_RATES),
            "train_examples": STAGE1_TRAIN_EXAMPLES,
            "validation_examples": STAGE1_VALIDATION_EXAMPLES,
            "epochs": STAGE1_EPOCHS,
        },
        "stage2": {
            "class_weight_power": list(CLASS_WEIGHT_POWERS),
            "learning_rate": list(LEARNING_RATES),
            "dropout": list(DROPOUTS),
            "weight_decay": list(WEIGHT_DECAYS),
            "train_examples": STAGE2_TRAIN_EXAMPLES,
            "validation_examples": STAGE2_VALIDATION_EXAMPLES,
            "epochs": STAGE2_EPOCHS,
        },
        "representation": {
            "hop_length": list(HOP_LENGTHS),
            "n_mels": list(N_MELS),
            "train_examples": STAGE2_TRAIN_EXAMPLES,
            "validation_examples": STAGE2_VALIDATION_EXAMPLES,
            "epochs": STAGE2_EPOCHS,
        },
        "final": {
            "train_examples": FINAL_TRAIN_EXAMPLES,
            "validation_examples": FINAL_VALIDATION_EXAMPLES,
            "epochs": FINAL_EPOCHS,
        },
        "fixed": {
            "metric_examples": METRIC_EXAMPLES,
            "seed": SEED,
            "primary_instrument": None,
        },
    }


def stage_one_trials(config: TrainingConfig) -> tuple[Trial, ...]:
    """Return the full `class_weight_power` by `learning_rate` grid."""
    base = _default_parameters(config)

    return tuple(
        Trial(
            stage="stage1",
            name=f"power{power:g}-lr{learning_rate:g}",
            parameters=replace(
                base,
                class_weight_power=power,
                learning_rate=learning_rate,
            ),
        )
        for power in CLASS_WEIGHT_POWERS
        for learning_rate in LEARNING_RATES
    )


def _default_parameters(config: TrainingConfig) -> TrialParameters:
    return TrialParameters(
        class_weight_power=float(config.optimization.class_weight_power),
        learning_rate=float(config.optimization.learning_rate),
        dropout=float(config.model.get("dropout", 0.0)),
        weight_decay=float(config.optimization.weight_decay),
        hop_length=int(config.features["hop_length"]),
        n_mels=int(config.features["n_mels"]),
    )


def _num_frames_for_hop(
    features: Mapping[str, Any],
    hop_length: int,
) -> int:
    """Return a frame count that keeps the configured duration.

    `num_frames` is fixed in the base config, so changing the hop would
    otherwise change how much audio reaches the model.
    """
    base_hop = int(features["hop_length"])
    base_frames = int(features["num_frames"])

    if hop_length == base_hop:
        return base_frames

    return round(base_frames * base_hop / hop_length)


def _top_trials(
    results: Sequence[TrialResult],
    *,
    count: int,
) -> tuple[TrialResult, ...]:
    """Return the `count` best trials, highest score first."""
    if count < 1:
        raise ValueError("count must be positive")

    return tuple(
        sorted(results, key=lambda result: result.score, reverse=True)[:count]
    )


def _best_trial(results: Sequence[TrialResult]) -> TrialResult:
    if not results:
        raise ValueError("at least one trial result is required")

    return max(results, key=lambda result: result.score)


def _parameter_key(parameters: TrialParameters) -> tuple[Any, ...]:
    return (
        parameters.class_weight_power,
        parameters.learning_rate,
        parameters.dropout,
        parameters.weight_decay,
        parameters.hop_length,
        parameters.n_mels,
    )


def _unique_trials(
    trials: Sequence[Trial],
    seen: set[tuple[Any, ...]],
) -> tuple[Trial, ...]:
    """Drop trials whose parameters were already run in this stage."""
    unique: list[Trial] = []

    for trial in trials:
        key = _parameter_key(trial.parameters)

        if key in seen:
            continue

        seen.add(key)
        unique.append(trial)

    return tuple(unique)


def _optimizer_trials(
    promoted: Sequence[TrialResult],
) -> tuple[Trial, ...]:
    return tuple(
        Trial(
            stage="stage2",
            name=f"optimizer-{result.trial.name}",
            parameters=result.trial.parameters,
        )
        for result in promoted
    )


def _dropout_trials(parameters: TrialParameters) -> tuple[Trial, ...]:
    return tuple(
        Trial(
            stage="stage2",
            name=f"dropout{dropout:g}",
            parameters=replace(parameters, dropout=dropout),
        )
        for dropout in DROPOUTS
    )


def _weight_decay_trials(parameters: TrialParameters) -> tuple[Trial, ...]:
    return tuple(
        Trial(
            stage="stage2",
            name=f"weight-decay{weight_decay:g}",
            parameters=replace(parameters, weight_decay=weight_decay),
        )
        for weight_decay in WEIGHT_DECAYS
    )


def _representation_trials(
    parameters: TrialParameters,
) -> tuple[Trial, ...]:
    return tuple(
        Trial(
            stage="representation",
            name=f"hop{hop_length}-mels{n_mels}",
            parameters=replace(
                parameters,
                hop_length=hop_length,
                n_mels=n_mels,
            ),
        )
        for hop_length in HOP_LENGTHS
        for n_mels in N_MELS
    )


def _run_trials(
    trials: Sequence[Trial],
    config: TrainingConfig,
    *,
    budget: TuningBudget,
    artifacts_dir: Path,
    run_name: str,
    tracking_uri: str | Path,
    soundfont_path: str | Path | None,
    data_root: str | Path | None,
    device: str | None,
    synthesizer_factory: Callable[[Instrument], Synthesizer] | None,
    resume: bool,
) -> tuple[TrialResult, ...]:
    results: list[TrialResult] = []

    for trial in trials:
        trial_config = trial.parameters.apply(
            config,
            train_examples=budget.train_examples,
            validation_examples=budget.validation_examples,
            epochs=budget.epochs,
        )
        trial_dir = artifacts_dir / trial.stage / trial.name
        trial_run_name = f"{run_name}-{trial.stage}-{trial.name}"
        result = (
            _completed_trial(
                trial,
                trial_config,
                artifacts_dir=trial_dir,
                run_name=trial_run_name,
            )
            if resume
            else None
        )

        if result is None:
            result = _train_trial(
                trial,
                trial_config,
                artifacts_dir=trial_dir,
                run_name=trial_run_name,
                tracking_uri=tracking_uri,
                soundfont_path=soundfont_path,
                data_root=data_root,
                device=device,
                synthesizer_factory=synthesizer_factory,
            )
        else:
            print(f"[{trial.stage}] {trial.name}: reused", flush=True)

        results.append(result)
        print(
            f"[{trial.stage}] {trial.name}: {result.score:.4f} "
            f"(epoch {result.best_epoch})",
            flush=True,
        )

    return tuple(results)


def _completed_trial(
    trial: Trial,
    config: TrainingConfig,
    *,
    artifacts_dir: Path,
    run_name: str,
) -> TrialResult | None:
    """Load a finished trial, or return `None` when it needs training.

    A trial counts as finished only when its config, history, and best
    checkpoint all exist. Checkpoints do not store optimizer state, so
    an interrupted trial is retrained from scratch rather than resumed
    mid-epoch.
    """
    history_path = artifacts_dir / "history.json"
    config_path = artifacts_dir / "config.json"
    checkpoint = artifacts_dir / "best.pt"

    if not (
        history_path.is_file()
        and config_path.is_file()
        and checkpoint.is_file()
    ):
        return None

    saved_config = TrainingConfig.load(config_path)

    if saved_config != config:
        raise ValueError(
            f"cannot resume {trial.stage}/{trial.name}: saved config does "
            "not match the current search"
        )

    record = _best_record(read_json(history_path))

    if record is None:
        return None

    return TrialResult(
        trial=trial,
        run_name=run_name,
        artifacts_dir=artifacts_dir,
        checkpoint=checkpoint,
        score=_finite_score(record["metrics"].get(PRIMARY_METRIC)),
        best_epoch=int(record["epoch"]),
        per_instrument={
            instrument: _finite_score(metrics.get(PRIMARY_METRIC))
            for instrument, metrics in record.get(
                "per_instrument", {}
            ).items()
        },
        config=config,
    )


def _train_trial(
    trial: Trial,
    config: TrainingConfig,
    *,
    artifacts_dir: Path,
    run_name: str,
    tracking_uri: str | Path,
    soundfont_path: str | Path | None,
    data_root: str | Path | None,
    device: str | None,
    synthesizer_factory: Callable[[Instrument], Synthesizer] | None,
) -> TrialResult:
    training = train(
        config,
        build_features=build_features,
        build_model=build_model,
        artifacts_dir=artifacts_dir,
        run_name=run_name,
        tracking_uri=tracking_uri,
        soundfont_path=soundfont_path,
        data_root=data_root,
        device=device,
        synthesizer_factory=synthesizer_factory,
    )
    record = _best_record(training.history)
    score = (
        _finite_score(record["metrics"].get(PRIMARY_METRIC))
        if record is not None
        else _finite_score(training.best_metric)
    )
    per_instrument = (
        {
            instrument: _finite_score(metrics.get(PRIMARY_METRIC))
            for instrument, metrics in record.get(
                "per_instrument", {}
            ).items()
        }
        if record is not None
        else {}
    )

    return TrialResult(
        trial=trial,
        run_name=training.run_name,
        artifacts_dir=training.artifacts_dir,
        checkpoint=training.best_checkpoint,
        score=score,
        best_epoch=int(record["epoch"]) if record is not None else 0,
        per_instrument=per_instrument,
        config=config,
    )


def _best_record(
    history: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    """Return the history record with the best mean validation score."""
    records = [
        record
        for record in history
        if PRIMARY_METRIC in record.get("metrics", {})
    ]

    if not records:
        return None

    return max(
        records,
        key=lambda record: _finite_score(
            record["metrics"].get(PRIMARY_METRIC)
        ),
    )


def _finite_score(value: Any) -> float:
    if value is None:
        return 0.0

    score = float(value)

    return score if math.isfinite(score) else 0.0


def run_tuning(
    config: TrainingConfig,
    *,
    artifacts_dir: str | Path,
    run_name: str,
    top_k: int = 3,
    tracking_uri: str | Path = DEFAULT_TRACKING_URI,
    soundfont_path: str | Path | None = None,
    data_root: str | Path | None = None,
    device: str | None = None,
    test_examples: int = 512,
    run_final: bool = True,
    evaluate_test: bool = True,
    run_representation: bool = True,
    synthesizer_factory: Callable[[Instrument], Synthesizer] | None = None,
    budgets: TuningBudgets | None = None,
    baseline: Mapping[str, Any] | None = None,
    resume: bool = False,
) -> TuningResult:
    """Run the two-stage search, final training, and test evaluation.

    Args:
        config: Base multi-instrument training configuration. Its
            features, model, synthesis, and evaluation instruments are
            kept except for the fields the search overrides.
        artifacts_dir: Root directory for trials and reports.
        run_name: Base name for trial and summary runs.
        top_k: Number of stage-1 trials promoted to stage 2.
        tracking_uri: MLflow tracking store.
        soundfont_path: SoundFont override; defaults to
            `SCRIBR_SOUNDFONT`. Ignored when `synthesizer_factory` is
            given.
        data_root: Dataset root override, for tests and non-default
            checkouts.
        device: Device override; defaults to the configured device.
        test_examples: Number of test melodies scored after the config
            is frozen.
        run_final: Train the final full-size model. When `False`, the
            search stops after the representation ablation.
        evaluate_test: Score the frozen final checkpoint on the test
            split. Requires `run_final`.
        run_representation: Run the representation ablation after the
            optimizer search. Set to `False` to train the final model
            from the best completed search trial.
        synthesizer_factory: Per-instrument synthesizer factory, for
            tests.
        budgets: Search and final budgets. Defaults to the protocol
            sizes.
        baseline: Piano-only comparison scores. Defaults to
            `PIANO_ONLY_BASELINE`.
        resume: Reuse completed trial artifacts instead of retraining
            them. An interrupted trial starts over because checkpoints
            do not include optimizer state.

    Returns:
        The chosen trial, final run, test metrics, and output paths.
    """
    if evaluate_test and not run_final:
        raise ValueError("evaluate_test requires run_final")

    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    budgets = budgets or TuningBudgets()
    baseline = (
        PIANO_ONLY_BASELINE if baseline is None else dict(baseline)
    )
    trials: list[TrialResult] = []

    stage1 = _run_trials(
        stage_one_trials(config),
        config,
        budget=budgets.stage1,
        artifacts_dir=artifacts,
        run_name=run_name,
        tracking_uri=tracking_uri,
        soundfont_path=soundfont_path,
        data_root=data_root,
        device=device,
        synthesizer_factory=synthesizer_factory,
        resume=resume,
    )
    trials.extend(stage1)
    promoted = _top_trials(stage1, count=top_k)

    optimizer = _run_trials(
        _optimizer_trials(promoted),
        config,
        budget=budgets.stage2,
        artifacts_dir=artifacts,
        run_name=run_name,
        tracking_uri=tracking_uri,
        soundfont_path=soundfont_path,
        data_root=data_root,
        device=device,
        synthesizer_factory=synthesizer_factory,
        resume=resume,
    )
    trials.extend(optimizer)
    seen = {_parameter_key(result.trial.parameters) for result in optimizer}
    best = _best_trial(optimizer)

    dropout = _run_trials(
        _unique_trials(_dropout_trials(best.trial.parameters), seen),
        config,
        budget=budgets.stage2,
        artifacts_dir=artifacts,
        run_name=run_name,
        tracking_uri=tracking_uri,
        soundfont_path=soundfont_path,
        data_root=data_root,
        device=device,
        synthesizer_factory=synthesizer_factory,
        resume=resume,
    )
    trials.extend(dropout)
    seen.update(_parameter_key(result.trial.parameters) for result in dropout)
    best = _best_trial((*optimizer, *dropout))

    weight_decay = _run_trials(
        _unique_trials(_weight_decay_trials(best.trial.parameters), seen),
        config,
        budget=budgets.stage2,
        artifacts_dir=artifacts,
        run_name=run_name,
        tracking_uri=tracking_uri,
        soundfont_path=soundfont_path,
        data_root=data_root,
        device=device,
        synthesizer_factory=synthesizer_factory,
        resume=resume,
    )
    trials.extend(weight_decay)
    seen.update(
        _parameter_key(result.trial.parameters) for result in weight_decay
    )
    best = _best_trial((*optimizer, *dropout, *weight_decay))

    representation: tuple[TrialResult, ...] = ()

    if run_representation:
        representation = _run_trials(
            _unique_trials(
                _representation_trials(best.trial.parameters), seen
            ),
            config,
            budget=budgets.stage2,
            artifacts_dir=artifacts,
            run_name=run_name,
            tracking_uri=tracking_uri,
            soundfont_path=soundfont_path,
            data_root=data_root,
            device=device,
            synthesizer_factory=synthesizer_factory,
            resume=resume,
        )
        trials.extend(representation)

    chosen = _best_trial(
        (*optimizer, *dropout, *weight_decay, *representation)
    )
    chosen_config = chosen.trial.parameters.apply(
        config,
        train_examples=budgets.final.train_examples,
        validation_examples=budgets.final.validation_examples,
        epochs=budgets.final.epochs,
    )
    chosen_config_path = artifacts / "chosen_config.json"
    chosen_config.save(chosen_config_path)

    final: TrialResult | None = None
    test_metrics: dict[str, float] = {}
    test_per_instrument: dict[str, float] = {}
    test_report_path: Path | None = None
    scored_test_examples: int | None = None

    if run_final:
        final_trial = Trial("final", "final", chosen.trial.parameters)
        final = (
            _completed_trial(
                final_trial,
                chosen_config,
                artifacts_dir=artifacts / "final",
                run_name=f"{run_name}-final",
            )
            if resume
            else None
        )

        if final is None:
            final = _train_trial(
                final_trial,
                chosen_config,
                artifacts_dir=artifacts / "final",
                run_name=f"{run_name}-final",
                tracking_uri=tracking_uri,
                soundfont_path=soundfont_path,
                data_root=data_root,
                device=device,
                synthesizer_factory=synthesizer_factory,
            )
        else:
            print("[final] final: reused", flush=True)

        trials.append(final)
        print(
            f"[final] {final.score:.4f} (epoch {final.best_epoch})",
            flush=True,
        )

        if evaluate_test:
            (
                test_metrics,
                test_per_instrument,
                test_report_path,
            ) = _evaluate_test(
                final,
                config,
                artifacts_dir=artifacts / "test",
                run_name=f"{run_name}-test",
                tracking_uri=tracking_uri,
                soundfont_path=soundfont_path,
                data_root=data_root,
                device=device,
                test_examples=test_examples,
                synthesizer_factory=synthesizer_factory,
            )
            scored_test_examples = test_examples

    result = TuningResult(
        run_name=run_name,
        trials=tuple(trials),
        chosen=chosen,
        final=final,
        chosen_config=chosen_config,
        test_metrics=test_metrics,
        test_per_instrument=test_per_instrument,
        test_examples=scored_test_examples,
        artifacts_dir=artifacts,
        chosen_config_path=chosen_config_path,
        trials_path=artifacts / "trials.csv",
        report_json_path=artifacts / "tuning.json",
        report_markdown_path=artifacts / "tuning.md",
        test_report_path=test_report_path,
    )
    write_tuning_report(result, artifacts_dir=artifacts, baseline=baseline)

    return result


def _evaluate_test(
    final: TrialResult,
    config: TrainingConfig,
    *,
    artifacts_dir: Path,
    run_name: str,
    tracking_uri: str | Path,
    soundfont_path: str | Path | None,
    data_root: str | Path | None,
    device: str | None,
    test_examples: int,
    synthesizer_factory: Callable[[Instrument], Synthesizer] | None,
) -> tuple[dict[str, float], dict[str, float], Path]:
    """Score the frozen checkpoint on the test split once."""
    payload = torch.load(
        final.checkpoint, map_location="cpu", weights_only=True
    )
    frozen_config = TrainingConfig.from_dict(payload["config"])
    resolved_device = resolve_device(
        device or frozen_config.optimization.device
    )
    features = build_features(frozen_config.features)
    model = build_model(frozen_config.model, frozen_config.features)
    model.load_state_dict(payload["model_state_dict"])
    examples = load_examples(
        DataSpec(
            split="test",
            max_examples=test_examples,
            seed=frozen_config.validation.seed,
            num_workers=frozen_config.validation.num_workers,
        ),
        root=data_root,
    )
    factory = (
        synthesizer_factory
        if synthesizer_factory is not None
        else default_synthesizer_factory(frozen_config, soundfont_path)
    )
    evaluation = run_evaluation(
        model,
        features,
        resolved_device,
        examples,
        frozen_config,
        factory,
        batch_size=frozen_config.optimization.batch_size,
        num_workers=frozen_config.validation.num_workers,
    )
    json_path, _ = write_report(
        evaluation,
        frozen_config,
        split="test",
        checkpoint=final.checkpoint,
        device=str(resolved_device),
        artifacts_dir=artifacts_dir,
    )
    metrics = {
        name: _finite_score(value)
        for name, value in evaluation.metrics.items()
    }
    per_instrument = {
        instrument: _finite_score(grouped.get(PRIMARY_METRIC))
        for instrument, grouped in evaluation.grouped_metrics.items()
    }

    with start_run(
        EXPERIMENT,
        run_name=run_name,
        tracking_uri=tracking_uri,
        tags={
            "split": "test",
            "checkpoint": str(final.checkpoint),
            "device": str(resolved_device),
            **git_metadata(),
        },
    ):
        log_metrics(
            {
                f"eval/{PRIMARY_METRIC}": metrics.get(PRIMARY_METRIC, 0.0),
                **{
                    f"eval/{instrument}/F-measure_no_offset": score
                    for instrument, score in per_instrument.items()
                },
            }
        )
        log_artifact(json_path)

    return metrics, per_instrument, json_path


def write_tuning_report(
    result: TuningResult,
    *,
    artifacts_dir: str | Path,
    baseline: Mapping[str, Any] | None = None,
) -> tuple[Path, Path, Path]:
    """Write `tuning.json`, `tuning.md`, and `trials.csv`.

    Returns:
        The JSON, Markdown, and CSV paths.
    """
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    baseline = (
        PIANO_ONLY_BASELINE if baseline is None else dict(baseline)
    )
    git_info = git_metadata()
    metadata = {
        "git_commit": git_info["git.commit"],
        "git_dirty": git_info["git.dirty"],
        "seed": SEED,
        "metric_examples": METRIC_EXAMPLES,
        "test_examples": result.test_examples,
    }
    data = {
        "experiment": "logmel_cnn",
        "run_name": result.run_name,
        "primary_metric": PRIMARY_METRIC,
        "metadata": metadata,
        "search_space": search_space(),
        "baseline": baseline,
        "trials": [_trial_data(trial) for trial in result.trials],
        "chosen": _trial_data(result.chosen),
        "final": (
            _trial_data(result.final)
            if result.final is not None
            else None
        ),
        "test": {
            "overall": dict(result.test_metrics),
            "per_instrument": dict(result.test_per_instrument),
            "report": (
                str(result.test_report_path)
                if result.test_report_path is not None
                else None
            ),
        },
        "chosen_config": result.chosen_config.to_dict(),
    }

    json_path = artifacts / "tuning.json"
    write_json(data, json_path)

    csv_path = artifacts / "trials.csv"
    _write_trials_csv(csv_path, result)

    markdown_path = artifacts / "tuning.md"
    markdown_path.write_text(
        _markdown(result, baseline, metadata), encoding="utf-8"
    )

    return json_path, markdown_path, csv_path


def _trial_data(result: TrialResult) -> dict[str, Any]:
    parameters = result.trial.parameters

    return {
        "stage": result.trial.stage,
        "name": result.trial.name,
        "run_name": result.run_name,
        "artifacts_dir": str(result.artifacts_dir),
        "checkpoint": str(result.checkpoint),
        "best_epoch": result.best_epoch,
        "score": result.score,
        "per_instrument": dict(result.per_instrument),
        "parameters": {
            "class_weight_power": parameters.class_weight_power,
            "learning_rate": parameters.learning_rate,
            "min_learning_rate": parameters.min_learning_rate,
            "dropout": parameters.dropout,
            "weight_decay": parameters.weight_decay,
            "hop_length": parameters.hop_length,
            "n_mels": parameters.n_mels,
        },
    }


def _write_trials_csv(path: Path, result: TuningResult) -> None:
    instruments = [
        instrument.value
        for instrument in result.chosen_config.evaluation_instruments
    ]
    fieldnames = [
        "stage",
        "trial",
        "class_weight_power",
        "learning_rate",
        "min_learning_rate",
        "dropout",
        "weight_decay",
        "hop_length",
        "n_mels",
        "best_epoch",
        PRIMARY_METRIC,
        *instruments,
    ]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for trial in result.trials:
            parameters = trial.trial.parameters
            writer.writerow(
                {
                    "stage": trial.trial.stage,
                    "trial": trial.trial.name,
                    "class_weight_power": parameters.class_weight_power,
                    "learning_rate": parameters.learning_rate,
                    "min_learning_rate": parameters.min_learning_rate,
                    "dropout": parameters.dropout,
                    "weight_decay": parameters.weight_decay,
                    "hop_length": parameters.hop_length,
                    "n_mels": parameters.n_mels,
                    "best_epoch": trial.best_epoch,
                    PRIMARY_METRIC: trial.score,
                    **{
                        instrument: trial.per_instrument.get(instrument, "")
                        for instrument in instruments
                    },
                }
            )


def _markdown(
    result: TuningResult,
    baseline: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> str:
    instruments = [
        instrument.value
        for instrument in result.chosen_config.evaluation_instruments
    ]
    final = result.final
    test_score = result.test_metrics.get(PRIMARY_METRIC)
    test_scores = {
        name: result.test_per_instrument.get(name)
        for name in instruments
    }
    lines = [
        "# logmel_cnn hyperparameter tuning",
        "",
        "## Metadata",
        "",
        markdown_table(
            ("Field", "Value"),
            (
                ("Run", result.run_name),
                ("Primary metric", PRIMARY_METRIC),
                ("Seed", str(metadata["seed"])),
                ("Metric examples", str(metadata["metric_examples"])),
                ("Git commit", str(metadata["git_commit"])),
                ("Git dirty", str(metadata["git_dirty"])),
            ),
        ),
        "",
        "## Search space",
        "",
        markdown_table(
            ("Stage", "Values"),
            (
                (
                    "Stage 1",
                    "class_weight_power "
                    f"{list(CLASS_WEIGHT_POWERS)}, learning_rate "
                    f"{list(LEARNING_RATES)}; "
                    f"{STAGE1_TRAIN_EXAMPLES} train, "
                    f"{STAGE1_VALIDATION_EXAMPLES} validation, "
                    f"{STAGE1_EPOCHS} epochs",
                ),
                (
                    "Stage 2",
                    f"dropout {list(DROPOUTS)}, weight_decay "
                    f"{list(WEIGHT_DECAYS)}; "
                    f"{STAGE2_TRAIN_EXAMPLES} train, "
                    f"{STAGE2_VALIDATION_EXAMPLES} validation, "
                    f"{STAGE2_EPOCHS} epochs",
                ),
                (
                    "Representation",
                    f"hop_length {list(HOP_LENGTHS)}, n_mels "
                    f"{list(N_MELS)}",
                ),
                (
                    "Final",
                    f"{FINAL_TRAIN_EXAMPLES} train, "
                    f"{FINAL_VALIDATION_EXAMPLES} validation, "
                    f"{FINAL_EPOCHS} epochs",
                ),
                (
                    "Fixed",
                    f"channels, batch size, gradient clip, class "
                    f"weights, synthesis, evaluation instruments; "
                    f"metric_examples={METRIC_EXAMPLES}",
                ),
            ),
        ),
        "",
        "## Trials",
        "",
        markdown_table(
            (
                "Stage",
                "Trial",
                "Power",
                "LR",
                "Dropout",
                "WD",
                "Hop",
                "Mels",
                "Epoch",
                PRIMARY_METRIC,
                *instruments,
            ),
            tuple(
                (
                    trial.trial.stage,
                    trial.trial.name,
                    f"{trial.trial.parameters.class_weight_power:g}",
                    f"{trial.trial.parameters.learning_rate:g}",
                    f"{trial.trial.parameters.dropout:g}",
                    f"{trial.trial.parameters.weight_decay:g}",
                    str(trial.trial.parameters.hop_length),
                    str(trial.trial.parameters.n_mels),
                    str(trial.best_epoch),
                    f"{trial.score:.4f}",
                    *(
                        f"{trial.per_instrument.get(name, 0.0):.4f}"
                        for name in instruments
                    ),
                )
                for trial in result.trials
            ),
        ),
        "",
        "## Chosen configuration",
        "",
        markdown_table(
            ("Field", "Value"),
            (
                (
                    "class_weight_power",
                    f"{result.chosen.trial.parameters.class_weight_power:g}",
                ),
                (
                    "learning_rate",
                    f"{result.chosen.trial.parameters.learning_rate:g}",
                ),
                (
                    "min_learning_rate",
                    f"{result.chosen.trial.parameters.min_learning_rate:g}",
                ),
                (
                    "dropout",
                    f"{result.chosen.trial.parameters.dropout:g}",
                ),
                (
                    "weight_decay",
                    f"{result.chosen.trial.parameters.weight_decay:g}",
                ),
                (
                    "hop_length",
                    str(result.chosen.trial.parameters.hop_length),
                ),
                ("n_mels", str(result.chosen.trial.parameters.n_mels)),
            ),
        ),
        "",
        f"Written to `{result.chosen_config_path.name}`.",
        "",
        "## Baseline comparison",
        "",
        markdown_table(
            ("Run", "Epoch", PRIMARY_METRIC, *instruments),
            (
                (
                    str(baseline.get("name", "baseline")),
                    str(baseline.get("epoch", "")),
                    f"{float(baseline.get(PRIMARY_METRIC, 0.0)):.4f}",
                    *(
                        f"{float(baseline.get(name, 0.0)):.4f}"
                        for name in instruments
                    ),
                ),
                (
                    "tuned search",
                    str(result.chosen.best_epoch),
                    f"{result.chosen.score:.4f}",
                    *(
                        f"{result.chosen.per_instrument.get(name, 0.0):.4f}"
                        for name in instruments
                    ),
                ),
            ),
        ),
        "",
        "The baseline trained on piano only and used the old "
        "128-example metric pass. The tuned search row uses the same "
        "fixed 256-example validation subset as every trial. The final "
        "run below uses the larger 1,000-example validation set.",
        "",
        "## Final validation and test",
        "",
    ]

    if final is None:
        lines.append("The final run and test evaluation were skipped.")
        lines.append("")
    else:
        lines.extend(
            [
                markdown_table(
                    ("Split", "N", PRIMARY_METRIC, *instruments),
                    (
                        (
                            "validation",
                            str(
                                final.config.validation.max_examples
                            ),
                            f"{final.score:.4f}",
                            *(
                                f"{final.per_instrument.get(name, 0.0):.4f}"
                                for name in instruments
                            ),
                        ),
                        (
                            "test",
                            str(result.test_examples or 0),
                            (
                                f"{test_score:.4f}"
                                if test_score is not None
                                else ""
                            ),
                            *(
                                (
                                    f"{test_scores[name]:.4f}"
                                    if test_scores[name] is not None
                                    else ""
                                )
                                for name in instruments
                            ),
                        ),
                    ),
                ),
                "",
                "The test split is scored once, after the config is "
                "frozen.",
                "",
            ]
        )

    return "\n".join(lines)


def _selected_score(result: TuningResult) -> float:
    if result.final is not None:
        return result.final.score

    return result.chosen.score


def _selected_per_instrument(
    result: TuningResult,
) -> Mapping[str, float]:
    return (
        result.final.per_instrument
        if result.final is not None
        else result.chosen.per_instrument
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=_CONFIG_PATH,
        help="base multi-instrument training configuration JSON",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="base MLflow run name; defaults to a timestamped name",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="output root; defaults to artifacts/<run name>",
    )
    parser.add_argument(
        "--soundfont",
        type=Path,
        default=None,
        help="SoundFont path; defaults to $SCRIBR_SOUNDFONT",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="dataset root; defaults to $SCRIBR_DATA_ROOT",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="torch device; defaults to the configured device",
    )
    parser.add_argument(
        "--tracking-uri",
        default=DEFAULT_TRACKING_URI,
        help="MLflow tracking URI or SQLite database path",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="stage-1 trials promoted to stage 2; defaults to 3",
    )
    parser.add_argument(
        "--test-examples",
        type=int,
        default=512,
        help="test melodies to score once; defaults to 512",
    )
    parser.add_argument(
        "--skip-final",
        action="store_true",
        help="stop after the search and write the chosen config",
    )
    parser.add_argument(
        "--skip-representation",
        action="store_true",
        help=(
            "skip the representation ablation and train the final model "
            "from the completed search trials"
        ),
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="do not score the test split after the final run",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "reuse completed trials in --artifacts-dir; an interrupted "
            "trial starts over"
        ),
    )
    args = parser.parse_args()

    config = TrainingConfig.load(args.config)
    run_name = args.run_name or (
        f"logmel-cnn-tuning-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    )
    artifacts_dir = args.artifacts_dir or _ARTIFACTS_DIR / run_name

    result = run_tuning(
        config,
        artifacts_dir=artifacts_dir,
        run_name=run_name,
        top_k=args.top_k,
        tracking_uri=args.tracking_uri,
        soundfont_path=args.soundfont,
        data_root=args.data_root,
        device=args.device,
        test_examples=args.test_examples,
        run_final=not args.skip_final,
        evaluate_test=not args.skip_test,
        run_representation=not args.skip_representation,
        resume=args.resume,
    )
    parameters = result.chosen.trial.parameters

    with start_run(
        EXPERIMENT,
        run_name=f"{run_name}-summary",
        tracking_uri=args.tracking_uri,
        tags={
            "tuning": "logmel-cnn",
            "chosen": result.chosen.trial.name,
            "search_space": str(search_space()),
            **git_metadata(),
        },
    ):
        log_params(
            {
                **flatten_config(result.chosen_config.to_dict()),
                "tuning.top_k": args.top_k,
            }
        )
        metrics = {
            f"tuning/validation/{PRIMARY_METRIC}": _selected_score(result),
            **{
                f"tuning/validation/{instrument}/F-measure_no_offset": score
                for instrument, score in _selected_per_instrument(
                    result
                ).items()
            },
        }

        if result.test_metrics:
            metrics.update(
                {
                    f"tuning/test/{PRIMARY_METRIC}": result.test_metrics.get(
                        PRIMARY_METRIC, 0.0
                    ),
                    **{
                        f"tuning/test/{instrument}/F-measure_no_offset": score
                        for instrument, score in (
                            result.test_per_instrument.items()
                        )
                    },
                }
            )

        log_metrics(metrics)

        for path in (
            result.report_json_path,
            result.report_markdown_path,
            result.trials_path,
            result.chosen_config_path,
        ):
            log_artifact(path)

        if result.test_report_path is not None:
            log_artifact(result.test_report_path)

    print(f"Chosen: {result.chosen.trial.name}")
    print(f"Chosen parameters: {parameters}")
    print(f"Wrote {result.chosen_config_path}")
    print(f"Wrote {result.trials_path}")
    print(f"Wrote {result.report_json_path}")
    print(f"Wrote {result.report_markdown_path}")

    if result.final is not None:
        print(
            f"Final validation {PRIMARY_METRIC}: "
            f"{result.final.score:.4f}"
        )

    if result.test_metrics:
        print(
            f"Frozen test {PRIMARY_METRIC}: "
            f"{result.test_metrics.get(PRIMARY_METRIC, 0.0):.4f}"
        )
        print(f"Wrote {result.test_report_path}")


if __name__ == "__main__":
    main()
