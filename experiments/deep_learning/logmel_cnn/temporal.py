"""Compare convolutional and bidirectional log-mel sequence modeling.

The `none` arm reproduces the configured convolutional baseline. The
`bigru` arm adds a one-layer bidirectional GRU over the 64-step features
while preserving the data, optimization, output encoding, and checkpoint
selection. Reports compare onset, offset, and joint offset-aware F-measures
at each arm's selected checkpoint, plus their per-epoch histories.

```bash
uv run python -m experiments.deep_learning.logmel_cnn.temporal
```
"""

import argparse
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.common.json import write_json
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
    load_examples,
    subset_fingerprint,
)
from experiments.deep_learning.common.spec import TrainingConfig
from experiments.deep_learning.common.training import (
    EXPERIMENT,
    TrainingResult,
    train,
)
from scribr.deep_learning.logmel_cnn import DEFAULT_TEMPORAL_HIDDEN_SIZE
from scribr.representation import MelodyExample
from scribr.synthesis import Instrument, Synthesizer

from .pipeline import build_features, build_model

_DIR = Path(__file__).resolve().parent
_CONFIG_PATH = _DIR / "config.json"
_ARTIFACTS_DIR = _DIR / "artifacts"

SELECTION_METRIC = "F-measure_no_offset"
ONSET_METRIC = "Onset_F-measure"
OFFSET_METRIC = "Offset_F-measure"
JOINT_METRIC = "F-measure"
REPORTED_METRICS = (
    SELECTION_METRIC,
    ONSET_METRIC,
    OFFSET_METRIC,
    JOINT_METRIC,
)
TEMPORAL_CONTEXTS = ("none", "bigru")


@dataclass(frozen=True, slots=True)
class ScoreValues:
    """Transcription scores from one metric epoch."""

    no_offset: float
    onset: float | None
    offset: float | None
    joint: float | None


@dataclass(frozen=True, slots=True)
class EpochScores:
    """Scores associated with one training epoch."""

    epoch: int
    scores: ScoreValues


@dataclass(frozen=True, slots=True)
class TemporalArmResult:
    """Selected-checkpoint scores and provenance for one temporal context."""

    context: str
    run_name: str
    artifacts_dir: Path
    selected_epoch: int
    selected: ScoreValues
    epoch_scores: tuple[EpochScores, ...]
    subset_sha256: str
    validation_sha256: str


@dataclass(frozen=True, slots=True)
class TemporalComparisonResult:
    """Paired temporal-context arms and their metric deltas."""

    run_name: str
    metric: str
    arms: tuple[TemporalArmResult, ...]

    def delta(self, metric: str) -> float | None:
        """Return the BiGRU-minus-baseline delta for `metric`."""
        baseline, bigru = self.arms
        baseline_score = _metric_value(baseline.selected, metric)
        bigru_score = _metric_value(bigru.selected, metric)
        if baseline_score is None or bigru_score is None:
            return None

        return bigru_score - baseline_score


def run_temporal_comparison(
    config: TrainingConfig,
    *,
    artifacts_dir: str | Path,
    run_name: str,
    tracking_uri: str | Path = DEFAULT_TRACKING_URI,
    soundfont_path: str | Path | None = None,
    data_root: str | Path | None = None,
    device: str | None = None,
    synthesizer_factory: Callable[[Instrument], Synthesizer] | None = None,
) -> TemporalComparisonResult:
    """Train baseline and BiGRU arms on identical fixed subsets."""
    train_examples = load_examples(config.dataset, root=data_root)
    validation_examples = load_examples(config.validation, root=data_root)
    artifacts = Path(artifacts_dir)
    results = tuple(
        _train_arm(
            context,
            config,
            train_examples=train_examples,
            validation_examples=validation_examples,
            artifacts_dir=artifacts / context,
            run_name=f"{run_name}-{context}",
            tracking_uri=tracking_uri,
            soundfont_path=soundfont_path,
            data_root=data_root,
            device=device,
            synthesizer_factory=synthesizer_factory,
        )
        for context in TEMPORAL_CONTEXTS
    )

    return TemporalComparisonResult(
        run_name=run_name,
        metric=_metric_label(config),
        arms=results,
    )


def write_temporal_report(
    result: TemporalComparisonResult,
    *,
    artifacts_dir: str | Path,
    config: TrainingConfig,
) -> tuple[Path, Path]:
    """Write `temporal.json` and `temporal.md`."""
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    git_info = git_metadata()
    metadata = {
        "split": config.validation.split,
        "dataset_seed": config.dataset.seed,
        "optimization_seed": config.optimization.seed,
        "validation_seed": config.validation.seed,
        "epochs": config.optimization.epochs,
        "early_stopping_patience": config.optimization.early_stopping_patience,
        "train_examples": config.dataset.max_examples,
        "validation_examples": config.validation.max_examples,
        "metric_examples": min(
            config.optimization.metric_examples,
            config.validation.max_examples,
        ),
        "temporal_hidden_size": config.model.get(
            "temporal_hidden_size", DEFAULT_TEMPORAL_HIDDEN_SIZE
        ),
        "validation_sha256": result.arms[0].validation_sha256,
        "git_commit": git_info["git.commit"],
        "git_dirty": git_info["git.dirty"],
    }
    data = {
        "experiment": "logmel_cnn",
        "comparison": "temporal-context",
        "run_name": result.run_name,
        "checkpoint_metric": result.metric,
        "metadata": metadata,
        "arms": [_arm_data(arm) for arm in result.arms],
        "bigru_minus_none": {
            metric: result.delta(metric) for metric in REPORTED_METRICS
        },
    }
    json_path = artifacts / "temporal.json"
    write_json(data, json_path)
    markdown_path = artifacts / "temporal.md"
    markdown_path.write_text(
        _markdown(result, metadata),
        encoding="utf-8",
    )

    return json_path, markdown_path


def _train_arm(
    context: str,
    config: TrainingConfig,
    *,
    train_examples: Sequence[MelodyExample],
    validation_examples: Sequence[MelodyExample],
    artifacts_dir: Path,
    run_name: str,
    tracking_uri: str | Path,
    soundfont_path: str | Path | None,
    data_root: str | Path | None,
    device: str | None,
    synthesizer_factory: Callable[[Instrument], Synthesizer] | None,
) -> TemporalArmResult:
    arm_config = replace(
        config,
        model={**config.model, "temporal_context": context},
    )
    training = train(
        arm_config,
        build_features=build_features,
        build_model=build_model,
        artifacts_dir=artifacts_dir,
        run_name=run_name,
        tracking_uri=tracking_uri,
        soundfont_path=soundfont_path,
        data_root=data_root,
        train_examples=train_examples,
        validation_examples=validation_examples,
        device=device,
        synthesizer_factory=synthesizer_factory,
    )
    epoch_scores = _epoch_scores(training, arm_config)
    selected = max(
        epoch_scores,
        key=lambda scores: scores.scores.no_offset,
    )

    return TemporalArmResult(
        context=context,
        run_name=training.run_name,
        artifacts_dir=training.artifacts_dir,
        selected_epoch=selected.epoch,
        selected=selected.scores,
        epoch_scores=epoch_scores,
        subset_sha256=subset_fingerprint(train_examples),
        validation_sha256=subset_fingerprint(validation_examples),
    )


def _epoch_scores(
    result: TrainingResult,
    config: TrainingConfig,
) -> tuple[EpochScores, ...]:
    primary = config.optimization.primary_instrument
    scores: list[EpochScores] = []

    for record in result.history:
        metrics = (
            record.get("metrics", {})
            if primary is None
            else record.get("per_instrument", {}).get(primary, {})
        )
        no_offset = _finite_score(metrics, SELECTION_METRIC)
        if no_offset is None:
            continue

        scores.append(
            EpochScores(
                epoch=int(record["epoch"]),
                scores=ScoreValues(
                    no_offset=no_offset,
                    onset=_finite_score(metrics, ONSET_METRIC),
                    offset=_finite_score(metrics, OFFSET_METRIC),
                    joint=_finite_score(metrics, JOINT_METRIC),
                ),
            )
        )

    if not scores:
        raise ValueError("training history has no finite no-offset scores")

    return tuple(scores)


def _finite_score(
    metrics: Mapping[str, Any],
    name: str,
) -> float | None:
    value = metrics.get(name)
    if value is None:
        return None

    score = float(value)
    return score if math.isfinite(score) else None


def _metric_label(config: TrainingConfig) -> str:
    primary = config.optimization.primary_instrument
    return f"{primary}/{SELECTION_METRIC}" if primary else SELECTION_METRIC


def _metric_value(scores: ScoreValues, metric: str) -> float | None:
    values = {
        SELECTION_METRIC: scores.no_offset,
        ONSET_METRIC: scores.onset,
        OFFSET_METRIC: scores.offset,
        JOINT_METRIC: scores.joint,
    }
    if metric not in values:
        raise ValueError(f"unknown temporal-comparison metric {metric!r}")

    return values[metric]


def _arm_data(result: TemporalArmResult) -> dict[str, Any]:
    return {
        "context": result.context,
        "run_name": result.run_name,
        "artifacts_dir": str(result.artifacts_dir),
        "selected_epoch": result.selected_epoch,
        **{
            metric: _metric_value(result.selected, metric)
            for metric in REPORTED_METRICS
        },
        "epoch_scores": [
            {
                "epoch": scores.epoch,
                **{
                    metric: _metric_value(scores.scores, metric)
                    for metric in REPORTED_METRICS
                },
            }
            for scores in result.epoch_scores
        ],
        "subset_sha256": result.subset_sha256,
        "validation_sha256": result.validation_sha256,
    }


def _markdown(
    result: TemporalComparisonResult,
    metadata: Mapping[str, Any],
) -> str:
    return "\n".join(
        [
            "# logmel_cnn temporal-context comparison",
            "",
            "## Fixed protocol",
            "",
            markdown_table(
                ("Field", "Value"),
                (
                    ("Run", result.run_name),
                    ("Checkpoint metric", result.metric),
                    ("Split", str(metadata["split"])),
                    ("Dataset seed", str(metadata["dataset_seed"])),
                    ("Optimization seed", str(metadata["optimization_seed"])),
                    ("Epochs", str(metadata["epochs"])),
                    (
                        "Early-stopping patience",
                        str(metadata["early_stopping_patience"]),
                    ),
                    ("Train examples", str(metadata["train_examples"])),
                    (
                        "Validation examples",
                        str(metadata["validation_examples"]),
                    ),
                    ("Metric examples", str(metadata["metric_examples"])),
                    ("Validation seed", str(metadata["validation_seed"])),
                    (
                        "GRU hidden size per direction",
                        str(metadata["temporal_hidden_size"]),
                    ),
                    (
                        "Validation SHA-256",
                        str(metadata["validation_sha256"]),
                    ),
                ),
            ),
            "",
            (
                "The `none` arm retains the short temporal convolution and "
                "per-step argmax baseline. The `bigru` arm adds a one-layer "
                "bidirectional GRU over the 64-step features. Both arms "
                "share exact subsets, seeds, schedule, output encoding, and "
                "checkpoint selection."
            ),
            "",
            "## Selected-checkpoint results",
            "",
            markdown_table(
                ("Context", "Selected epoch", *REPORTED_METRICS),
                tuple(
                    (
                        arm.context,
                        str(arm.selected_epoch),
                        *(
                            _format_score(_metric_value(arm.selected, metric))
                            for metric in REPORTED_METRICS
                        ),
                    )
                    for arm in result.arms
                ),
            ),
            "",
            (
                "`Onset_F-measure` scores onset timing, "
                "`Offset_F-measure` scores offset timing, and `F-measure` "
                "is the joint pitch/onset/offset-aware note metric."
            ),
            "",
            "## BiGRU minus baseline",
            "",
            markdown_table(
                ("Metric", "Delta"),
                tuple(
                    (metric, _format_delta(result.delta(metric)))
                    for metric in REPORTED_METRICS
                ),
            ),
            "",
            (
                "Scores are paired at each arm's selected checkpoint epoch; "
                "the two arms can select different epochs."
            ),
            "",
            "## Per-epoch scores",
            "",
            _score_table(result),
            "",
            "## Subset fingerprints",
            "",
            markdown_table(
                ("Context", "Training SHA-256", "Validation SHA-256"),
                tuple(
                    (
                        arm.context,
                        arm.subset_sha256,
                        arm.validation_sha256,
                    )
                    for arm in result.arms
                ),
            ),
            "",
        ]
    )


def _score_table(result: TemporalComparisonResult) -> str:
    by_context = {
        arm.context: {
            scores.epoch: scores.scores for scores in arm.epoch_scores
        }
        for arm in result.arms
    }
    epochs = sorted(
        {
            epoch
            for scores in by_context.values()
            for epoch in scores
        }
    )
    rows: list[tuple[str, ...]] = []

    for epoch in epochs:
        row = [str(epoch)]
        for metric in REPORTED_METRICS:
            for context in TEMPORAL_CONTEXTS:
                scores = by_context[context].get(epoch)
                row.append(
                    _format_score(_metric_value(scores, metric))
                    if scores is not None
                    else ""
                )
        rows.append(tuple(row))

    return markdown_table(
        (
            "Epoch",
            *(
                f"{context} {metric}"
                for metric in REPORTED_METRICS
                for context in TEMPORAL_CONTEXTS
            ),
        ),
        rows,
    )


def _format_score(score: float | None) -> str:
    return f"{score:.4f}" if score is not None else "n/a"


def _format_delta(score: float | None) -> str:
    return f"{score:+.4f}" if score is not None else "n/a"


def main(argv: Sequence[str] | None = None) -> None:
    """Run and track the temporal-context comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=_CONFIG_PATH)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--soundfont", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--train-examples", type=int, default=None)
    parser.add_argument("--validation-examples", type=int, default=None)
    args = parser.parse_args(argv)

    config = TrainingConfig.load(args.config)
    if args.epochs is not None:
        config = replace(
            config,
            optimization=replace(config.optimization, epochs=args.epochs),
        )
    if args.train_examples is not None:
        config = replace(
            config,
            dataset=replace(
                config.dataset,
                max_examples=args.train_examples,
            ),
        )
    if args.validation_examples is not None:
        config = replace(
            config,
            validation=replace(
                config.validation,
                max_examples=args.validation_examples,
            ),
        )

    run_name = args.run_name or (
        f"logmel-temporal-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    )
    artifacts_dir = args.artifacts_dir or _ARTIFACTS_DIR / run_name
    result = run_temporal_comparison(
        config,
        artifacts_dir=artifacts_dir,
        run_name=run_name,
        tracking_uri=args.tracking_uri,
        soundfont_path=args.soundfont,
        data_root=args.data_root,
        device=args.device,
    )
    json_path, markdown_path = write_temporal_report(
        result,
        artifacts_dir=artifacts_dir,
        config=config,
    )
    summary_metrics = {
        f"{arm.context}/selected_{metric}": score
        for arm in result.arms
        for metric in REPORTED_METRICS
        if (score := _metric_value(arm.selected, metric)) is not None
    }
    summary_metrics.update(
        {
            f"bigru_minus_none_{metric}": delta
            for metric in REPORTED_METRICS
            if (delta := result.delta(metric)) is not None
        }
    )

    with start_run(
        EXPERIMENT,
        run_name=f"{run_name}-summary",
        tracking_uri=args.tracking_uri,
        tags={
            "comparison": "temporal-context",
            "metric": result.metric,
            "validation.subset_sha256": result.arms[0].validation_sha256,
            **git_metadata(),
        },
    ):
        log_params(
            {
                "epochs": config.optimization.epochs,
                "dataset.max_examples": config.dataset.max_examples,
                "validation.max_examples": config.validation.max_examples,
                "validation.seed": config.validation.seed,
                "model.temporal_hidden_size": config.model.get(
                    "temporal_hidden_size", DEFAULT_TEMPORAL_HIDDEN_SIZE
                ),
                **{
                    f"{arm.context}.subset_sha256": arm.subset_sha256
                    for arm in result.arms
                },
            }
        )
        log_metrics(summary_metrics)
        log_artifact(json_path)
        log_artifact(markdown_path)

    for arm in result.arms:
        scores = ", ".join(
            f"{metric}={_format_score(_metric_value(arm.selected, metric))}"
            for metric in REPORTED_METRICS
        )
        print(f"{arm.context}: {scores} (epoch {arm.selected_epoch})")
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")


if __name__ == "__main__":
    main()
