"""Compare joint and factorized log-mel pitch-sequence outputs.

The `joint` arm reproduces the configured 90-class baseline. The
`factorized` arm separates 88-class pitch identity from three-class note
state while preserving the trunk, data, optimization, and checkpoint
selection. Both arms use the exact same training and validation records.
Reports show `F-measure_no_offset` and offset-aware `F-measure` at each
arm's selected checkpoint epoch, plus their per-epoch histories.

```bash
uv run python -m experiments.deep_learning.logmel_cnn.factorization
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
from scribr.representation import MelodyExample
from scribr.synthesis import Instrument, Synthesizer

from .pipeline import build_features, build_model

_DIR = Path(__file__).resolve().parent
_CONFIG_PATH = _DIR / "config.json"
_ARTIFACTS_DIR = _DIR / "artifacts"

NO_OFFSET_METRIC = "F-measure_no_offset"
OFFSET_METRIC = "F-measure"
OUTPUT_ENCODINGS = ("joint", "factorized")


@dataclass(frozen=True, slots=True)
class EpochScores:
    """Paired transcription scores from one metric epoch."""

    epoch: int
    no_offset: float
    offset_aware: float | None


@dataclass(frozen=True, slots=True)
class FactorizationArmResult:
    """Selected-checkpoint scores and provenance for one output encoding."""

    encoding: str
    run_name: str
    artifacts_dir: Path
    selected_epoch: int
    no_offset: float
    offset_aware: float | None
    epoch_scores: tuple[EpochScores, ...]
    subset_sha256: str
    validation_sha256: str


@dataclass(frozen=True, slots=True)
class FactorizationComparisonResult:
    """Paired output-encoding arms and factorized-minus-joint deltas."""

    run_name: str
    metric: str
    arms: tuple[FactorizationArmResult, ...]

    @property
    def no_offset_delta(self) -> float:
        """Return the factorized minus joint no-offset score."""
        joint, factorized = self.arms
        return factorized.no_offset - joint.no_offset

    @property
    def offset_aware_delta(self) -> float | None:
        """Return the offset-aware delta when both scores are finite."""
        joint, factorized = self.arms
        if joint.offset_aware is None or factorized.offset_aware is None:
            return None

        return factorized.offset_aware - joint.offset_aware


def run_factorization_comparison(
    config: TrainingConfig,
    *,
    artifacts_dir: str | Path,
    run_name: str,
    tracking_uri: str | Path = DEFAULT_TRACKING_URI,
    soundfont_path: str | Path | None = None,
    data_root: str | Path | None = None,
    device: str | None = None,
    synthesizer_factory: Callable[[Instrument], Synthesizer] | None = None,
) -> FactorizationComparisonResult:
    """Train joint and factorized arms on identical fixed subsets."""
    train_examples = load_examples(config.dataset, root=data_root)
    validation_examples = load_examples(config.validation, root=data_root)
    artifacts = Path(artifacts_dir)
    results = tuple(
        _train_arm(
            encoding,
            config,
            train_examples=train_examples,
            validation_examples=validation_examples,
            artifacts_dir=artifacts / encoding,
            run_name=f"{run_name}-{encoding}",
            tracking_uri=tracking_uri,
            soundfont_path=soundfont_path,
            data_root=data_root,
            device=device,
            synthesizer_factory=synthesizer_factory,
        )
        for encoding in OUTPUT_ENCODINGS
    )

    return FactorizationComparisonResult(
        run_name=run_name,
        metric=_metric_label(config, NO_OFFSET_METRIC),
        arms=results,
    )


def write_factorization_report(
    result: FactorizationComparisonResult,
    *,
    artifacts_dir: str | Path,
    config: TrainingConfig,
) -> tuple[Path, Path]:
    """Write `factorization.json` and `factorization.md`."""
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
        "validation_sha256": result.arms[0].validation_sha256,
        "git_commit": git_info["git.commit"],
        "git_dirty": git_info["git.dirty"],
    }
    data = {
        "experiment": "logmel_cnn",
        "comparison": "output-factorization",
        "run_name": result.run_name,
        "checkpoint_metric": result.metric,
        "metadata": metadata,
        "arms": [_arm_data(arm) for arm in result.arms],
        "factorized_minus_joint": {
            NO_OFFSET_METRIC: result.no_offset_delta,
            OFFSET_METRIC: result.offset_aware_delta,
        },
    }
    json_path = artifacts / "factorization.json"
    write_json(data, json_path)
    markdown_path = artifacts / "factorization.md"
    markdown_path.write_text(
        _markdown(result, metadata),
        encoding="utf-8",
    )

    return json_path, markdown_path


def _train_arm(
    encoding: str,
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
) -> FactorizationArmResult:
    arm_config = replace(
        config,
        model={**config.model, "output_encoding": encoding},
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
    selected = max(epoch_scores, key=lambda scores: scores.no_offset)

    return FactorizationArmResult(
        encoding=encoding,
        run_name=training.run_name,
        artifacts_dir=training.artifacts_dir,
        selected_epoch=selected.epoch,
        no_offset=selected.no_offset,
        offset_aware=selected.offset_aware,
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
        no_offset = _finite_score(metrics, NO_OFFSET_METRIC)
        if no_offset is None:
            continue

        scores.append(
            EpochScores(
                epoch=int(record["epoch"]),
                no_offset=no_offset,
                offset_aware=_finite_score(metrics, OFFSET_METRIC),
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


def _metric_label(config: TrainingConfig, metric: str) -> str:
    primary = config.optimization.primary_instrument
    return f"{primary}/{metric}" if primary else metric


def _arm_data(result: FactorizationArmResult) -> dict[str, Any]:
    return {
        "encoding": result.encoding,
        "run_name": result.run_name,
        "artifacts_dir": str(result.artifacts_dir),
        "selected_epoch": result.selected_epoch,
        NO_OFFSET_METRIC: result.no_offset,
        OFFSET_METRIC: result.offset_aware,
        "epoch_scores": [
            {
                "epoch": scores.epoch,
                NO_OFFSET_METRIC: scores.no_offset,
                OFFSET_METRIC: scores.offset_aware,
            }
            for scores in result.epoch_scores
        ],
        "subset_sha256": result.subset_sha256,
        "validation_sha256": result.validation_sha256,
    }


def _markdown(
    result: FactorizationComparisonResult,
    metadata: Mapping[str, Any],
) -> str:
    offset_delta = result.offset_aware_delta
    return "\n".join(
        [
            "# logmel_cnn output-factorization comparison",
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
                        "Validation SHA-256",
                        str(metadata["validation_sha256"]),
                    ),
                ),
            ),
            "",
            (
                "The `joint` arm uses the 90-class baseline. The "
                "`factorized` arm uses an 88-class pitch head and a "
                "three-class note-state head. Both arms share exact "
                "subsets, seeds, schedule, and checkpoint selection."
            ),
            "",
            "## Selected-checkpoint results",
            "",
            markdown_table(
                (
                    "Encoding",
                    "Selected epoch",
                    NO_OFFSET_METRIC,
                    OFFSET_METRIC,
                ),
                tuple(
                    (
                        arm.encoding,
                        str(arm.selected_epoch),
                        f"{arm.no_offset:.4f}",
                        _format_score(arm.offset_aware),
                    )
                    for arm in result.arms
                ),
            ),
            "",
            (
                f"Factorized minus joint `{NO_OFFSET_METRIC}`: "
                f"{result.no_offset_delta:+.4f}."
            ),
            "",
            (
                f"Factorized minus joint `{OFFSET_METRIC}`: "
                f"{_format_delta(offset_delta)}."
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
                ("Encoding", "Training SHA-256", "Validation SHA-256"),
                tuple(
                    (
                        arm.encoding,
                        arm.subset_sha256,
                        arm.validation_sha256,
                    )
                    for arm in result.arms
                ),
            ),
            "",
        ]
    )


def _score_table(result: FactorizationComparisonResult) -> str:
    by_encoding = {
        arm.encoding: {scores.epoch: scores for scores in arm.epoch_scores}
        for arm in result.arms
    }
    epochs = sorted(
        {
            epoch
            for scores in by_encoding.values()
            for epoch in scores
        }
    )
    rows: list[tuple[str, ...]] = []

    for epoch in epochs:
        row = [str(epoch)]
        for encoding in OUTPUT_ENCODINGS:
            scores = by_encoding[encoding].get(epoch)
            row.append(
                f"{scores.no_offset:.4f}" if scores is not None else ""
            )
        for encoding in OUTPUT_ENCODINGS:
            scores = by_encoding[encoding].get(epoch)
            row.append(
                _format_score(scores.offset_aware)
                if scores is not None
                else ""
            )
        rows.append(tuple(row))

    return markdown_table(
        (
            "Epoch",
            f"joint {NO_OFFSET_METRIC}",
            f"factorized {NO_OFFSET_METRIC}",
            f"joint {OFFSET_METRIC}",
            f"factorized {OFFSET_METRIC}",
        ),
        rows,
    )


def _format_score(score: float | None) -> str:
    return f"{score:.4f}" if score is not None else "n/a"


def _format_delta(score: float | None) -> str:
    return f"{score:+.4f}" if score is not None else "n/a"


def main(argv: Sequence[str] | None = None) -> None:
    """Run and track the output-factorization comparison."""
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
        f"logmel-factorization-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    )
    artifacts_dir = args.artifacts_dir or _ARTIFACTS_DIR / run_name
    result = run_factorization_comparison(
        config,
        artifacts_dir=artifacts_dir,
        run_name=run_name,
        tracking_uri=args.tracking_uri,
        soundfont_path=args.soundfont,
        data_root=args.data_root,
        device=args.device,
    )
    json_path, markdown_path = write_factorization_report(
        result,
        artifacts_dir=artifacts_dir,
        config=config,
    )
    summary_metrics = {
        f"{arm.encoding}/selected_{NO_OFFSET_METRIC}": arm.no_offset
        for arm in result.arms
    }
    summary_metrics.update(
        {
            f"{arm.encoding}/selected_{OFFSET_METRIC}": arm.offset_aware
            for arm in result.arms
            if arm.offset_aware is not None
        }
    )
    summary_metrics["factorized_minus_joint_" + NO_OFFSET_METRIC] = (
        result.no_offset_delta
    )
    if result.offset_aware_delta is not None:
        summary_metrics["factorized_minus_joint_" + OFFSET_METRIC] = (
            result.offset_aware_delta
        )

    with start_run(
        EXPERIMENT,
        run_name=f"{run_name}-summary",
        tracking_uri=args.tracking_uri,
        tags={
            "comparison": "output-factorization",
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
                **{
                    f"{arm.encoding}.subset_sha256": arm.subset_sha256
                    for arm in result.arms
                },
            }
        )
        log_metrics(summary_metrics)
        log_artifact(json_path)
        log_artifact(markdown_path)

    for arm in result.arms:
        print(
            f"{arm.encoding}: {arm.no_offset:.4f} {NO_OFFSET_METRIC}, "
            f"{_format_score(arm.offset_aware)} {OFFSET_METRIC} "
            f"(epoch {arm.selected_epoch})"
        )
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")


if __name__ == "__main__":
    main()
