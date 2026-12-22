"""Compare log-mel data scale and epochs at a fixed example-view budget.

The default arms train on 10,000 melodies for 100 epochs and 100,000
melodies for 10 epochs. The smaller draw is an exact prefix of the larger
one, and both arms share validation records, seeds, sampling bounds, model,
and optimizer settings. Early stopping is disabled so both arms receive the
full budget. If the larger-data arm wins, an optional follow-up multiplies
its data and epoch count by `--scale-factor` (two by default).

```bash
uv run python -m experiments.deep_learning.logmel_cnn.scale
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
    extend_indexed_subset,
    load_examples,
    load_indexed_examples,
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

PRIMARY_METRIC = "F-measure_no_offset"
DEFAULT_SMALL_EXAMPLES = 10_000
DEFAULT_LARGE_EXAMPLES = 100_000
DEFAULT_EXAMPLE_VIEWS = 1_000_000
DEFAULT_SCALE_FACTOR = 2


@dataclass(frozen=True, slots=True)
class ScaleArm:
    """Data and epoch budget for one comparison arm.

    Attributes:
        name: Short arm name used in runs and reports.
        train_examples: Number of training melodies.
        epochs: Planned training epochs.
    """

    name: str
    train_examples: int
    epochs: int

    @property
    def example_views(self) -> int:
        """Return planned training example views."""
        return self.train_examples * self.epochs


@dataclass(frozen=True, slots=True)
class ScaleArmResult:
    """Validation score, compute, and provenance for one arm.

    Attributes:
        arm: Data and epoch budget.
        run_name: MLflow run name.
        artifacts_dir: Directory holding checkpoints and history.
        best_epoch: Epoch with the best primary score.
        best_score: Best primary score.
        planned_steps: Optimizer steps in the full budget.
        steps: Optimizer steps completed.
        epoch_scores: `(epoch, score)` pairs for metric epochs.
        subset_sha256: Training subset fingerprint.
        validation_sha256: Validation subset fingerprint.
    """

    arm: ScaleArm
    run_name: str
    artifacts_dir: Path
    best_epoch: int
    best_score: float
    planned_steps: int
    steps: int
    epoch_scores: tuple[tuple[int, float], ...]
    subset_sha256: str
    validation_sha256: str


@dataclass(frozen=True, slots=True)
class ScaleComparisonResult:
    """Initial comparison and any conditional scale-up run.

    Attributes:
        run_name: Base name shared by arm runs.
        metric: Primary validation metric label.
        arms: Initial small and large results.
        winner: `small`, `large`, or `tie`.
        scale_factor: Follow-up multiplier, or `None` when disabled.
        scaled: Conditional follow-up result, if it ran.
    """

    run_name: str
    metric: str
    arms: tuple[ScaleArmResult, ...]
    winner: str
    scale_factor: int | None
    scaled: ScaleArmResult | None

    @property
    def all_arms(self) -> tuple[ScaleArmResult, ...]:
        """Return initial arms followed by the scale-up arm when present."""
        return self.arms + (
            (self.scaled,) if self.scaled is not None else ()
        )


def comparison_arms(
    *,
    small_examples: int = DEFAULT_SMALL_EXAMPLES,
    large_examples: int = DEFAULT_LARGE_EXAMPLES,
    example_views: int = DEFAULT_EXAMPLE_VIEWS,
) -> tuple[ScaleArm, ScaleArm]:
    """Derive two arms with the same integer example-view budget."""
    if not 0 < small_examples < large_examples:
        raise ValueError(
            "small_examples must be positive and below large_examples"
        )
    if example_views <= 0:
        raise ValueError("example_views must be positive")
    if example_views % small_examples or example_views % large_examples:
        raise ValueError(
            "example_views must be divisible by both subset sizes"
        )

    return (
        ScaleArm("small", small_examples, example_views // small_examples),
        ScaleArm("large", large_examples, example_views // large_examples),
    )


def run_scale_comparison(
    config: TrainingConfig,
    *,
    artifacts_dir: str | Path,
    run_name: str,
    tracking_uri: str | Path = DEFAULT_TRACKING_URI,
    soundfont_path: str | Path | None = None,
    data_root: str | Path | None = None,
    device: str | None = None,
    small_examples: int = DEFAULT_SMALL_EXAMPLES,
    large_examples: int = DEFAULT_LARGE_EXAMPLES,
    example_views: int = DEFAULT_EXAMPLE_VIEWS,
    scale_factor: int | None = DEFAULT_SCALE_FACTOR,
    synthesizer_factory: Callable[[Instrument], Synthesizer] | None = None,
) -> ScaleComparisonResult:
    """Train the fixed-budget arms and conditionally scale the winner.

    The initial small subset uses the existing `load_examples` draw. Each
    larger subset extends the previous one without replacing its records.
    Validation is loaded once and injected into every arm. A scale-up runs
    only when `large` scores strictly above `small`; `scale_factor=None`
    disables it.
    """
    arms = comparison_arms(
        small_examples=small_examples,
        large_examples=large_examples,
        example_views=example_views,
    )
    if scale_factor is not None and scale_factor < 2:
        raise ValueError("scale_factor must be at least 2 or None")

    small_subset = load_indexed_examples(
        replace(config.dataset, max_examples=small_examples),
        root=data_root,
    )
    large_subset = extend_indexed_subset(
        small_subset, large_examples, root=data_root
    )
    validation_examples = load_examples(config.validation, root=data_root)
    artifacts = Path(artifacts_dir)
    subsets = (small_subset.examples, large_subset.examples)

    results = tuple(
        _train_arm(
            arm,
            config,
            train_examples=subset,
            validation_examples=validation_examples,
            artifacts_dir=artifacts / arm.name,
            run_name=f"{run_name}-{arm.name}",
            tracking_uri=tracking_uri,
            soundfont_path=soundfont_path,
            data_root=data_root,
            device=device,
            synthesizer_factory=synthesizer_factory,
        )
        for arm, subset in zip(arms, subsets, strict=True)
    )
    winner = _winner(results)
    scaled: ScaleArmResult | None = None

    if scale_factor is not None and winner == "large":
        large = arms[1]
        scaled_arm = ScaleArm(
            "scaled",
            large.train_examples * scale_factor,
            large.epochs * scale_factor,
        )
        scaled_subset = extend_indexed_subset(
            large_subset, scaled_arm.train_examples, root=data_root
        )
        scaled = _train_arm(
            scaled_arm,
            config,
            train_examples=scaled_subset.examples,
            validation_examples=validation_examples,
            artifacts_dir=artifacts / scaled_arm.name,
            run_name=f"{run_name}-{scaled_arm.name}",
            tracking_uri=tracking_uri,
            soundfont_path=soundfont_path,
            data_root=data_root,
            device=device,
            synthesizer_factory=synthesizer_factory,
        )

    return ScaleComparisonResult(
        run_name=run_name,
        metric=_metric_label(config),
        arms=results,
        winner=winner,
        scale_factor=scale_factor,
        scaled=scaled,
    )


def write_scale_report(
    result: ScaleComparisonResult,
    *,
    artifacts_dir: str | Path,
    config: TrainingConfig,
) -> tuple[Path, Path]:
    """Write `scale.json` and `scale.md` for the comparison."""
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    git_info = git_metadata()
    all_arms = result.all_arms
    metadata = {
        "seed": config.dataset.seed,
        "optimization_seed": config.optimization.seed,
        "max_shards": config.dataset.max_shards,
        "batch_size": config.optimization.batch_size,
        "validation": config.validation.to_dict(),
        "validation_sha256": result.arms[0].validation_sha256,
        "git_commit": git_info["git.commit"],
        "git_dirty": git_info["git.dirty"],
    }
    data = {
        "experiment": "logmel_cnn",
        "comparison": "data-scale-fixed-example-views",
        "run_name": result.run_name,
        "primary_metric": result.metric,
        "metadata": metadata,
        "arms": [_arm_data(arm) for arm in result.arms],
        "winner": result.winner,
        "scale_factor": result.scale_factor,
        "scaled": (
            _arm_data(result.scaled) if result.scaled is not None else None
        ),
    }
    json_path = artifacts / "scale.json"
    write_json(data, json_path)

    markdown_path = artifacts / "scale.md"
    markdown_path.write_text(
        _markdown(result, config, metadata, all_arms), encoding="utf-8"
    )
    return json_path, markdown_path


def _train_arm(
    arm: ScaleArm,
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
) -> ScaleArmResult:
    arm_config = replace(
        config,
        dataset=replace(config.dataset, max_examples=arm.train_examples),
        optimization=replace(
            config.optimization,
            epochs=arm.epochs,
            early_stopping_patience=None,
        ),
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
    epoch_scores = _epoch_scores(training, config)
    best_epoch, best_score = max(epoch_scores, key=lambda item: item[1])
    batch_size = config.optimization.batch_size
    steps_per_epoch = (arm.train_examples + batch_size - 1) // batch_size

    return ScaleArmResult(
        arm=arm,
        run_name=training.run_name,
        artifacts_dir=training.artifacts_dir,
        best_epoch=best_epoch,
        best_score=best_score,
        planned_steps=arm.epochs * steps_per_epoch,
        steps=int(training.history[-1]["step"]),
        epoch_scores=epoch_scores,
        subset_sha256=subset_fingerprint(train_examples),
        validation_sha256=subset_fingerprint(validation_examples),
    )


def _epoch_scores(
    result: TrainingResult,
    config: TrainingConfig,
) -> tuple[tuple[int, float], ...]:
    primary = config.optimization.primary_instrument
    scores: list[tuple[int, float]] = []

    for record in result.history:
        metrics = (
            record.get("metrics", {})
            if primary is None
            else record.get("per_instrument", {}).get(primary, {})
        )
        score = metrics.get(PRIMARY_METRIC)
        if score is None or not math.isfinite(score):
            continue
        scores.append((int(record["epoch"]), float(score)))

    if not scores:
        raise ValueError("training history has no primary metric scores")
    return tuple(scores)


def _winner(results: Sequence[ScaleArmResult]) -> str:
    best = max(result.best_score for result in results)
    winners = [
        result.arm.name for result in results if result.best_score == best
    ]
    return winners[0] if len(winners) == 1 else "tie"


def _metric_label(config: TrainingConfig) -> str:
    primary = config.optimization.primary_instrument
    return f"{primary}/{PRIMARY_METRIC}" if primary else PRIMARY_METRIC


def _arm_data(result: ScaleArmResult) -> dict[str, Any]:
    return {
        "name": result.arm.name,
        "run_name": result.run_name,
        "artifacts_dir": str(result.artifacts_dir),
        "train_examples": result.arm.train_examples,
        "epochs": result.arm.epochs,
        "example_views": result.arm.example_views,
        "planned_steps": result.planned_steps,
        "steps": result.steps,
        "best_epoch": result.best_epoch,
        "best_score": result.best_score,
        "epoch_scores": [list(score) for score in result.epoch_scores],
        "subset_sha256": result.subset_sha256,
        "validation_sha256": result.validation_sha256,
    }


def _markdown(
    result: ScaleComparisonResult,
    config: TrainingConfig,
    metadata: Mapping[str, Any],
    arms: tuple[ScaleArmResult, ...],
) -> str:
    if result.scaled is not None:
        scale_status = (
            f"Ran `scaled` because `large` won; data and epochs were "
            f"multiplied by {result.scale_factor}."
        )
    elif result.scale_factor is None:
        scale_status = "Conditional scale-up was disabled."
    else:
        scale_status = "Scale-up did not run because `large` did not win."

    return "\n".join(
        [
            "# logmel_cnn data-scale comparison",
            "",
            "## Fixed protocol",
            "",
            markdown_table(
                ("Field", "Value"),
                (
                    ("Run", result.run_name),
                    ("Primary metric", result.metric),
                    ("Dataset seed", str(metadata["seed"])),
                    ("Optimization seed", str(metadata["optimization_seed"])),
                    ("Maximum shards", str(metadata["max_shards"])),
                    ("Batch size", str(metadata["batch_size"])),
                    (
                        "Validation examples",
                        str(config.validation.max_examples),
                    ),
                    ("Validation seed", str(config.validation.seed)),
                    (
                        "Validation SHA-256",
                        str(metadata["validation_sha256"]),
                    ),
                ),
            ),
            "",
            (
                "Early stopping is disabled for these fixed-budget arms. "
                "Each larger training subset contains the previous subset."
            ),
            "",
            "## Results",
            "",
            markdown_table(
                (
                    "Arm",
                    "Train examples",
                    "Epochs",
                    "Example views",
                    "Planned steps",
                    "Actual steps",
                    "Best epoch",
                    "Best score",
                ),
                tuple(
                    (
                        arm.arm.name,
                        str(arm.arm.train_examples),
                        str(arm.arm.epochs),
                        str(arm.arm.example_views),
                        str(arm.planned_steps),
                        str(arm.steps),
                        str(arm.best_epoch),
                        f"{arm.best_score:.4f}",
                    )
                    for arm in arms
                ),
            ),
            "",
            f"Winner: {result.winner}. {scale_status}",
            "",
            "## Subset fingerprints",
            "",
            markdown_table(
                ("Arm", "Training SHA-256", "Validation SHA-256"),
                tuple(
                    (
                        arm.arm.name,
                        arm.subset_sha256,
                        arm.validation_sha256,
                    )
                    for arm in arms
                ),
            ),
            "",
        ]
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Run and track the data-scale comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=_CONFIG_PATH)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--soundfont", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument(
        "--small-examples", type=int, default=DEFAULT_SMALL_EXAMPLES
    )
    parser.add_argument(
        "--large-examples", type=int, default=DEFAULT_LARGE_EXAMPLES
    )
    parser.add_argument(
        "--example-views", type=int, default=DEFAULT_EXAMPLE_VIEWS
    )
    parser.add_argument(
        "--scale-factor", type=int, default=DEFAULT_SCALE_FACTOR
    )
    parser.add_argument(
        "--skip-scale-up",
        action="store_true",
        help="only run the two fixed-budget arms",
    )
    args = parser.parse_args(argv)

    config = TrainingConfig.load(args.config)
    run_name = args.run_name or (
        f"logmel-data-scale-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    )
    artifacts_dir = args.artifacts_dir or _ARTIFACTS_DIR / run_name
    scale_factor = None if args.skip_scale_up else args.scale_factor
    result = run_scale_comparison(
        config,
        artifacts_dir=artifacts_dir,
        run_name=run_name,
        tracking_uri=args.tracking_uri,
        soundfont_path=args.soundfont,
        data_root=args.data_root,
        device=args.device,
        small_examples=args.small_examples,
        large_examples=args.large_examples,
        example_views=args.example_views,
        scale_factor=scale_factor,
    )
    json_path, markdown_path = write_scale_report(
        result, artifacts_dir=artifacts_dir, config=config
    )
    all_arms = result.all_arms

    with start_run(
        EXPERIMENT,
        run_name=f"{run_name}-summary",
        tracking_uri=args.tracking_uri,
        tags={
            "comparison": "data-scale-fixed-example-views",
            "metric": result.metric,
            "winner": result.winner,
            "validation.subset_sha256": result.arms[0].validation_sha256,
            **git_metadata(),
        },
    ):
        log_params(
            {
                "small_examples": args.small_examples,
                "large_examples": args.large_examples,
                "example_views": args.example_views,
                "scale_factor": scale_factor,
                "validation.max_examples": config.validation.max_examples,
                "validation.seed": config.validation.seed,
                **{
                    f"{arm.arm.name}.subset_sha256": arm.subset_sha256
                    for arm in all_arms
                },
            }
        )
        log_metrics(
            {
                f"{arm.arm.name}/best_{PRIMARY_METRIC}": arm.best_score
                for arm in all_arms
            }
        )
        log_artifact(json_path)
        log_artifact(markdown_path)

    print(f"Winner: {result.winner}")
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")


if __name__ == "__main__":
    main()
