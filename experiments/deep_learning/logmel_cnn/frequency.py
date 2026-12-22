"""Compare mean and learned frequency reduction in the log-mel CNN.

Both arms use the configured baseline settings and exact same training and
validation records. The only architecture change is `frequency_reduction`:
`mean` reproduces the current model, while `learned` uses content-dependent
attention over frequency before temporal modeling. The comparison selects
checkpoints and reports the winner by validation `F-measure_no_offset`.

```bash
uv run python -m experiments.deep_learning.logmel_cnn.frequency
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

PRIMARY_METRIC = "F-measure_no_offset"
FREQUENCY_REDUCTIONS = ("mean", "learned")


@dataclass(frozen=True, slots=True)
class FrequencyArmResult:
    """Validation scores and provenance for one frequency reduction.

    Attributes:
        reduction: Frequency pooling method used by the arm.
        run_name: MLflow run name.
        artifacts_dir: Directory holding checkpoints and history.
        best_epoch: Epoch with the best primary score.
        best_score: Best primary validation score.
        epoch_scores: `(epoch, score)` pairs for metric epochs.
        subset_sha256: Training subset fingerprint.
        validation_sha256: Validation subset fingerprint.
    """

    reduction: str
    run_name: str
    artifacts_dir: Path
    best_epoch: int
    best_score: float
    epoch_scores: tuple[tuple[int, float], ...]
    subset_sha256: str
    validation_sha256: str


@dataclass(frozen=True, slots=True)
class FrequencyComparisonResult:
    """Paired frequency-reduction arms and their comparison outcome.

    Attributes:
        run_name: Base name shared by the arm runs.
        metric: Primary validation metric label.
        arms: Mean and learned results, in training order.
        winner: Arm with the higher best score, or `tie`.
    """

    run_name: str
    metric: str
    arms: tuple[FrequencyArmResult, ...]
    winner: str

    @property
    def scores(self) -> dict[str, float]:
        """Return best primary scores keyed by reduction method."""
        return {arm.reduction: arm.best_score for arm in self.arms}

    @property
    def learned_delta(self) -> float:
        """Return the learned-arm score minus the mean-arm score."""
        scores = self.scores
        return scores["learned"] - scores["mean"]


def run_frequency_comparison(
    config: TrainingConfig,
    *,
    artifacts_dir: str | Path,
    run_name: str,
    tracking_uri: str | Path = DEFAULT_TRACKING_URI,
    soundfont_path: str | Path | None = None,
    data_root: str | Path | None = None,
    device: str | None = None,
    synthesizer_factory: Callable[[Instrument], Synthesizer] | None = None,
) -> FrequencyComparisonResult:
    """Train the configured baseline and learned frequency attention.

    The subsets are loaded once and injected into both arms. Everything in
    the config except `model.frequency_reduction` is preserved, including
    the optimization seed, schedule, checkpoint metric, and early stopping.
    """
    train_examples = load_examples(config.dataset, root=data_root)
    validation_examples = load_examples(config.validation, root=data_root)
    artifacts = Path(artifacts_dir)
    results = tuple(
        _train_arm(
            reduction,
            config,
            train_examples=train_examples,
            validation_examples=validation_examples,
            artifacts_dir=artifacts / reduction,
            run_name=f"{run_name}-{reduction}",
            tracking_uri=tracking_uri,
            soundfont_path=soundfont_path,
            data_root=data_root,
            device=device,
            synthesizer_factory=synthesizer_factory,
        )
        for reduction in FREQUENCY_REDUCTIONS
    )

    return FrequencyComparisonResult(
        run_name=run_name,
        metric=_metric_label(config),
        arms=results,
        winner=_winner(results),
    )


def write_frequency_report(
    result: FrequencyComparisonResult,
    *,
    artifacts_dir: str | Path,
    config: TrainingConfig,
) -> tuple[Path, Path]:
    """Write `frequency.json` and `frequency.md` for the comparison."""
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    git_info = git_metadata()
    metadata = {
        "split": config.validation.split,
        "dataset_seed": config.dataset.seed,
        "optimization_seed": config.optimization.seed,
        "validation_seed": config.validation.seed,
        "epochs": config.optimization.epochs,
        "early_stopping_patience": (config.optimization.early_stopping_patience),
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
        "comparison": "frequency-reduction",
        "run_name": result.run_name,
        "primary_metric": result.metric,
        "metadata": metadata,
        "arms": [_arm_data(arm) for arm in result.arms],
        "winner": result.winner,
        "learned_delta": result.learned_delta,
    }
    json_path = artifacts / "frequency.json"
    write_json(data, json_path)

    markdown_path = artifacts / "frequency.md"
    markdown_path.write_text(_markdown(result, metadata), encoding="utf-8")
    return json_path, markdown_path


def _train_arm(
    reduction: str,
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
) -> FrequencyArmResult:
    arm_config = replace(
        config,
        model={**config.model, "frequency_reduction": reduction},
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
    best_epoch, best_score = max(epoch_scores, key=lambda item: item[1])

    return FrequencyArmResult(
        reduction=reduction,
        run_name=training.run_name,
        artifacts_dir=training.artifacts_dir,
        best_epoch=best_epoch,
        best_score=best_score,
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


def _winner(results: Sequence[FrequencyArmResult]) -> str:
    best = max(result.best_score for result in results)
    winners = [result.reduction for result in results if result.best_score == best]
    return winners[0] if len(winners) == 1 else "tie"


def _metric_label(config: TrainingConfig) -> str:
    primary = config.optimization.primary_instrument
    return f"{primary}/{PRIMARY_METRIC}" if primary else PRIMARY_METRIC


def _arm_data(result: FrequencyArmResult) -> dict[str, Any]:
    return {
        "reduction": result.reduction,
        "run_name": result.run_name,
        "artifacts_dir": str(result.artifacts_dir),
        "best_epoch": result.best_epoch,
        "best_score": result.best_score,
        "epoch_scores": [list(score) for score in result.epoch_scores],
        "subset_sha256": result.subset_sha256,
        "validation_sha256": result.validation_sha256,
    }


def _markdown(
    result: FrequencyComparisonResult,
    metadata: Mapping[str, Any],
) -> str:
    return "\n".join(
        [
            "# logmel_cnn frequency-reduction comparison",
            "",
            "## Fixed protocol",
            "",
            markdown_table(
                ("Field", "Value"),
                (
                    ("Run", result.run_name),
                    ("Primary metric", result.metric),
                    ("Split", str(metadata["split"])),
                    ("Dataset seed", str(metadata["dataset_seed"])),
                    (
                        "Optimization seed",
                        str(metadata["optimization_seed"]),
                    ),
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
                "The `mean` arm reproduces the configured baseline. The "
                "`learned` arm changes only frequency reduction. Both arms "
                "share exact subsets, seeds, schedule, checkpoint metric, "
                "and early-stopping settings."
            ),
            "",
            "## Results",
            "",
            markdown_table(
                ("Reduction", "Best epoch", "Best score"),
                tuple(
                    (
                        arm.reduction,
                        str(arm.best_epoch),
                        f"{arm.best_score:.4f}",
                    )
                    for arm in result.arms
                ),
            ),
            "",
            f"Winner: {result.winner}.",
            "",
            (f"Learned minus mean: {result.learned_delta:+.4f} {result.metric}."),
            "",
            "## Per-epoch scores",
            "",
            _score_table(result),
            "",
            "## Subset fingerprints",
            "",
            markdown_table(
                ("Reduction", "Training SHA-256", "Validation SHA-256"),
                tuple(
                    (
                        arm.reduction,
                        arm.subset_sha256,
                        arm.validation_sha256,
                    )
                    for arm in result.arms
                ),
            ),
            "",
        ]
    )


def _score_table(result: FrequencyComparisonResult) -> str:
    scores = {arm.reduction: dict(arm.epoch_scores) for arm in result.arms}
    epochs = sorted({epoch for by_epoch in scores.values() for epoch in by_epoch})
    rows: list[tuple[str, ...]] = []

    for epoch in epochs:
        row = [str(epoch)]
        for reduction in FREQUENCY_REDUCTIONS:
            score = scores[reduction].get(epoch)
            row.append(f"{score:.4f}" if score is not None else "")
        rows.append(tuple(row))

    return markdown_table(("Epoch", *FREQUENCY_REDUCTIONS), rows)


def main(argv: Sequence[str] | None = None) -> None:
    """Run and track the frequency-reduction comparison."""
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
            dataset=replace(config.dataset, max_examples=args.train_examples),
        )
    if args.validation_examples is not None:
        config = replace(
            config,
            validation=replace(
                config.validation, max_examples=args.validation_examples
            ),
        )

    run_name = args.run_name or (f"logmel-frequency-{datetime.now(UTC):%Y%m%d-%H%M%S}")
    artifacts_dir = args.artifacts_dir or _ARTIFACTS_DIR / run_name
    result = run_frequency_comparison(
        config,
        artifacts_dir=artifacts_dir,
        run_name=run_name,
        tracking_uri=args.tracking_uri,
        soundfont_path=args.soundfont,
        data_root=args.data_root,
        device=args.device,
    )
    json_path, markdown_path = write_frequency_report(
        result, artifacts_dir=artifacts_dir, config=config
    )

    with start_run(
        EXPERIMENT,
        run_name=f"{run_name}-summary",
        tracking_uri=args.tracking_uri,
        tags={
            "comparison": "frequency-reduction",
            "metric": result.metric,
            "winner": result.winner,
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
                    f"{arm.reduction}.subset_sha256": arm.subset_sha256
                    for arm in result.arms
                },
            }
        )
        log_metrics(
            {
                f"{arm.reduction}/best_{PRIMARY_METRIC}": arm.best_score
                for arm in result.arms
            }
            | {"learned_minus_mean": result.learned_delta}
        )
        log_artifact(json_path)
        log_artifact(markdown_path)

    for arm in result.arms:
        print(
            f"{arm.reduction}: {arm.best_score:.4f} "
            f"({result.metric}, epoch {arm.best_epoch})"
        )
    print(f"Winner: {result.winner}")
    print(f"Learned minus mean: {result.learned_delta:+.4f}")
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")


if __name__ == "__main__":
    main()
