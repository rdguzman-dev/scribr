"""Compare long and short log-mel analysis windows.

The `baseline` arm retains the configured FFT window. The `short` arm uses
`n_fft=1024` by default while preserving hop length, frame count, model, data,
and optimization. Reports compare no-offset, onset, offset, and joint
offset-aware F-measures at each arm's selected checkpoint, plus their
per-epoch histories.

```bash
uv run python -m experiments.deep_learning.logmel_cnn.resolution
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
from scribr.deep_learning.logmel_cnn import (
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_NUM_FRAMES,
    DEFAULT_SAMPLE_RATE,
)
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
DEFAULT_SHORT_N_FFT = 1024


@dataclass(frozen=True, slots=True)
class ResolutionArm:
    """Feature geometry for one analysis-window comparison arm.

    Attributes:
        name: Short arm name used in runs and reports.
        n_fft: FFT window size in samples.
        sample_rate: Audio sample rate in Hz.
        hop_length: FFT hop size in samples.
        num_frames: Fixed feature length, or `None` for natural length.
    """

    name: str
    n_fft: int
    sample_rate: int
    hop_length: int
    num_frames: int | None

    @property
    def window_ms(self) -> float:
        """Return the analysis-window duration in milliseconds."""
        return 1_000 * self.n_fft / self.sample_rate

    @property
    def hop_ms(self) -> float:
        """Return the hop duration in milliseconds."""
        return 1_000 * self.hop_length / self.sample_rate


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
class ResolutionArmResult:
    """Selected-checkpoint scores and provenance for one FFT window."""

    arm: ResolutionArm
    run_name: str
    artifacts_dir: Path
    selected_epoch: int
    selected: ScoreValues
    epoch_scores: tuple[EpochScores, ...]
    subset_sha256: str
    validation_sha256: str


@dataclass(frozen=True, slots=True)
class ResolutionComparisonResult:
    """Paired analysis-window arms and their metric deltas."""

    run_name: str
    metric: str
    arms: tuple[ResolutionArmResult, ...]

    def delta(self, metric: str) -> float | None:
        """Return the short-minus-baseline delta for `metric`."""
        baseline, short = self.arms
        baseline_score = _metric_value(baseline.selected, metric)
        short_score = _metric_value(short.selected, metric)
        if baseline_score is None or short_score is None:
            return None

        return short_score - baseline_score


def resolution_arms(
    config: TrainingConfig,
    *,
    short_n_fft: int = DEFAULT_SHORT_N_FFT,
) -> tuple[ResolutionArm, ResolutionArm]:
    """Derive baseline and shorter-window arms from `config`."""
    sample_rate = int(config.features.get("sample_rate", DEFAULT_SAMPLE_RATE))
    baseline_n_fft = int(config.features.get("n_fft", DEFAULT_N_FFT))
    hop_length = int(config.features.get("hop_length", DEFAULT_HOP_LENGTH))
    num_frames = config.features.get("num_frames", DEFAULT_NUM_FRAMES)

    if sample_rate <= 0:
        raise ValueError("features.sample_rate must be positive")
    if not 0 < short_n_fft < baseline_n_fft:
        raise ValueError("short_n_fft must be positive and below the baseline n_fft")
    if hop_length <= 0:
        raise ValueError("features.hop_length must be positive")
    if short_n_fft < hop_length:
        raise ValueError("short_n_fft must be at least the configured hop_length")

    geometry = {
        "sample_rate": sample_rate,
        "hop_length": hop_length,
        "num_frames": None if num_frames is None else int(num_frames),
    }
    return (
        ResolutionArm("baseline", baseline_n_fft, **geometry),
        ResolutionArm("short", short_n_fft, **geometry),
    )


def run_resolution_comparison(
    config: TrainingConfig,
    *,
    artifacts_dir: str | Path,
    run_name: str,
    tracking_uri: str | Path = DEFAULT_TRACKING_URI,
    soundfont_path: str | Path | None = None,
    data_root: str | Path | None = None,
    device: str | None = None,
    short_n_fft: int = DEFAULT_SHORT_N_FFT,
    synthesizer_factory: Callable[[Instrument], Synthesizer] | None = None,
) -> ResolutionComparisonResult:
    """Train baseline and short-window arms on identical fixed subsets."""
    arms = resolution_arms(config, short_n_fft=short_n_fft)
    train_examples = load_examples(config.dataset, root=data_root)
    validation_examples = load_examples(config.validation, root=data_root)
    artifacts = Path(artifacts_dir)
    results = tuple(
        _train_arm(
            arm,
            config,
            train_examples=train_examples,
            validation_examples=validation_examples,
            artifacts_dir=artifacts / arm.name,
            run_name=f"{run_name}-{arm.name}",
            tracking_uri=tracking_uri,
            soundfont_path=soundfont_path,
            data_root=data_root,
            device=device,
            synthesizer_factory=synthesizer_factory,
        )
        for arm in arms
    )

    return ResolutionComparisonResult(
        run_name=run_name,
        metric=_metric_label(config),
        arms=results,
    )


def write_resolution_report(
    result: ResolutionComparisonResult,
    *,
    artifacts_dir: str | Path,
    config: TrainingConfig,
) -> tuple[Path, Path]:
    """Write `resolution.json` and `resolution.md`."""
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    git_info = git_metadata()
    baseline = result.arms[0].arm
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
        "sample_rate": baseline.sample_rate,
        "hop_length": baseline.hop_length,
        "hop_ms": baseline.hop_ms,
        "num_frames": baseline.num_frames,
        "validation_sha256": result.arms[0].validation_sha256,
        "git_commit": git_info["git.commit"],
        "git_dirty": git_info["git.dirty"],
    }
    data = {
        "experiment": "logmel_cnn",
        "comparison": "feature-resolution",
        "run_name": result.run_name,
        "checkpoint_metric": result.metric,
        "metadata": metadata,
        "arms": [_arm_data(arm) for arm in result.arms],
        "short_minus_baseline": {
            metric: result.delta(metric) for metric in REPORTED_METRICS
        },
    }
    json_path = artifacts / "resolution.json"
    write_json(data, json_path)
    markdown_path = artifacts / "resolution.md"
    markdown_path.write_text(
        _markdown(result, metadata),
        encoding="utf-8",
    )

    return json_path, markdown_path


def _train_arm(
    arm: ResolutionArm,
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
) -> ResolutionArmResult:
    features = (
        config.features
        if arm.name == "baseline"
        else {**config.features, "n_fft": arm.n_fft}
    )
    arm_config = replace(config, features=features)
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

    return ResolutionArmResult(
        arm=arm,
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
        raise ValueError(f"unknown resolution-comparison metric {metric!r}")

    return values[metric]


def _arm_data(result: ResolutionArmResult) -> dict[str, Any]:
    return {
        "name": result.arm.name,
        "n_fft": result.arm.n_fft,
        "window_ms": result.arm.window_ms,
        "hop_length": result.arm.hop_length,
        "hop_ms": result.arm.hop_ms,
        "num_frames": result.arm.num_frames,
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
    result: ResolutionComparisonResult,
    metadata: Mapping[str, Any],
) -> str:
    baseline, short = (arm.arm for arm in result.arms)
    return "\n".join(
        [
            "# logmel_cnn feature-resolution comparison",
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
                    ("Sample rate", str(metadata["sample_rate"])),
                    ("Hop length", str(metadata["hop_length"])),
                    ("Hop duration (ms)", f"{metadata['hop_ms']:.2f}"),
                    ("Feature frames", str(metadata["num_frames"])),
                    (
                        "Validation SHA-256",
                        str(metadata["validation_sha256"]),
                    ),
                ),
            ),
            "",
            (
                f"The `baseline` arm retains `n_fft={baseline.n_fft}` "
                f"({baseline.window_ms:.2f} ms). The `short` arm changes "
                f"only `n_fft` to {short.n_fft} ({short.window_ms:.2f} ms). "
                "Both arms retain the same hop length and feature frame "
                "count, and share exact subsets, seeds, schedule, model, "
                "and checkpoint selection."
            ),
            "",
            "## Selected-checkpoint results",
            "",
            markdown_table(
                (
                    "Arm",
                    "n_fft",
                    "Window (ms)",
                    "Selected epoch",
                    *REPORTED_METRICS,
                ),
                tuple(
                    (
                        arm.arm.name,
                        str(arm.arm.n_fft),
                        f"{arm.arm.window_ms:.2f}",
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
            "## Short minus baseline",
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
                ("Arm", "Training SHA-256", "Validation SHA-256"),
                tuple(
                    (
                        arm.arm.name,
                        arm.subset_sha256,
                        arm.validation_sha256,
                    )
                    for arm in result.arms
                ),
            ),
            "",
        ]
    )


def _score_table(result: ResolutionComparisonResult) -> str:
    rows = tuple(
        (
            str(scores.epoch),
            arm.arm.name,
            *(
                _format_score(_metric_value(scores.scores, metric))
                for metric in REPORTED_METRICS
            ),
        )
        for arm in result.arms
        for scores in arm.epoch_scores
    )
    return markdown_table(("Epoch", "Arm", *REPORTED_METRICS), rows)


def _format_score(score: float | None) -> str:
    return f"{score:.4f}" if score is not None else "n/a"


def _format_delta(score: float | None) -> str:
    return f"{score:+.4f}" if score is not None else "n/a"


def main(argv: Sequence[str] | None = None) -> None:
    """Run and track the analysis-window comparison."""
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
    parser.add_argument("--short-n-fft", type=int, default=DEFAULT_SHORT_N_FFT)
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

    run_name = args.run_name or (f"logmel-resolution-{datetime.now(UTC):%Y%m%d-%H%M%S}")
    artifacts_dir = args.artifacts_dir or _ARTIFACTS_DIR / run_name
    result = run_resolution_comparison(
        config,
        artifacts_dir=artifacts_dir,
        run_name=run_name,
        tracking_uri=args.tracking_uri,
        soundfont_path=args.soundfont,
        data_root=args.data_root,
        device=args.device,
        short_n_fft=args.short_n_fft,
    )
    json_path, markdown_path = write_resolution_report(
        result,
        artifacts_dir=artifacts_dir,
        config=config,
    )
    summary_metrics = {
        f"{arm.arm.name}/selected_{metric}": score
        for arm in result.arms
        for metric in REPORTED_METRICS
        if (score := _metric_value(arm.selected, metric)) is not None
    }
    summary_metrics.update(
        {
            f"short_minus_baseline_{metric}": delta
            for metric in REPORTED_METRICS
            if (delta := result.delta(metric)) is not None
        }
    )
    baseline, short = (arm.arm for arm in result.arms)

    with start_run(
        EXPERIMENT,
        run_name=f"{run_name}-summary",
        tracking_uri=args.tracking_uri,
        tags={
            "comparison": "feature-resolution",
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
                "features.sample_rate": baseline.sample_rate,
                "features.baseline_n_fft": baseline.n_fft,
                "features.short_n_fft": short.n_fft,
                "features.hop_length": baseline.hop_length,
                "features.num_frames": baseline.num_frames,
                **{
                    f"{arm.arm.name}.subset_sha256": arm.subset_sha256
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
        print(
            f"{arm.arm.name} (n_fft={arm.arm.n_fft}, "
            f"window={arm.arm.window_ms:.2f} ms): {scores} "
            f"(epoch {arm.selected_epoch})"
        )
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")


if __name__ == "__main__":
    main()
