"""Gate the log-mel CNN on its ability to overfit a tiny fixed subset.

The default run fits 64 piano melodies for up to 200 epochs, stopping
when both criteria pass. It requires the model's unweighted loss on that
same subset to be at most 0.05 and its training transcription
`F-measure_no_offset` to be non-zero. The command writes a report even
when the gate fails and exits non-zero.

```bash
uv run python -m experiments.deep_learning.logmel_cnn.overfit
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
from experiments.deep_learning.common.spec import TrainingConfig
from experiments.deep_learning.common.training import (
    EXPERIMENT,
    train,
)
from scribr.synthesis import Instrument, Synthesizer

from .pipeline import build_features, build_model

_DIR = Path(__file__).resolve().parent
_CONFIG_PATH = _DIR / "config.json"
_ARTIFACTS_DIR = _DIR / "artifacts"

DEFAULT_EXAMPLES = 64
DEFAULT_EPOCHS = 200
DEFAULT_BATCH_SIZE = 16
MAX_LOSS = 0.05
METRIC_INTERVAL = 5


@dataclass(frozen=True, slots=True)
class OverfitResult:
    """Final measurements from one tiny-subset overfit run.

    Attributes:
        run_name: MLflow run name.
        artifacts_dir: Directory holding checkpoints and history.
        best_checkpoint: Best checkpoint selected on the fixed subset.
        config: Effective gate configuration.
        epoch: Final epoch number.
        loss: Final-model unweighted loss on the training subset.
        train_loss: Weighted objective averaged over the final epoch.
        train_loss_unweighted: Unweighted loss averaged over the final
            epoch.
        f_measure: Training transcription `F-measure_no_offset`.
    """

    run_name: str
    artifacts_dir: Path
    best_checkpoint: Path
    config: TrainingConfig
    epoch: int
    loss: float
    train_loss: float
    train_loss_unweighted: float
    f_measure: float

    @property
    def passed(self) -> bool:
        """Return whether both finite gate criteria are satisfied."""
        return _passes(self.loss, self.f_measure)


def run_overfit(
    config: TrainingConfig,
    *,
    artifacts_dir: str | Path,
    run_name: str,
    tracking_uri: str | Path = DEFAULT_TRACKING_URI,
    soundfont_path: str | Path | None = None,
    data_root: str | Path | None = None,
    device: str | None = None,
    examples: int = DEFAULT_EXAMPLES,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    synthesizer_factory: Callable[[Instrument], Synthesizer] | None = None,
) -> OverfitResult:
    """Train on one fixed subset and return the final gate measurements.

    The validation loader draws the same records as the training loader.
    Its loss therefore measures the final model on the overfit subset,
    not generalization. Piano-only synthesis and disabled dropout and
    weight decay keep the gate focused on feature/target alignment and
    optimization. Features are cached across epochs. Transcription is
    scored every five epochs and at the final epoch so the run can stop
    as soon as both criteria pass.
    """
    subset = replace(
        config.dataset,
        max_examples=examples,
        max_shards=1,
    )
    gate_config = replace(
        config,
        training_instruments=(Instrument.PIANO,),
        evaluation_instruments=(Instrument.PIANO,),
        dataset=subset,
        validation=replace(
            subset,
            num_workers=config.validation.num_workers,
        ),
        model={**config.model, "dropout": 0.0},
        optimization=replace(
            config.optimization,
            batch_size=batch_size,
            epochs=epochs,
            min_learning_rate=0.0,
            weight_decay=0.0,
            metric_examples=examples,
            metric_interval=min(METRIC_INTERVAL, epochs),
            early_stopping_patience=None,
            primary_instrument=None,
        ),
    )
    training = train(
        gate_config,
        build_features=build_features,
        build_model=build_model,
        artifacts_dir=artifacts_dir,
        run_name=run_name,
        tracking_uri=tracking_uri,
        soundfont_path=soundfont_path,
        data_root=data_root,
        device=device,
        synthesizer_factory=synthesizer_factory,
        cache_features=True,
        stop_early=_stop_if_passed,
    )
    final = training.history[-1]

    if "train/F-measure_no_offset" not in final:
        raise ValueError("final epoch has no training transcription score")

    return OverfitResult(
        run_name=training.run_name,
        artifacts_dir=training.artifacts_dir,
        best_checkpoint=training.best_checkpoint,
        config=gate_config,
        epoch=int(final["epoch"]),
        loss=float(final["val/loss"]),
        train_loss=float(final["train/loss"]),
        train_loss_unweighted=float(final["train/loss_unweighted"]),
        f_measure=float(final["train/F-measure_no_offset"]),
    )


def _passes(loss: float, f_measure: float) -> bool:
    return (
        math.isfinite(loss)
        and loss <= MAX_LOSS
        and math.isfinite(f_measure)
        and f_measure > 0.0
    )


def _stop_if_passed(record: Mapping[str, Any]) -> bool:
    f_measure = record.get("train/F-measure_no_offset")

    return f_measure is not None and _passes(
        float(record["val/loss"]),
        float(f_measure),
    )


def write_overfit_report(
    result: OverfitResult,
    *,
    artifacts_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Write `overfit.json` and `overfit.md` for one gate result."""
    artifacts = Path(artifacts_dir or result.artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    config = result.config
    git_info = git_metadata()
    metadata = {
        "split": config.dataset.split,
        "seed": config.dataset.seed,
        "max_shards": config.dataset.max_shards,
        "examples": config.dataset.max_examples,
        "epochs": config.optimization.epochs,
        "stopped_early": result.epoch < config.optimization.epochs,
        "batch_size": config.optimization.batch_size,
        "max_loss": MAX_LOSS,
        "git_commit": git_info["git.commit"],
        "git_dirty": git_info["git.dirty"],
    }
    data = {
        "experiment": "logmel_cnn",
        "gate": "tiny-subset-overfit",
        "run_name": result.run_name,
        "passed": result.passed,
        "metadata": metadata,
        "final": {
            "epoch": result.epoch,
            "loss": result.loss,
            "train_loss": result.train_loss,
            "train_loss_unweighted": result.train_loss_unweighted,
            "F-measure_no_offset": result.f_measure,
        },
    }
    json_path = artifacts / "overfit.json"
    write_json(data, json_path)

    status = "PASS" if result.passed else "FAIL"
    markdown_path = artifacts / "overfit.md"
    markdown_path.write_text(
        "\n".join(
            [
                "# logmel_cnn tiny-subset overfit gate",
                "",
                f"**{status}**",
                "",
                "## Metadata",
                "",
                markdown_table(
                    ("Field", "Value"),
                    (
                        ("Run", result.run_name),
                        ("Split", metadata["split"]),
                        ("Seed", str(metadata["seed"])),
                        ("Maximum shards", str(metadata["max_shards"])),
                        ("Examples", str(metadata["examples"])),
                        ("Epoch limit", str(metadata["epochs"])),
                        ("Stopped early", str(metadata["stopped_early"])),
                        ("Batch size", str(metadata["batch_size"])),
                        ("Git commit", str(metadata["git_commit"])),
                        ("Git dirty", str(metadata["git_dirty"])),
                    ),
                ),
                "",
                "## Final measurements",
                "",
                markdown_table(
                    ("Metric", "Value", "Criterion"),
                    (
                        (
                            "Same-subset loss (`val/loss`)",
                            f"{result.loss:.6f}",
                            f"<= {MAX_LOSS}",
                        ),
                        (
                            "Training `F-measure_no_offset`",
                            f"{result.f_measure:.6f}",
                            "> 0",
                        ),
                        (
                            "Final-epoch weighted loss (`train/loss`)",
                            f"{result.train_loss:.6f}",
                            "diagnostic",
                        ),
                        (
                            "Final-epoch unweighted loss",
                            f"{result.train_loss_unweighted:.6f}",
                            "diagnostic",
                        ),
                    ),
                ),
                "",
                (
                    "The validation loader uses the training subset to measure "
                    "final-model loss; this is not a generalization score."
                ),
                "",
            ]
        ),
        encoding="utf-8",
    )

    return json_path, markdown_path


def main(argv: Sequence[str] | None = None) -> int:
    """Run the gate, record its report, and return a shell exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=_CONFIG_PATH,
        help="base training configuration JSON",
    )
    parser.add_argument("--run-name", default=None, help="MLflow run name")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="output directory; defaults to artifacts/<run name>",
    )
    parser.add_argument(
        "--examples",
        type=int,
        default=DEFAULT_EXAMPLES,
        help=f"fixed subset size; defaults to {DEFAULT_EXAMPLES}",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"training epochs; defaults to {DEFAULT_EPOCHS}",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"optimizer batch size; defaults to {DEFAULT_BATCH_SIZE}",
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
    args = parser.parse_args(argv)

    run_name = args.run_name or (f"logmel-overfit-{datetime.now(UTC):%Y%m%d-%H%M%S}")
    artifacts_dir = args.artifacts_dir or _ARTIFACTS_DIR / run_name
    result = run_overfit(
        TrainingConfig.load(args.config),
        artifacts_dir=artifacts_dir,
        run_name=run_name,
        tracking_uri=args.tracking_uri,
        soundfont_path=args.soundfont,
        data_root=args.data_root,
        device=args.device,
        examples=args.examples,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    json_path, markdown_path = write_overfit_report(result)

    with start_run(
        EXPERIMENT,
        run_name=f"{run_name}-summary",
        tracking_uri=args.tracking_uri,
        tags={
            "gate": "tiny-subset-overfit",
            "passed": str(result.passed).lower(),
            **git_metadata(),
        },
    ):
        log_params(
            {
                "examples": args.examples,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "max_loss": MAX_LOSS,
            }
        )
        log_metrics(
            {
                "overfit/loss": result.loss,
                "overfit/train_loss": result.train_loss,
                "overfit/train_loss_unweighted": result.train_loss_unweighted,
                "overfit/train_F-measure_no_offset": result.f_measure,
                "overfit/passed": float(result.passed),
            }
        )
        log_artifact(json_path)
        log_artifact(markdown_path)

    status = "PASS" if result.passed else "FAIL"
    print(f"Gate: {status} (epoch {result.epoch})")
    print(f"Final same-subset loss: {result.loss:.6f} (<= {MAX_LOSS})")
    print(f"Training F-measure_no_offset: {result.f_measure:.6f} (> 0)")
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")

    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
