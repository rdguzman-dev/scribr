"""Score trained models with `mir_eval` and write run reports.

Scoring goes through `experiments.common.scoring`, the same batch
scorer the human baseline uses, so numbers are comparable. Each
instrument renders the same references, and the report keeps overall
and per-instrument means plus the per-example rows.
"""

from __future__ import annotations

import platform
import warnings
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from experiments.common.markdown import display
from experiments.common.materialize import Manifest
from experiments.common.report import (
    ExampleReport,
    InstrumentReport,
    ReportData,
    git_commit,
    write_report_data,
)
from experiments.common.scoring import (
    ExperimentEvaluation,
    evaluate_predictions,
    group_counts,
)
from experiments.common.transcription import Recording, score_recordings
from scribr.deep_learning.common import (
    DeepLearningTranscriber,
    FeatureExtractor,
    SynthesizedMelodyDataset,
    melody_from_classes,
)
from scribr.representation import Melody, MelodyExample
from scribr.synthesis import Instrument, Synthesizer

from .spec import TrainingConfig


def run_evaluation(
    model: nn.Module,
    features: FeatureExtractor,
    device: torch.device,
    examples: Sequence[MelodyExample],
    config: TrainingConfig,
    synthesizer_factory: Callable[[Instrument], Synthesizer],
    *,
    batch_size: int,
    num_workers: int,
    decode: Callable[[Sequence[int]], Melody] = melody_from_classes,
) -> ExperimentEvaluation:
    """Transcribe `examples` with every evaluation instrument and score.

    The same reference melodies are rendered once per instrument, so the
    per-instrument split measures timbre generalization rather than a
    difference in the evaluation set.

    Args:
        model: Trained model.
        features: Feature extractor matching the model.
        device: Device to run inference on.
        examples: Reference melodies to transcribe.
        config: Training configuration, for the instrument list and
            synthesis tempo.
        synthesizer_factory: Callable returning a `Synthesizer` for one
            `Instrument`.
        batch_size: Inference batch size.
        num_workers: `DataLoader` workers for synthesis.
        decode: Maps per-step class indices to a `Melody`. Defaults to
            the dataset pitch-sequence codec.

    Returns:
        Per-example scores with overall and per-instrument means.
    """
    device = torch.device(device)
    model = model.to(device).eval()
    items: list[tuple[str, Melody, Melody, str]] = []

    with torch.no_grad():
        for instrument in config.evaluation_instruments:
            dataset = SynthesizedMelodyDataset(
                examples,
                partial(synthesizer_factory, instrument),
                features,
            )
            estimates = _estimates_with_fallback(
                dataset,
                model,
                device,
                decode,
                batch_size=batch_size,
                num_workers=num_workers,
            )

            for position, (example, estimate) in enumerate(
                zip(examples, estimates)
            ):
                items.append(
                    (
                        f"{position:03d}-{instrument.value}",
                        example.melody,
                        estimate,
                        instrument.value,
                    )
                )

    return evaluate_predictions(items, tempo=config.synthesis.tempo)


def run_recordings_evaluation(
    model: nn.Module,
    features: FeatureExtractor,
    device: torch.device,
    recordings: Iterable[Recording],
    *,
    tempo: float,
    training_tempo: float,
    decode: Callable[[Sequence[int]], Melody] = melody_from_classes,
) -> ExperimentEvaluation:
    """Transcribe materialized recordings and score them by group.

    Unlike `run_evaluation`, this scores the exact WAV files in a
    manifest instead of re-synthesizing the references with every
    evaluation instrument.
    """
    transcriber = DeepLearningTranscriber(
        model,
        features,
        training_tempo=training_tempo,
        device=device,
        decode=decode,
    )
    evaluation, _ = score_recordings(recordings, transcriber, tempo)

    return evaluation


def write_report(
    evaluation: ExperimentEvaluation,
    config: TrainingConfig,
    *,
    split: str,
    checkpoint: str | Path,
    device: str,
    artifacts_dir: str | Path,
    manifest: Manifest | None = None,
) -> tuple[Path, Path]:
    """Write `report.json` and `report.md` into `artifacts_dir`.

    Returns:
        The JSON and Markdown report paths.
    """
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    counts = group_counts(evaluation)
    metadata = {
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": device,
        "num_examples": len(evaluation.per_example),
        "tempo": evaluation.tempo,
        "metric_options": dict(evaluation.metric_options),
        "config": config.to_dict(),
    }
    options = metadata["metric_options"]
    report = ReportData(
        title=f"{config.name} report ({split})",
        experiment=config.name,
        metadata=metadata,
        metadata_rows=(
            ("Git commit", display(metadata["git_commit"])),
            ("Python", metadata["python_version"]),
            ("Torch", metadata["torch_version"]),
            ("Device", metadata["device"]),
            ("Checkpoint", str(checkpoint)),
            ("Examples evaluated", str(metadata["num_examples"])),
            ("Tempo (BPM)", str(metadata["tempo"])),
            (
                "Onset tolerance (s)",
                str(options["onset_tolerance"]),
            ),
            (
                "Pitch tolerance (cents)",
                str(options["pitch_tolerance"]),
            ),
        ),
        overall=evaluation.metrics,
        per_instrument={
            instrument: InstrumentReport(
                num_examples=counts.get(instrument, 0),
                metrics=metrics,
            )
            for instrument, metrics in evaluation.grouped_metrics.items()
        },
        examples=tuple(
            ExampleReport(
                id=example.example_id,
                instrument=example.group,
                off_grid_onsets=example.off_grid_onsets,
                off_grid_offsets=example.off_grid_offsets,
                metrics=example.metrics,
            )
            for example in evaluation.per_example
        ),
        show_group_counts=False,
        show_examples=False,
    )

    return write_report_data(
        report,
        artifacts,
        provenance={
            "split": split,
            "checkpoint": str(checkpoint),
            **(
                {}
                if manifest is None
                else {"manifest": manifest.to_dict()}
            ),
        },
    )


def _estimates_with_fallback(
    dataset: SynthesizedMelodyDataset,
    model: nn.Module,
    device: torch.device,
    decode: Callable[[Sequence[int]], Melody],
    *,
    batch_size: int,
    num_workers: int,
) -> list[Melody]:
    """Run one instrument pass, retrying in-process if a worker dies.

    A spawned worker can die before it reads its startup data, which
    surfaces as `BrokenPipeError` in the parent. Retry without workers
    so a transient process-start failure does not abort the run.
    """
    try:
        return _estimates(
            _loader(dataset, batch_size, num_workers),
            model,
            device,
            decode,
        )
    except BrokenPipeError:
        if num_workers == 0:
            raise

    warnings.warn(
        "evaluation worker failed to start; retrying without workers",
        RuntimeWarning,
        stacklevel=2,
    )

    return _estimates(
        _loader(dataset, batch_size, 0), model, device, decode
    )


def _loader(
    dataset: SynthesizedMelodyDataset,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )


def _estimates(
    loader: DataLoader,
    model: nn.Module,
    device: torch.device,
    decode: Callable[[Sequence[int]], Melody],
) -> list[Melody]:
    melodies: list[Melody] = []

    for batch_features, _ in loader:
        logits = model(batch_features.to(device))

        for row in logits.argmax(dim=-1).cpu():
            melodies.append(decode(row.tolist()))

    return melodies
