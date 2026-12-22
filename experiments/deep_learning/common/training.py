"""Training loop shared by supervised deep learning experiments.

The loop is architecture-agnostic: the experiment injects its feature
extractor and model builders, and the loop owns the optimizer schedule,
loss aggregation, validation, checkpointing, and MLflow logging.
"""

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from experiments.common.json import write_json
from experiments.common.tracking import (
    DEFAULT_TRACKING_URI,
    git_metadata,
    log_artifact,
    log_metrics,
    log_params,
    start_run,
)
from scribr.deep_learning.common import (
    PITCH_IGNORE_INDEX,
    FactorizedClassWeights,
    FactorizedLogits,
    FeatureExtractor,
    class_weights,
    factorized_class_weights,
    factorized_targets,
    predicted_classes,
    token_group_masks,
)
from scribr.representation import MelodyExample
from scribr.synthesis import Instrument, Synthesizer

from .data import (
    RoundRobinMelodyDataset,
    default_synthesizer_factory,
    load_examples,
    subset_fingerprint,
)
from .inference import run_evaluation
from .spec import OptimizationSpec, TrainingConfig

EXPERIMENT = "scribr-deep-learning"

ParameterGroups = Callable[
    [nn.Module, OptimizationSpec],
    Sequence[dict[str, Any]],
]
StopCondition = Callable[[Mapping[str, Any]], bool]
_ModelOutput = torch.Tensor | FactorizedLogits
_LossWeight = torch.Tensor | FactorizedClassWeights | None


@dataclass(frozen=True, slots=True)
class _BatchLoss:
    objective: torch.Tensor
    objective_sum: torch.Tensor
    unweighted_sum: torch.Tensor
    objective_weight: float
    loss_count: int
    predictions: torch.Tensor


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Paths and scores from one training run.

    Attributes:
        run_name: MLflow run name.
        artifacts_dir: Directory holding the checkpoints and history.
        best_metric: Best primary-metric score seen during training.
        best_checkpoint: Checkpoint with the best metric.
        history: One record per epoch with losses and metric scores.
    """

    run_name: str
    artifacts_dir: Path
    best_metric: float
    best_checkpoint: Path
    history: tuple[dict[str, Any], ...]


def train(
    config: TrainingConfig,
    *,
    build_features: Callable[[Mapping[str, Any]], FeatureExtractor],
    build_model: Callable[
        [Mapping[str, Any], Mapping[str, Any]], nn.Module
    ],
    artifacts_dir: str | Path,
    run_name: str,
    tracking_uri: str | Path = DEFAULT_TRACKING_URI,
    parameter_groups: ParameterGroups | None = None,
    soundfont_path: str | Path | None = None,
    data_root: str | Path | None = None,
    train_examples: Sequence[MelodyExample] | None = None,
    validation_examples: Sequence[MelodyExample] | None = None,
    device: str | None = None,
    synthesizer_factory: Callable[[Instrument], Synthesizer] | None = None,
    cache_features: bool = False,
    stop_early: StopCondition | None = None,
) -> TrainingResult:
    """Train one model and log the run to MLflow.

    Args:
        config: Full training configuration.
        build_features: Builds the feature extractor from
            `config.features`.
        build_model: Builds the model from `config.model` and
            `config.features`.
        artifacts_dir: Directory for checkpoints, config, and history.
        run_name: MLflow run name.
        tracking_uri: MLflow tracking URI, or a SQLite database path.
        parameter_groups: Builds optimizer parameter groups from the
            model and optimization spec. `None` puts every parameter in
            one group at `config.optimization.learning_rate`.
        soundfont_path: SoundFont override; defaults to
            `SCRIBR_SOUNDFONT`. Ignored when `synthesizer_factory` is
            given.
        data_root: Dataset root override, for tests and non-default
            checkouts.
        train_examples: Fixed training records, bypassing `load_examples`.
            Useful for comparisons that must share an exact nested subset.
        validation_examples: Fixed validation records, bypassing
            `load_examples`. The same records can be shared by every arm.
        device: Device override; defaults to `config.optimization.device`.
        synthesizer_factory: Per-instrument synthesizer factory, for
            tests and other dependency injection. Loss loaders use
            `config.training_instruments`; transcription scoring uses
            `config.evaluation_instruments`.
        cache_features: Reuse synthesized features and targets in the
            training and validation loaders. Intended for tiny repeated
            subsets; persistent workers retain their own caches.
        stop_early: Called with each completed metric-epoch record after
            logging and checkpointing. Training stops when it returns
            `True`.

    Returns:
        The run name, artifact paths, best metric, and epoch history.

    Raises:
        ValueError: If no SoundFont is configured and no factory is
            injected.
    """
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)

    resolved_device = resolve_device(device or config.optimization.device)
    torch.manual_seed(config.optimization.seed)

    train_examples = (
        list(train_examples)
        if train_examples is not None
        else load_examples(config.dataset, root=data_root)
    )
    validation_examples = (
        list(validation_examples)
        if validation_examples is not None
        else load_examples(config.validation, root=data_root)
    )
    features = build_features(config.features)
    model = build_model(config.model, config.features)
    model.to(resolved_device)

    factory = (
        synthesizer_factory
        if synthesizer_factory is not None
        else default_synthesizer_factory(config, soundfont_path)
    )

    train_loader = _make_loader(
        train_examples,
        factory,
        features,
        config.training_instruments,
        config,
        shuffle=True,
        num_workers=config.dataset.num_workers,
        cache=cache_features,
    )
    validation_loader = _make_loader(
        validation_examples,
        factory,
        features,
        config.training_instruments,
        config,
        shuffle=False,
        num_workers=config.validation.num_workers,
        cache=cache_features,
    )

    optimizer = _make_optimizer(
        model,
        config.optimization,
        parameter_groups,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.optimization.epochs,
        eta_min=config.optimization.min_learning_rate,
    )

    history: list[dict[str, Any]] = []
    best_metric = float("-inf")
    best_epoch = 0
    best_checkpoint = artifacts / "best.pt"
    last_checkpoint = artifacts / "last.pt"
    global_step = 0

    loss_weight: _LossWeight = None
    primary_instrument = config.optimization.primary_instrument

    if config.optimization.class_weights:
        if config.model.get("output_encoding") == "factorized":
            loss_weight = factorized_class_weights(
                train_examples,
                power=config.optimization.class_weight_power,
            ).to(resolved_device)
        else:
            loss_weight = class_weights(
                train_examples,
                power=config.optimization.class_weight_power,
            ).to(resolved_device)

    metric_label = (
        f"{primary_instrument}/F-measure_no_offset"
        if primary_instrument is not None
        else "F-measure_no_offset"
    )
    tags = {
        "device": str(resolved_device),
        "training_instruments": ",".join(
            instrument.value for instrument in config.training_instruments
        ),
        "metric": metric_label,
        "dataset.subset_sha256": subset_fingerprint(train_examples),
        "validation.subset_sha256": subset_fingerprint(validation_examples),
        **git_metadata(),
    }

    with start_run(
        EXPERIMENT,
        run_name=run_name,
        tracking_uri=tracking_uri,
        tags=tags,
    ):
        log_params(flatten_config(config.to_dict()))

        for epoch in range(1, config.optimization.epochs + 1):
            started = time.perf_counter()
            model.train()
            train_metrics, global_step = _train_epoch(
                model,
                train_loader,
                optimizer,
                resolved_device,
                config.optimization,
                start_step=global_step,
                loss_weight=loss_weight,
            )
            scheduler.step()

            val_metrics = _validation_metrics(
                model, validation_loader, resolved_device
            )
            val_loss = val_metrics["val/loss"]
            epoch_seconds = time.perf_counter() - started

            record = {
                "epoch": epoch,
                "step": global_step,
                **train_metrics,
                "epoch_seconds": epoch_seconds,
                **val_metrics,
            }
            metrics = {
                **train_metrics,
                "epoch_seconds": epoch_seconds,
                **val_metrics,
            }

            evaluate_metrics = _should_evaluate_metrics(
                epoch, config.optimization
            )

            if evaluate_metrics:
                evaluation = run_evaluation(
                    model,
                    features,
                    resolved_device,
                    validation_examples[: config.optimization.metric_examples],
                    config,
                    factory,
                    batch_size=config.optimization.batch_size,
                    num_workers=config.validation.num_workers,
                )
                metrics.update(
                    {
                        f"val/{name}": score
                        for name, score in evaluation.metrics.items()
                    }
                )
                metrics.update(
                    {
                        f"val/{instrument}/F-measure_no_offset": grouped[
                            "F-measure_no_offset"
                        ]
                        for instrument, grouped in (
                            evaluation.grouped_metrics.items()
                        )
                    }
                )
                record["metrics"] = dict(evaluation.metrics)
                record["per_instrument"] = {
                    instrument: dict(grouped)
                    for instrument, grouped in (
                        evaluation.grouped_metrics.items()
                    )
                }

                if primary_instrument is None:
                    score = _best_metric_score(evaluation.metrics)
                else:
                    score = _best_metric_score(
                        evaluation.grouped_metrics[primary_instrument]
                    )

                if score > best_metric:
                    best_metric = score
                    best_epoch = epoch
                    _save_checkpoint(
                        best_checkpoint,
                        config,
                        model,
                        epoch=epoch,
                        val_loss=val_loss,
                        metric=score,
                    )

                train_evaluation = run_evaluation(
                    model,
                    features,
                    resolved_device,
                    train_examples[: config.optimization.metric_examples],
                    config,
                    factory,
                    batch_size=config.optimization.batch_size,
                    num_workers=config.dataset.num_workers,
                )
                train_f_measure = train_evaluation.metrics[
                    "F-measure_no_offset"
                ]
                metrics["train/F-measure_no_offset"] = train_f_measure
                record["train/F-measure_no_offset"] = train_f_measure

                model.train()

            log_metrics(metrics, step=global_step)
            history.append(record)
            _save_checkpoint(
                last_checkpoint,
                config,
                model,
                epoch=epoch,
                val_loss=val_loss,
                metric=None,
            )

            callback_stop = False
            if evaluate_metrics and stop_early is not None:
                callback_stop = stop_early(record)

            patience = config.optimization.early_stopping_patience
            validation_stop = (
                evaluate_metrics
                and patience is not None
                and epoch - best_epoch >= patience
            )

            if callback_stop or validation_stop:
                break

        config_path = artifacts / "config.json"
        config.save(config_path)
        history_path = artifacts / "history.json"
        write_json(history, history_path)

        log_artifact(config_path)
        log_artifact(history_path)
        log_artifact(best_checkpoint)

    return TrainingResult(
        run_name=run_name,
        artifacts_dir=artifacts,
        best_metric=best_metric,
        best_checkpoint=best_checkpoint,
        history=tuple(history),
    )


def flatten_config(
    data: Mapping[str, Any],
    prefix: str = "",
) -> dict[str, Any]:
    """Flatten nested configuration into dot-separated parameter
    names."""
    flat: dict[str, Any] = {}

    for key, value in data.items():
        name = f"{prefix}.{key}" if prefix else key

        if isinstance(value, Mapping):
            flat.update(flatten_config(value, name))
        else:
            flat[name] = value

    return flat


def resolve_device(requested: str) -> torch.device:
    """Resolve `"auto"` to MPS when available, otherwise CPU.

    Explicit `"mps"` and `"cuda"` requests fail when the backend is not
    available, instead of falling back silently to CPU.
    """
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is not available on this machine")

    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available on this machine")

    return torch.device(requested)


def _make_optimizer(
    model: nn.Module,
    optimization: OptimizationSpec,
    parameter_groups: ParameterGroups | None,
) -> torch.optim.Optimizer:
    groups = (
        parameter_groups(model, optimization)
        if parameter_groups is not None
        else model.parameters()
    )

    return torch.optim.AdamW(
        groups,
        lr=optimization.learning_rate,
        weight_decay=optimization.weight_decay,
    )


def _batch_loss(
    logits: _ModelOutput,
    targets: torch.Tensor,
    loss_weight: _LossWeight,
) -> _BatchLoss:
    if isinstance(logits, FactorizedLogits):
        return _factorized_batch_loss(logits, targets, loss_weight)

    if isinstance(loss_weight, FactorizedClassWeights):
        raise TypeError("joint logits require joint class weights")

    token_losses = F.cross_entropy(
        logits.transpose(1, 2), targets, reduction="none"
    )
    unweighted_sum = token_losses.sum()

    if loss_weight is None:
        objective_sum = unweighted_sum
        objective_weight = float(targets.numel())
    else:
        batch_weights = loss_weight[targets]
        objective_sum = (token_losses * batch_weights).sum()
        objective_weight = float(batch_weights.detach().sum())

    return _BatchLoss(
        objective=objective_sum / objective_weight,
        objective_sum=objective_sum,
        unweighted_sum=unweighted_sum,
        objective_weight=objective_weight,
        loss_count=targets.numel(),
        predictions=predicted_classes(logits),
    )


def _factorized_batch_loss(
    logits: FactorizedLogits,
    targets: torch.Tensor,
    loss_weight: _LossWeight,
) -> _BatchLoss:
    if loss_weight is not None and not isinstance(
        loss_weight, FactorizedClassWeights
    ):
        raise TypeError("factorized logits require factorized class weights")

    pitch_targets, state_targets = factorized_targets(targets)
    pitch_losses = F.cross_entropy(
        logits.pitch.transpose(1, 2),
        pitch_targets,
        reduction="none",
        ignore_index=PITCH_IGNORE_INDEX,
    )
    state_losses = F.cross_entropy(
        logits.state.transpose(1, 2),
        state_targets,
        reduction="none",
    )
    active_pitch = pitch_targets != PITCH_IGNORE_INDEX
    unweighted_sum = pitch_losses.sum() + state_losses.sum()
    loss_count = int(active_pitch.sum()) + targets.numel()

    if loss_weight is None:
        objective_sum = unweighted_sum
        objective_weight = float(loss_count)
    else:
        pitch_weights = (
            loss_weight.pitch[pitch_targets.clamp_min(0)] * active_pitch
        )
        state_weights = loss_weight.state[state_targets]
        objective_sum = (pitch_losses * pitch_weights).sum() + (
            state_losses * state_weights
        ).sum()
        objective_weight = float(
            (pitch_weights.sum() + state_weights.sum()).detach()
        )

    return _BatchLoss(
        objective=objective_sum / objective_weight,
        objective_sum=objective_sum,
        unweighted_sum=unweighted_sum,
        objective_weight=objective_weight,
        loss_count=loss_count,
        predictions=predicted_classes(logits),
    )


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    optimization: OptimizationSpec,
    *,
    start_step: int,
    loss_weight: _LossWeight,
) -> tuple[dict[str, float], int]:
    """Train for one epoch and return its metrics and final step.

    The weighted loss divides by the sum of the sample weights seen in
    the epoch, not by the token count, so the epoch mean stays exact
    when the loader shuffles examples. Factorized losses include both
    heads and ignore pitch targets at note-off steps.
    `train/loss_unweighted` drops the weights and is the counterpart of
    the unweighted `val/loss`.
    """
    weighted_total = 0.0
    weight_total = 0.0
    unweighted_total = 0.0
    loss_positions = 0
    correct = 0
    positions = 0
    step = start_step

    for batch_features, targets in loader:
        batch_features = batch_features.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_features)
        batch_loss = _batch_loss(logits, targets, loss_weight)
        batch_loss.objective.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), optimization.gradient_clip
        )
        optimizer.step()

        step += 1
        weighted_total += float(batch_loss.objective_sum.detach())
        weight_total += batch_loss.objective_weight
        unweighted_total += float(batch_loss.unweighted_sum.detach())
        loss_positions += batch_loss.loss_count
        correct += int(
            (batch_loss.predictions.detach() == targets).sum()
        )
        positions += targets.numel()

        if step % optimization.log_every_steps == 0:
            log_metrics(
                {
                    "train/loss": float(batch_loss.objective.detach()),
                    "train/loss_unweighted": float(
                        batch_loss.unweighted_sum.detach()
                    )
                    / batch_loss.loss_count,
                    "train/grad_norm": float(grad_norm),
                    "train/learning_rate": optimizer.param_groups[0]["lr"],
                },
                step=step,
            )

    if positions == 0:
        raise ValueError("training loader produced no examples")

    return (
        {
            "train/loss": weighted_total / weight_total,
            "train/loss_unweighted": unweighted_total / loss_positions,
            "train/token_accuracy": correct / positions,
        },
        step,
    )


def _validation_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Return validation metrics, including per-group token accuracy.

    The loss is unweighted even when training uses class weights, so
    `val/loss` means the same thing across weighted and unweighted runs.
    `train/loss_unweighted` follows the same convention.
    Pitch, hold, and note-off accuracy are logged separately because
    overall token accuracy hides a collapse to one class. For factorized
    models, loss averages both heads over their valid target positions.
    """
    model.eval()
    total_loss = 0.0
    loss_positions = 0
    correct = 0
    positions = 0
    group_correct: dict[str, int] = {}
    group_total: dict[str, int] = {}

    with torch.no_grad():
        for batch_features, targets in loader:
            batch_features = batch_features.to(device)
            targets = targets.to(device)

            logits = model(batch_features)
            batch_loss = _batch_loss(logits, targets, None)
            predictions = batch_loss.predictions

            total_loss += float(batch_loss.unweighted_sum)
            loss_positions += batch_loss.loss_count
            correct += int((predictions == targets).sum())
            positions += targets.numel()

            for name, mask in token_group_masks(targets):
                group_total[name] = group_total.get(name, 0) + int(
                    mask.sum()
                )
                group_correct[name] = group_correct.get(name, 0) + int(
                    (predictions[mask] == targets[mask]).sum()
                )

    if positions == 0:
        raise ValueError("validation loader produced no examples")

    metrics = {
        "val/loss": total_loss / loss_positions,
        "val/token_accuracy": correct / positions,
    }

    for name, total in group_total.items():
        if total:
            metrics[f"val/{name}_token_accuracy"] = group_correct[name] / total

    return metrics


def _make_loader(
    examples: Sequence[MelodyExample],
    factory: Callable[[Instrument], Synthesizer],
    features: FeatureExtractor,
    instruments: Sequence[Instrument],
    config: TrainingConfig,
    *,
    shuffle: bool,
    num_workers: int,
    cache: bool = False,
) -> DataLoader:
    dataset = RoundRobinMelodyDataset(
        examples,
        factory,
        features,
        instruments,
        cache=cache,
    )
    generator = torch.Generator()
    generator.manual_seed(config.optimization.seed)

    return DataLoader(
        dataset,
        batch_size=config.optimization.batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator if shuffle else None,
        persistent_workers=num_workers > 0,
    )


def _save_checkpoint(
    path: Path,
    config: TrainingConfig,
    model: nn.Module,
    *,
    epoch: int,
    val_loss: float,
    metric: float | None,
) -> None:
    torch.save(
        {
            "config": config.to_dict(),
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
            "metric": metric,
        },
        path,
    )


def _should_evaluate_metrics(
    epoch: int,
    optimization: OptimizationSpec,
) -> bool:
    return (
        epoch % optimization.metric_interval == 0
        or epoch == optimization.epochs
    )


def _best_metric_score(metrics: Mapping[str, float]) -> float:
    score = float(metrics.get("F-measure_no_offset", 0.0))

    return score if math.isfinite(score) else 0.0
