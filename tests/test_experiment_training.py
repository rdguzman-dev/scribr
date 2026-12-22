"""Tests for the deep learning training experiment infrastructure."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from mlflow.tracking import MlflowClient
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiments.common.scoring import ExperimentEvaluation
from experiments.common.spec import SynthesisSpec
from experiments.deep_learning.common import inference, training
from experiments.deep_learning.common.data import (
    RoundRobinMelodyDataset,
    default_synthesizer_factory,
    extend_indexed_subset,
    load_examples,
    load_indexed_examples,
    subset_fingerprint,
)
from experiments.deep_learning.common.inference import (
    run_evaluation,
    write_report,
)
from experiments.deep_learning.common.spec import (
    DataSpec,
    OptimizationSpec,
    TrainingConfig,
)
from experiments.deep_learning.common.training import (
    EXPERIMENT,
    _batch_loss,
    _make_optimizer,
    _train_epoch,
    flatten_config,
    resolve_device,
    train,
)
from experiments.deep_learning.logmel_cnn.ablation import (
    AblationArm,
    ArmResult,
    _winner,
    run_ablation,
    write_ablation_report,
)
from experiments.deep_learning.logmel_cnn.pipeline import (
    build_features,
    build_model,
)
from scribr.data import MelodyDataset
from scribr.data import dataset as dataset_module
from scribr.deep_learning.common import (
    HOLD_CLASS,
    NOTE_OFF_CLASS,
    NUM_CLASSES,
    NUM_PITCH_CLASSES,
    NUM_STATE_CLASSES,
    PITCH_IGNORE_INDEX,
    FactorizedClassWeights,
    FactorizedLogits,
    factorized_targets,
    token_to_class,
)
from scribr.deep_learning.logmel_cnn import FactorizedPitchSequenceCNN
from scribr.representation import STEPS_PER_MELODY, Melody, MelodyExample
from scribr.synthesis import Instrument


class FakeSynthesizer:
    """Deterministic tone renderer that needs no SoundFont."""

    def __init__(
        self,
        sample_rate: int = 22_050,
        tempo: float = 120.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.tempo = tempo

    def synthesize(self, melody: Melody) -> np.ndarray:
        if melody.notes:
            seconds = melody.duration * 60.0 / self.tempo
            pitch = melody.notes[0].pitch
        else:
            seconds = 0.25
            pitch = 60

        frames = max(1, round(seconds * self.sample_rate))
        time = np.arange(frames, dtype=np.float32) / self.sample_rate
        frequency = 440.0 * 2.0 ** ((pitch - 69) / 12.0)

        return (0.1 * np.sin(2 * np.pi * frequency * time)).astype(
            np.float32
        )


def fake_factory(instrument: Instrument) -> FakeSynthesizer:
    return FakeSynthesizer()


class InstrumentRecordingFactory:
    """Record which instruments get a synthesizer and which ones run."""

    def __init__(self) -> None:
        self.created: list[Instrument] = []
        self.calls: list[Instrument] = []

    def __call__(self, instrument: Instrument) -> FakeSynthesizer:
        self.created.append(instrument)
        factory = self

        class RecordingSynthesizer(FakeSynthesizer):
            def synthesize(self, melody: Melody) -> np.ndarray:
                factory.calls.append(instrument)

                return super().synthesize(melody)

        return RecordingSynthesizer()


def tiny_config() -> TrainingConfig:
    return TrainingConfig(
        name="test_run",
        training_instruments=(Instrument.PIANO, Instrument.VIOLIN),
        evaluation_instruments=(Instrument.PIANO, Instrument.VIOLIN),
        dataset=DataSpec(
            split="train", max_examples=8, seed=7, num_workers=0
        ),
        validation=DataSpec(
            split="validation", max_examples=4, seed=7, num_workers=0
        ),
        synthesis=SynthesisSpec(
            sample_rate=22_050,
            tempo=120.0,
            velocity=80,
            gain=1.0,
            release_tail_seconds=0.5,
        ),
        features={
            "sample_rate": 22_050,
            "n_fft": 256,
            "hop_length": 64,
            "n_mels": 16,
            "f_min": 27.5,
            "f_max": 8_000.0,
            "top_db": 80.0,
            "num_frames": 32,
        },
        model={"channels": [4, 8], "dropout": 0.0},
        optimization=OptimizationSpec(
            seed=7,
            batch_size=2,
            epochs=1,
            learning_rate=0.001,
            weight_decay=0.0,
            min_learning_rate=0.0001,
            gradient_clip=1.0,
            log_every_steps=1,
            metric_examples=2,
            metric_interval=1,
            device="cpu",
        ),
    )


def test_config_round_trips_through_json(tmp_path: Path) -> None:
    config = tiny_config()
    path = tmp_path / "config.json"

    config.save(path)

    assert TrainingConfig.load(path) == config


def test_config_round_trips_with_shard_bounds(tmp_path: Path) -> None:
    config = replace(
        tiny_config(),
        dataset=replace(tiny_config().dataset, max_shards=1),
        validation=replace(tiny_config().validation, max_shards=2),
    )
    path = tmp_path / "config.json"

    config.save(path)

    assert TrainingConfig.load(path) == config
    assert json.loads(path.read_text())["dataset"]["max_shards"] == 1


def test_config_defaults_missing_sampling_fields_for_old_checkpoints() -> None:
    data = tiny_config().to_dict()

    for section in ("dataset", "validation"):
        data[section].pop("seed")
        data[section].pop("max_shards")

    config = TrainingConfig.from_dict(data)

    assert config.dataset.seed == 42
    assert config.validation.seed == 42
    assert config.dataset.max_shards is None
    assert config.validation.max_shards is None


def test_config_round_trips_with_early_stopping(tmp_path: Path) -> None:
    config = replace(
        tiny_config(),
        optimization=replace(
            tiny_config().optimization, early_stopping_patience=3
        ),
    )
    path = tmp_path / "config.json"

    config.save(path)

    assert TrainingConfig.load(path) == config
    assert json.loads(path.read_text())["optimization"][
        "early_stopping_patience"
    ] == 3


def test_config_defaults_early_stopping_for_old_checkpoints() -> None:
    data = tiny_config().to_dict()
    data["optimization"].pop("early_stopping_patience")

    config = TrainingConfig.from_dict(data)

    assert config.optimization.early_stopping_patience is None


def test_config_round_trips_with_head_learning_rate(tmp_path: Path) -> None:
    config = tiny_config()
    config = replace(
        config,
        optimization=replace(
            config.optimization,
            head_learning_rate=0.01,
        ),
    )
    path = tmp_path / "config.json"

    config.save(path)

    assert TrainingConfig.load(path) == config


def test_config_loads_legacy_single_training_instrument() -> None:
    data = tiny_config().to_dict()
    data.pop("training_instruments")
    data["instrument"] = "piano"

    config = TrainingConfig.from_dict(data)

    assert config.training_instruments == (Instrument.PIANO,)


def test_training_config_requires_an_instrument() -> None:
    config = tiny_config()

    with pytest.raises(ValueError, match="training instrument"):
        replace(config, training_instruments=())


@pytest.mark.parametrize(
    "build",
    [
        lambda: DataSpec(split="bogus"),
        lambda: DataSpec(max_examples=0),
        lambda: DataSpec(seed=-1),
        lambda: DataSpec(num_workers=-1),
        lambda: DataSpec(max_shards=0),
        lambda: OptimizationSpec(epochs=0),
        lambda: OptimizationSpec(head_learning_rate=0.0),
        lambda: OptimizationSpec(head_learning_rate=-0.1),
        lambda: OptimizationSpec(metric_examples=0),
        lambda: OptimizationSpec(metric_interval=0),
        lambda: OptimizationSpec(early_stopping_patience=0),
        lambda: OptimizationSpec(early_stopping_patience=-1),
        lambda: OptimizationSpec(class_weight_power=-0.1),
        lambda: OptimizationSpec(class_weight_power=1.1),
        lambda: OptimizationSpec(primary_instrument=""),
        lambda: OptimizationSpec(device=""),
    ],
)
def test_invalid_config_values_raise(build) -> None:
    with pytest.raises(ValueError):
        build()


def test_primary_instrument_must_be_evaluated() -> None:
    config = tiny_config()

    with pytest.raises(ValueError):
        replace(
            config,
            optimization=replace(
                config.optimization,
                primary_instrument="acoustic_guitar",
            ),
        )


def test_mismatched_sample_rates_are_rejected() -> None:
    config = tiny_config()

    with pytest.raises(ValueError, match="sample_rate"):
        replace(
            config,
            synthesis=replace(config.synthesis, sample_rate=16_000),
        )

    with pytest.raises(ValueError, match="sample_rate"):
        replace(
            config,
            features={**config.features, "sample_rate": 16_000},
        )


def test_flatten_config_uses_dot_separated_names() -> None:
    flat = flatten_config(
        {"name": "run", "model": {"dropout": 0.1, "head": {"size": 2}}}
    )

    assert flat == {
        "name": "run",
        "model.dropout": 0.1,
        "model.head.size": 2,
    }


def test_make_optimizer_uses_parameter_group_rates() -> None:
    model = nn.Linear(2, 2)
    optimization = OptimizationSpec(
        learning_rate=0.0001,
        head_learning_rate=0.001,
    )

    def groups(
        model: nn.Module,
        optimization: OptimizationSpec,
    ) -> list[dict[str, object]]:
        return [
            {"params": list(model.parameters()), "lr": 0.01},
        ]

    optimizer = _make_optimizer(model, optimization, groups)

    assert optimizer.param_groups[0]["lr"] == 0.01


def test_make_optimizer_defaults_to_one_group() -> None:
    model = nn.Linear(2, 2)
    optimization = OptimizationSpec(learning_rate=0.01)

    optimizer = _make_optimizer(model, optimization, None)

    assert len(optimizer.param_groups) == 1
    assert optimizer.param_groups[0]["lr"] == 0.01


def test_subset_fingerprint_is_stable_and_sensitive(
    data_root: Path,
) -> None:
    examples = load_examples(
        DataSpec(split="test", max_examples=4, seed=7, num_workers=0),
        root=data_root,
    )

    assert subset_fingerprint(examples) == subset_fingerprint(examples)
    assert subset_fingerprint(examples[:-1]) != subset_fingerprint(examples)


def test_round_robin_dataset_uses_each_training_instrument(
    data_root: Path,
) -> None:
    config = tiny_config()
    examples = load_examples(
        DataSpec(split="train", max_examples=4, seed=7, num_workers=0),
        root=data_root,
    )
    factory = InstrumentRecordingFactory()
    dataset = RoundRobinMelodyDataset(
        examples,
        factory,
        build_features(config.features),
        config.training_instruments,
    )

    for index in range(len(dataset)):
        dataset[index]

    assert factory.created == [Instrument.PIANO, Instrument.VIOLIN]
    assert factory.calls == [
        Instrument.PIANO,
        Instrument.VIOLIN,
        Instrument.PIANO,
        Instrument.VIOLIN,
    ]


@pytest.mark.parametrize(("cache", "expected_calls"), [(False, 2), (True, 1)])
def test_round_robin_dataset_optionally_caches_features(
    data_root: Path,
    cache: bool,
    expected_calls: int,
) -> None:
    config = tiny_config()
    examples = load_examples(
        DataSpec(split="train", max_examples=1, seed=7, num_workers=0),
        root=data_root,
    )
    factory = InstrumentRecordingFactory()
    dataset = RoundRobinMelodyDataset(
        examples,
        factory,
        build_features(config.features),
        (Instrument.PIANO,),
        cache=cache,
    )

    first = dataset[0]
    second = dataset[0]

    assert len(factory.calls) == expected_calls
    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])


def test_load_examples_samples_the_whole_split(data_root: Path) -> None:
    ordered = list(MelodyDataset(split="train", root=data_root))
    spec = DataSpec(
        split="train", max_examples=4, seed=42, num_workers=0
    )

    first = load_examples(spec, root=data_root)
    second = load_examples(spec, root=data_root)
    other = load_examples(replace(spec, seed=43), root=data_root)

    first_pitches = [example.pitch_sequence for example in first]
    ordered_pitches = [
        example.pitch_sequence for example in ordered[:4]
    ]

    assert first_pitches == [
        example.pitch_sequence for example in second
    ]
    assert first_pitches != [
        example.pitch_sequence for example in other
    ]
    assert first_pitches != ordered_pitches

    nonbinding = load_examples(
        replace(spec, max_shards=2), root=data_root
    )
    assert first_pitches == [
        example.pitch_sequence for example in nonbinding
    ]
    assert subset_fingerprint(first) == subset_fingerprint(nonbinding)


def test_indexed_subset_extension_preserves_the_exact_small_draw(
    data_root: Path,
) -> None:
    spec = DataSpec(
        split="train", max_examples=4, seed=42, num_workers=0
    )
    small = load_indexed_examples(spec, root=data_root)
    large = extend_indexed_subset(small, 8, root=data_root)

    assert small.examples == load_examples(spec, root=data_root)
    assert large.examples[:4] == small.examples
    assert len(large.examples) == 8
    assert len({index for index, _ in large.items}) == 8

    with pytest.raises(ValueError, match="must exceed"):
        extend_indexed_subset(small, 4, root=data_root)


def test_load_examples_reads_only_the_bounded_shard_subset(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[Path] = []
    real_reader = dataset_module.TFRecordDataset

    def tracking_reader(
        path: str, *args: object, **kwargs: object
    ) -> object:
        opened.append(Path(path))
        return real_reader(path, *args, **kwargs)

    monkeypatch.setattr(
        dataset_module, "TFRecordDataset", tracking_reader
    )
    spec = DataSpec(
        split="train",
        max_examples=4,
        seed=42,
        num_workers=0,
        max_shards=1,
    )

    first = load_examples(spec, root=data_root)
    first_opened = opened.copy()
    opened.clear()
    second = load_examples(spec, root=data_root)

    assert len(first) == 4
    assert len(first_opened) == 1
    assert opened == first_opened
    assert first == second
    assert subset_fingerprint(first) == subset_fingerprint(second)

    opened.clear()
    load_examples(replace(spec, seed=0), root=data_root)
    assert opened != first_opened
    assert len(opened) == 1

    opened.clear()
    with pytest.raises(ValueError, match="contains only"):
        load_examples(replace(spec, max_examples=12), root=data_root)
    assert opened == first_opened


def test_load_examples_rejects_a_short_split(data_root: Path) -> None:
    with pytest.raises(ValueError, match="contains only 4 item"):
        load_examples(
            DataSpec(
                split="test", max_examples=5, seed=42, num_workers=0
            ),
            root=data_root,
        )



def test_default_synthesizer_factory_binds_soundfont_and_synthesis(
    tmp_path: Path,
) -> None:
    config = tiny_config()
    soundfont = tmp_path / "test.sf2"

    factory = default_synthesizer_factory(config, soundfont)

    assert factory.soundfont_path == soundfont
    assert factory.synthesis == config.synthesis


def test_resolve_device_accepts_cpu() -> None:
    assert resolve_device("cpu") == torch.device("cpu")


class FixedLogits(nn.Module):
    """Select a fixed logit row using the index in the first feature."""

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.logits = nn.Parameter(logits)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.logits[features[:, 0].long()]


@pytest.mark.parametrize("use_class_weights", [False, True])
def test_train_epoch_aggregates_losses_over_tokens(
    use_class_weights: bool,
) -> None:
    torch.manual_seed(0)
    steps, classes = 4, 5
    logits = torch.randn(5, steps, classes)
    targets = torch.tensor(
        [
            [0, 1, 2, 3],
            [1, 2, 3, 4],
            [0, 2, 4, 1],
            [3, 0, 1, 4],
            [2, 3, 0, 1],
        ]
    )
    loss_weight = (
        torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        if use_class_weights
        else None
    )
    model = FixedLogits(logits)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    dataset = TensorDataset(
        torch.arange(5, dtype=torch.float32).unsqueeze(1), targets
    )
    loader = DataLoader(dataset, batch_size=2, shuffle=False)

    metrics, step = _train_epoch(
        model,
        loader,
        optimizer,
        torch.device("cpu"),
        OptimizationSpec(epochs=1, log_every_steps=100),
        start_step=0,
        loss_weight=loss_weight,
    )

    token_losses = F.cross_entropy(
        logits.transpose(1, 2), targets, reduction="none"
    )

    if loss_weight is None:
        expected_loss = float(token_losses.mean())
    else:
        train_weights = loss_weight[targets]
        expected_loss = float(
            (token_losses * train_weights).sum() / train_weights.sum()
        )

    expected_unweighted = float(token_losses.mean())
    expected_accuracy = float((logits.argmax(-1) == targets).float().mean())

    assert step == 3
    assert metrics["train/loss"] == pytest.approx(expected_loss, abs=1e-6)
    assert metrics["train/loss_unweighted"] == pytest.approx(
        expected_unweighted, abs=1e-6
    )
    assert metrics["train/token_accuracy"] == pytest.approx(
        expected_accuracy, abs=1e-6
    )


def test_factorized_batch_loss_ignores_note_off_pitch() -> None:
    targets = torch.tensor(
        [[token_to_class(60), HOLD_CLASS, NOTE_OFF_CLASS]]
    )
    logits = FactorizedLogits(
        pitch=torch.randn(1, 3, NUM_PITCH_CLASSES),
        state=torch.randn(1, 3, NUM_STATE_CLASSES),
    )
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
    expected = float(pitch_losses.sum() + state_losses.sum()) / 5

    unweighted = _batch_loss(logits, targets, None)
    ones = FactorizedClassWeights(
        pitch=torch.ones(NUM_PITCH_CLASSES),
        state=torch.ones(NUM_STATE_CLASSES),
    )
    weighted = _batch_loss(logits, targets, ones)

    assert unweighted.loss_count == 5
    assert float(unweighted.objective) == pytest.approx(expected)
    assert float(weighted.objective) == pytest.approx(expected)
    assert weighted.objective_weight == 5.0


def test_train_logs_run_and_writes_artifacts(
    tmp_path: Path,
    data_root: Path,
) -> None:
    config = tiny_config()
    tracking_uri = tmp_path / "mlflow.db"
    artifacts_dir = tmp_path / "artifacts"

    result = train(
        config,
        build_features=build_features,
        build_model=build_model,
        artifacts_dir=artifacts_dir,
        run_name="unit",
        tracking_uri=tracking_uri,
        data_root=data_root,
        device="cpu",
        synthesizer_factory=fake_factory,
    )

    assert (artifacts_dir / "best.pt").is_file()
    assert (artifacts_dir / "last.pt").is_file()
    assert (artifacts_dir / "config.json").is_file()
    assert (artifacts_dir / "history.json").is_file()
    assert len(result.history) == 1
    assert "val/loss" in result.history[0]
    assert "train/loss_unweighted" in result.history[0]
    assert "train/F-measure_no_offset" in result.history[0]

    payload = torch.load(
        result.best_checkpoint, map_location="cpu", weights_only=True
    )

    assert payload["config"]["name"] == "test_run"
    assert payload["epoch"] == 1
    assert payload["metric"] is not None

    client = MlflowClient(tracking_uri=f"sqlite:///{tracking_uri}")
    experiment = client.get_experiment_by_name(EXPERIMENT)

    assert experiment is not None

    runs = client.search_runs(experiment_ids=[experiment.experiment_id])

    assert len(runs) == 1
    run = runs[0]

    assert run.data.tags["training_instruments"] == "piano,violin"
    assert run.data.tags["device"] == "cpu"
    assert run.data.tags["dataset.subset_sha256"] == subset_fingerprint(
        load_examples(config.dataset, root=data_root)
    )
    assert run.data.tags["validation.subset_sha256"] == subset_fingerprint(
        load_examples(config.validation, root=data_root)
    )
    assert run.data.params["model.channels"] == "[4, 8]"
    assert run.data.params["optimization.learning_rate"] == "0.001"
    assert "val/loss" in run.data.metrics
    assert "train/loss" in run.data.metrics
    assert "train/loss_unweighted" in run.data.metrics
    assert "train/F-measure_no_offset" in run.data.metrics
    assert "val/F-measure_no_offset" in run.data.metrics
    assert "val/piano/F-measure_no_offset" in run.data.metrics
    assert len(client.list_artifacts(run.info.run_id)) == 3


def test_train_selects_checkpoint_on_primary_instrument(
    tmp_path: Path,
    data_root: Path,
) -> None:
    config = tiny_config()
    config = replace(
        config,
        optimization=replace(
            config.optimization,
            primary_instrument="piano",
        ),
    )
    tracking_uri = tmp_path / "mlflow.db"

    result = train(
        config,
        build_features=build_features,
        build_model=build_model,
        artifacts_dir=tmp_path / "artifacts",
        run_name="primary",
        tracking_uri=tracking_uri,
        data_root=data_root,
        device="cpu",
        synthesizer_factory=fake_factory,
    )
    payload = torch.load(
        result.best_checkpoint, map_location="cpu", weights_only=True
    )
    piano_scores = [
        record["per_instrument"]["piano"]["F-measure_no_offset"]
        for record in result.history
        if "per_instrument" in record
    ]

    assert payload["metric"] == pytest.approx(max(piano_scores))

    client = MlflowClient(tracking_uri=f"sqlite:///{tracking_uri}")
    experiment = client.get_experiment_by_name(EXPERIMENT)

    assert experiment is not None

    runs = client.search_runs(experiment_ids=[experiment.experiment_id])

    assert runs[0].data.tags["metric"] == "piano/F-measure_no_offset"


class StubFeatures:
    """Feature extractor with a fixed rectangular output."""

    sample_rate = 22_050

    def __init__(self, n_features: int = 4, num_frames: int = 4) -> None:
        self.n_features = n_features
        self.num_frames = num_frames

    def spectrogram(self, audio):
        return torch.zeros(self.n_features, 1)

    def __call__(self, audio):
        return torch.zeros(self.n_features, self.num_frames)


class StubModel(nn.Module):
    """Architecture-independent stand-in that predicts constant logits."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, NUM_CLASSES)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logits = self.linear(features.mean(dim=-1))

        return logits.unsqueeze(1).expand(-1, STEPS_PER_MELODY, -1)


def test_train_accepts_substituted_builders(
    tmp_path: Path,
    data_root: Path,
) -> None:
    config = replace(
        tiny_config(),
        features={"sample_rate": 22_050, "n_mels": 4},
        model={"hidden": 4},
    )

    result = train(
        config,
        build_features=lambda spec: StubFeatures(),
        build_model=lambda spec, features: StubModel(),
        artifacts_dir=tmp_path / "artifacts",
        run_name="stub",
        tracking_uri=tmp_path / "mlflow.db",
        data_root=data_root,
        device="cpu",
        synthesizer_factory=fake_factory,
    )

    assert result.best_checkpoint.is_file()


def test_train_factorized_model_end_to_end(
    tmp_path: Path,
    data_root: Path,
) -> None:
    base = tiny_config()
    config = replace(
        base,
        model={**base.model, "output_encoding": "factorized"},
    )

    result = train(
        config,
        build_features=build_features,
        build_model=build_model,
        artifacts_dir=tmp_path / "artifacts",
        run_name="factorized",
        tracking_uri=tmp_path / "mlflow.db",
        data_root=data_root,
        device="cpu",
        synthesizer_factory=fake_factory,
    )

    assert "val/loss" in result.history[0]
    assert "F-measure_no_offset" in result.history[0]["metrics"]
    assert "F-measure" in result.history[0]["metrics"]
    payload = torch.load(
        result.best_checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    assert payload["config"]["model"]["output_encoding"] == "factorized"
    model = build_model(
        payload["config"]["model"],
        payload["config"]["features"],
    )
    assert isinstance(model, FactorizedPitchSequenceCNN)
    model.load_state_dict(payload["model_state_dict"])


def test_train_stop_early_runs_only_after_metric_epochs(
    tmp_path: Path,
    data_root: Path,
) -> None:
    base = tiny_config()
    config = replace(
        base,
        features={"sample_rate": 22_050, "n_mels": 4},
        model={"hidden": 4},
        optimization=replace(
            base.optimization,
            epochs=3,
            metric_interval=2,
        ),
    )
    callback_epochs: list[int] = []

    def stop_at_second_epoch(record: Mapping[str, Any]) -> bool:
        callback_epochs.append(int(record["epoch"]))
        return True

    result = train(
        config,
        build_features=lambda spec: StubFeatures(),
        build_model=lambda spec, features: StubModel(),
        artifacts_dir=tmp_path / "artifacts",
        run_name="early-stop",
        tracking_uri=tmp_path / "mlflow.db",
        data_root=data_root,
        device="cpu",
        synthesizer_factory=fake_factory,
        stop_early=stop_at_second_epoch,
    )

    assert callback_epochs == [2]
    assert [record["epoch"] for record in result.history] == [1, 2]
    payload = torch.load(
        tmp_path / "artifacts" / "last.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert payload["epoch"] == 2
    assert result.best_checkpoint.is_file()


def test_train_early_stops_on_validation_f_with_planned_cosine_schedule(
    tmp_path: Path,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = tiny_config()
    config = replace(
        base,
        features={"sample_rate": 22_050, "n_mels": 4},
        model={"hidden": 4},
        optimization=replace(
            base.optimization,
            epochs=8,
            early_stopping_patience=2,
        ),
    )
    train_subset = load_examples(config.dataset, root=data_root)
    validation_subset = load_examples(config.validation, root=data_root)
    validation_scores = iter([0.1, 0.2, 0.15, 0.25, 0.2, 0.2])
    scheduler_periods: list[int] = []
    real_scheduler = training.torch.optim.lr_scheduler.CosineAnnealingLR

    def tracking_scheduler(*args: Any, **kwargs: Any) -> Any:
        scheduler_periods.append(kwargs["T_max"])
        return real_scheduler(*args, **kwargs)

    def fake_run_evaluation(
        _model: nn.Module,
        _features: Any,
        _device: torch.device,
        examples: Sequence[MelodyExample],
        evaluation_config: TrainingConfig,
        _synthesizer_factory: Any,
        **_kwargs: Any,
    ) -> ExperimentEvaluation:
        is_validation = tuple(examples) == tuple(
            validation_subset[: config.optimization.metric_examples]
        )
        score = next(validation_scores) if is_validation else 0.99
        return ExperimentEvaluation(
            per_example=(),
            metrics={"F-measure_no_offset": score},
            grouped_metrics={
                instrument.value: {"F-measure_no_offset": score}
                for instrument in evaluation_config.evaluation_instruments
            },
            tempo=evaluation_config.synthesis.tempo,
            metric_options={},
        )

    def fail_load(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("fixed subsets should bypass dataset loading")

    monkeypatch.setattr(
        training.torch.optim.lr_scheduler,
        "CosineAnnealingLR",
        tracking_scheduler,
    )
    monkeypatch.setattr(training, "run_evaluation", fake_run_evaluation)
    monkeypatch.setattr(training, "load_examples", fail_load)

    result = train(
        config,
        build_features=lambda spec: StubFeatures(),
        build_model=lambda spec, features: StubModel(),
        artifacts_dir=tmp_path / "artifacts",
        run_name="validation-early-stop",
        tracking_uri=tmp_path / "mlflow.db",
        train_examples=train_subset,
        validation_examples=validation_subset,
        device="cpu",
        synthesizer_factory=fake_factory,
    )

    assert [record["epoch"] for record in result.history] == [1, 2, 3, 4, 5, 6]
    assert result.best_metric == 0.25
    assert scheduler_periods == [8]
    payload = torch.load(
        result.best_checkpoint, map_location="cpu", weights_only=True
    )
    assert payload["epoch"] == 4
    assert payload["metric"] == 0.25


@pytest.mark.parametrize("metric_examples", [2, 4])
def test_train_scores_fixed_subsets_on_metric_epochs(
    tmp_path: Path,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    metric_examples: int,
) -> None:
    base = tiny_config()
    config = replace(
        base,
        dataset=replace(base.dataset, max_examples=4),
        validation=replace(base.validation, max_examples=4),
        features={"sample_rate": 22_050, "n_mels": 4},
        model={"hidden": 4},
        optimization=replace(
            base.optimization,
            batch_size=2,
            epochs=4,
            metric_examples=metric_examples,
            metric_interval=2,
        ),
    )
    train_subset = tuple(
        load_examples(config.dataset, root=data_root)[:metric_examples]
    )
    validation_subset = tuple(
        load_examples(config.validation, root=data_root)[:metric_examples]
    )
    assert train_subset != validation_subset
    calls: list[tuple[str, tuple[MelodyExample, ...]]] = []

    def fake_run_evaluation(
        _model: nn.Module,
        _features: Any,
        _device: torch.device,
        examples: Sequence[MelodyExample],
        config: TrainingConfig,
        _synthesizer_factory: Any,
        **_kwargs: Any,
    ) -> ExperimentEvaluation:
        examples = tuple(examples)

        if examples == train_subset:
            split = "train"
            score = 0.75
        elif examples == validation_subset:
            split = "validation"
            score = 0.25
        else:
            raise AssertionError("evaluation used an unexpected subset")

        calls.append((split, examples))

        return ExperimentEvaluation(
            per_example=(),
            metrics={"F-measure_no_offset": score},
            grouped_metrics={
                instrument.value: {"F-measure_no_offset": score}
                for instrument in config.evaluation_instruments
            },
            tempo=config.synthesis.tempo,
            metric_options={},
        )

    monkeypatch.setattr(training, "run_evaluation", fake_run_evaluation)

    result = train(
        config,
        build_features=lambda spec: StubFeatures(),
        build_model=lambda spec, features: StubModel(),
        artifacts_dir=tmp_path / "artifacts",
        run_name="training-metric",
        tracking_uri=tmp_path / "mlflow.db",
        data_root=data_root,
        device="cpu",
        synthesizer_factory=fake_factory,
    )

    train_calls = [examples for split, examples in calls if split == "train"]
    validation_calls = [
        examples for split, examples in calls if split == "validation"
    ]
    assert train_calls == [train_subset, train_subset]
    assert validation_calls == [validation_subset, validation_subset]
    assert [
        record.get("train/F-measure_no_offset")
        for record in result.history
    ] == [None, 0.75, None, 0.75]
    assert [
        record.get("metrics", {}).get("F-measure_no_offset")
        for record in result.history
    ] == [None, 0.25, None, 0.25]
    assert result.best_metric == 0.25


def test_run_evaluation_writes_reports(
    tmp_path: Path,
    data_root: Path,
) -> None:
    config = tiny_config()
    features = build_features(config.features)
    model = build_model(config.model, config.features)
    examples = load_examples(
        DataSpec(split="test", max_examples=2, seed=7, num_workers=0),
        root=data_root,
    )

    evaluation = run_evaluation(
        model,
        features,
        torch.device("cpu"),
        examples,
        config,
        fake_factory,
        batch_size=2,
        num_workers=0,
    )

    json_path, markdown_path = write_report(
        evaluation,
        config,
        split="test",
        checkpoint="best.pt",
        device="cpu",
        artifacts_dir=tmp_path / "report",
    )

    data = json.loads(json_path.read_text(encoding="utf-8"))

    assert data["split"] == "test"
    assert data["metadata"]["num_examples"] == 4
    assert set(data["per_instrument"]) == {"piano", "violin"}
    assert "F-measure_no_offset" in data["overall"]
    markdown = markdown_path.read_text(encoding="utf-8")
    assert markdown.startswith("# test_run report (test)")
    assert "| Checkpoint | best.pt |" in markdown
    assert "| Device | cpu |" in markdown
    assert "| Offset ratio | 0.2 |" in markdown
    assert "| Offset min tolerance (s) | 0.05 |" in markdown
    assert "## Overall metrics" in markdown
    assert "## Per-instrument metrics" in markdown
    assert "## Examples" not in markdown


def test_run_evaluation_retries_without_workers_after_broken_pipe(
    monkeypatch: pytest.MonkeyPatch,
    data_root: Path,
) -> None:
    config = tiny_config()
    features = build_features(config.features)
    model = build_model(config.model, config.features)
    examples = load_examples(
        DataSpec(split="test", max_examples=2, seed=7, num_workers=0),
        root=data_root,
    )
    attempts: list[int] = []
    real_loader = inference.DataLoader

    def flaky_loader(*args: Any, **kwargs: Any) -> DataLoader:
        attempts.append(kwargs["num_workers"])

        if kwargs["num_workers"] > 0:
            raise BrokenPipeError(32, "Broken pipe")

        return real_loader(*args, **kwargs)

    monkeypatch.setattr(inference, "DataLoader", flaky_loader)

    with pytest.warns(RuntimeWarning, match="failed to start"):
        evaluation = run_evaluation(
            model,
            features,
            torch.device("cpu"),
            examples,
            config,
            fake_factory,
            batch_size=2,
            num_workers=2,
        )

    assert attempts == [2, 0, 2, 0]
    assert len(evaluation.per_example) == 4


def _arm_result(name: str, score: float) -> ArmResult:
    return ArmResult(
        arm=AblationArm(name=name, power=0.5),
        run_name=name,
        artifacts_dir=name,
        best_epoch=1,
        best_score=score,
        epoch_scores=((1, score),),
    )


def test_ablation_winner_reports_higher_score_and_ties() -> None:
    inverse = _arm_result("inverse", 0.2)
    tempered = _arm_result("tempered", 0.3)

    assert _winner((inverse, tempered)) == "tempered"
    assert _winner((inverse, _arm_result("tempered", 0.2))) == "tie"


def test_run_ablation_trains_both_arms_and_writes_report(
    tmp_path: Path,
    data_root: Path,
) -> None:
    config = tiny_config()
    ablation_dir = tmp_path / "ablation"

    result = run_ablation(
        config,
        artifacts_dir=ablation_dir,
        run_name="ab",
        tracking_uri=tmp_path / "mlflow.db",
        data_root=data_root,
        device="cpu",
        synthesizer_factory=fake_factory,
    )

    assert [arm.arm.name for arm in result.arms] == ["inverse", "tempered"]
    assert [arm.arm.power for arm in result.arms] == [1.0, 0.5]
    assert result.metric == "piano/F-measure_no_offset"
    assert result.winner in {"inverse", "tempered", "tie"}
    assert result.scores == {
        arm.arm.name: arm.best_score for arm in result.arms
    }

    for arm_result in result.arms:
        payload = torch.load(
            Path(arm_result.artifacts_dir) / "best.pt",
            map_location="cpu",
            weights_only=True,
        )
        arm_config = payload["config"]

        assert arm_result.epoch_scores
        assert (
            arm_config["optimization"]["class_weight_power"]
            == arm_result.arm.power
        )
        assert arm_config["optimization"]["early_stopping_patience"] is None
        assert arm_config["optimization"]["primary_instrument"] == "piano"

    json_path, markdown_path = write_ablation_report(
        result,
        artifacts_dir=ablation_dir,
        config=config,
    )
    data = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")

    assert data["primary_metric"] == "piano/F-measure_no_offset"
    assert [arm["name"] for arm in data["arms"]] == ["inverse", "tempered"]
    assert data["winner"] == result.winner
    assert "Winner:" in markdown
    assert "| Epoch | inverse | tempered |" in markdown
