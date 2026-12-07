"""Test checkpoint evaluation against a materialized manifest."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.common.materialize import Manifest, ManifestExample
from experiments.common.spec import (
    DatasetSpec,
    ExperimentSpec,
    SynthesisSpec,
)
from experiments.deep_learning.common import cli
from experiments.deep_learning.common.spec import (
    DataSpec,
    OptimizationSpec,
    TrainingConfig,
)
from experiments.deep_learning.logmel_cnn.pipeline import (
    build_features,
    build_model,
)
from scribr.representation import Melody, Note, melody_to_text
from scribr.synthesis import Instrument
from scribr.wav import write_wav


def _config() -> TrainingConfig:
    return TrainingConfig(
        name="manifest_test",
        training_instruments=(Instrument.PIANO,),
        evaluation_instruments=(Instrument.PIANO,),
        dataset=DataSpec(
            split="train", max_examples=1, seed=7, num_workers=0
        ),
        validation=DataSpec(
            split="validation", max_examples=1, seed=7, num_workers=0
        ),
        synthesis=SynthesisSpec(),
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
            batch_size=1,
            epochs=1,
            learning_rate=0.001,
            weight_decay=0.0,
            min_learning_rate=0.0001,
            gradient_clip=1.0,
            log_every_steps=1,
            metric_examples=1,
            metric_interval=1,
            device="cpu",
        ),
    )


def _manifest(directory: Path) -> Manifest:
    reference = Melody((Note(69, 0.0, 1.0),))
    sample_rate = 22_050
    samples = np.zeros(sample_rate, dtype=np.float32)
    wav = write_wav(samples, sample_rate, directory / "tone.wav")
    table = directory / "reference.txt"
    table.write_text(melody_to_text(reference), encoding="utf-8")
    spec = ExperimentSpec(
        experiment="human_baseline",
        dataset=DatasetSpec("test", 1),
        instruments=(Instrument.PIANO,),
        synthesis=SynthesisSpec(),
    )
    example = ManifestExample(
        id="000-piano",
        index=0,
        instrument=Instrument.PIANO,
        program=Instrument.PIANO.program,
        wav=wav.name,
        reference=table.name,
        wav_sha256=hashlib.sha256(wav.read_bytes()).hexdigest(),
        reference_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
        num_notes=1,
    )
    manifest = Manifest(
        experiment="human_baseline",
        soundfont_sha256=None,
        config=spec,
        examples=(example,),
    )
    manifest.save(directory / "manifest.json")

    return manifest


def test_evaluate_manifest_uses_recorded_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    features = build_features(config.features)
    model = build_model(config.model, config.features)
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {
            "config": config.to_dict(),
            "model_state_dict": model.state_dict(),
        },
        checkpoint,
    )
    source = tmp_path / "source"
    source.mkdir()
    manifest = _manifest(source)
    output = tmp_path / "report"

    def fail_load_examples(*args: object, **kwargs: object) -> None:
        raise AssertionError("manifest mode must not load a dataset split")

    monkeypatch.setattr(cli, "load_examples", fail_load_examples)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--checkpoint",
            str(checkpoint),
            "--manifest",
            str(source / "manifest.json"),
            "--artifacts-dir",
            str(output),
            "--tracking-uri",
            str(tmp_path / "mlflow.db"),
            "--device",
            "cpu",
        ],
    )

    cli.evaluate_main(build_features, build_model)

    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["split"] == "human_baseline"
    assert report["manifest"] == manifest.to_dict()
    assert report["metadata"]["num_examples"] == 1
