# Deep learning experiments

Each subdirectory is one model architecture built on the shared
infrastructure in `common/`:

- `common/spec.py` defines `TrainingConfig` with the training and
  evaluation instrument lists plus the training and validation
  `DataSpec`s. The `features` and `model` sections are plain mappings
  that the architecture's builders turn into objects.
- `common/data.py` draws seeded random dataset subsets, optionally
  bounded to a seeded shard subset, fingerprints them, supports exact
  nested subset extensions for controlled comparisons, builds the
  per-instrument synthesizer factory, and assigns training instruments
  round-robin.
- `common/training.py` owns the training loop, checkpointing, and MLflow
  logging, with opt-in feature caching, fixed-subset injection,
  validation-F early stopping, and metric-epoch early-stop callbacks for
  tiny diagnostic runs.
- `common/inference.py` scores checkpoints with `mir_eval` and writes
  `report.json` and `report.md`.
- `common/checkpoint.py` loads a checkpoint and rebuilds its config,
  feature extractor, and model.
- `common/cli.py` provides the shared `train` and `evaluate` entry
  points.

## Adding an architecture

1. Create `src/scribr/deep_learning/<architecture>/` for the model, next
   to `common/`, and export it from that sub-package's `__init__.py`.
   The model must map `(batch, n_features, time)` features to joint
   `(batch, steps, num_classes)` logits or to `FactorizedLogits` with
   separate pitch and note-state logits.
2. Create `experiments/deep_learning/<architecture>/` with a `pipeline.py`
   exposing two builders:

   ```python
   def build_features(spec: Mapping[str, Any]) -> FeatureExtractor:
       ...

   def build_model(
       spec: Mapping[str, Any], features: Mapping[str, Any]
   ) -> nn.Module:
       ...
   ```

3. Add a `config.json` with `features`, `model`, `dataset`,
   `validation`, `synthesis`, and `optimization` sections. The
   `logmel_cnn/config.json` is a complete example.
4. Add thin `train.py` and `evaluate.py` modules that pass the builders
   to `common.cli.train_main` and `common.cli.evaluate_main`, mirroring
   `logmel_cnn/`.
5. Add a `README.md` describing setup, the smoke run, and the full run.

The training loop, inference, reports, and MLflow logging come from
`common/`, so a new architecture only supplies its builders and config.

The shared loop supports the joint 90-class vocabulary and factorized
pitch/note-state outputs. Factorized targets propagate the active pitch
through `HOLD`, ignore pitch loss at `NOTE_OFF`, and combine both heads'
cross entropy over their valid targets. `predicted_classes` converts
either output type to joint classes for the existing dataset decoder and
pitch/hold/note-off accuracy groups. Another target encoding would need
its own hooks before reusing `common/training.py` and
`common/inference.py`.
