# Log-mel CNN

The first deep learning experiment. A small CNN reads log-mel
spectrograms of synthesized monophonic audio. Its default joint head
predicts one class per dataset step: a MIDI pitch, `HOLD`, or `NOTE_OFF`.
An experimental factorized head separates pitch identity from note state.
An optional one-layer bidirectional GRU adds context across the 64-step
features; the default `none` setting retains the convolutional baseline.
All variants decode with `decode_pitch_sequence` and score with the shared
`mir_eval` batch scorer, so results are comparable to the human baseline.

Training assigns `training_instruments` to examples round-robin, so the
model sees every configured timbre during each epoch. Evaluation renders
the same references with all four instruments, and the per-instrument
split shows where each one lands.

The default 690-frame input covers the 8-second melody at 120 BPM. The
0.5-second synthesis release tail is cropped before the model resamples
features onto the 64-step target grid.

Runs are tracked in a local MLflow SQLite store. Nothing leaves the
machine.

## Setup

Synthesis needs a SoundFont, same as the rest of Scribr:

```bash
export SCRIBR_SOUNDFONT=/path/to/GeneralUser-GS.sf2
```

## Smoke run

Before the full training run, check the pipeline with a couple of
minutes of work:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.train \
  --run-name logmel-cnn-smoke \
  --epochs 2 \
  --train-examples 1000 \
  --validation-examples 256
```

Artifacts land in `artifacts/<run name>/`: `best.pt`, `last.pt`,
`config.json`, and `history.json`. `best.pt` is the checkpoint with the
best validation `F-measure_no_offset`.

## Tiny-subset overfit gate

Run the reusable gate before architecture or data-scale comparisons:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.overfit
```

The gate draws 64 piano melodies from one seeded training shard (seed
42), trains with batch size 16 for up to 200 epochs, and disables dropout
and weight decay. It caches features across epochs and scores
transcription every five epochs. Training stops as soon as the final
model's unweighted loss on the same fixed subset is at most `0.05` and
training `F-measure_no_offset` is greater than zero. The validation
loader draws that same training subset to measure final-model loss; this
is not a generalization score.

The command exits zero on pass and non-zero on failure. It writes
`overfit.json` and `overfit.md` alongside the usual checkpoints,
`config.json`, and `history.json`, and logs a summary run to MLflow.
Use `--examples`, `--epochs`, or `--batch-size` to override the diagnostic
budget without changing the pass criteria.

A real CPU run on 2026-12-22 passed at epoch 55 with same-subset loss
`0.045938` and training `F-measure_no_offset` `0.993999`. The subset
SHA-256 was
`38b8d073dcc9b0f9470aba11be02a907f538fb1042c08b3614dca7dfbcd1aae8`.
If this gate fails, investigate target encoding, feature alignment, and
optimization before adding capacity or data.

## Training run

The committed `config.json` is the long training run: 10,000 training
melodies and 2,000 validation melodies, up to 100 epochs, AdamW with a
cosine schedule whose `T_max` is the planned 100 epochs. Training stops
after 20 epochs without improvement in the same validation
`F-measure_no_offset` used for checkpoint selection. Loss is logged every
epoch; validation and training transcription curves are logged every
metric epoch. Training and validation draw seeded random samples from
their whole splits instead of taking shard prefixes. Keep the validation
seed and size fixed so scores stay comparable between runs; changing
either selects a different validation sample.

For large splits, set `dataset.max_shards` or `validation.max_shards` in
the JSON config to cap the number of shards read. The seed selects a
reproducible random shard subset before the reservoir draw; records are
then sampled uniformly from only those shards. The selected shards must
contain at least `max_examples` records. Omit `max_shards` or set it to
`null` to retain the whole-split draw. The subset fingerprint still
covers the actual selected pitch sequences.

```bash
uv run python -m experiments.deep_learning.logmel_cnn.train
```

## Data-scale comparison

Compare data size against epochs at a fixed compute budget:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.scale
```

The default arms are 10,000 melodies for 100 epochs and 100,000 melodies
for 10 epochs: 1,000,000 example views each, with comparable optimizer
steps at the fixed batch size. The small arm uses the exact seeded draw
from the long training run. The large arm extends that draw with seeded
records not already selected, so the small subset is an exact prefix of
the large one. Validation is loaded once and shared by both arms. Early
stopping is disabled for this comparison so neither arm receives a
smaller compute budget.

If the large arm has strictly better best validation
`F-measure_no_offset`, the runner also trains a scaled arm. The default
`--scale-factor 2` doubles both data and epochs, producing 200,000
melodies for 20 epochs (4,000,000 example views), and extends the large
subset again. Use `--skip-scale-up` to run only the initial comparison.
The report records planned and actual steps, epoch scores, and training
and validation subset fingerprints in `scale.json` and `scale.md`.
Subset extension makes another pass over the same split or configured
`dataset.max_shards` bound.

## Class weighting

Training weighs the cross-entropy loss by tempered inverse token
frequency. `HOLD` and `NOTE_OFF` together are the majority of the 90
classes, and without weights a short run settles on predicting a single
majority class, which decodes to an empty melody. Full inverse
frequency over-corrects, though: rare pitch tokens get weights large
enough to push the model toward isolated notes. The weight for a class
is `count ** -class_weight_power`, normalized to mean one, so `1.0` is
the original full inverse frequency, `0.0` is unweighted, and the
`0.5` default tempers the correction. The weights are computed from
the training subset itself and stored in the run parameters through
`class_weight_power`. Pass `--no-class-weights` for diagnostic runs
and `--class-weight-power` to override the exponent. Validation loss
stays unweighted so `val/loss` is comparable across weighted and
unweighted runs. `train/loss_unweighted` uses the same unweighted
convention, which makes it the training loss to compare against
`val/loss`; `train/loss` reports the weighted objective.

An 8-epoch diagnostic on 1,024 melodies scored 0.117
`F-measure_no_offset` with full inverse-frequency weights and 0.011
without. The unweighted run stayed on the all-`HOLD` policy until
epoch 6.

## Class-weight ablation

The ablation trains the same configuration twice, once with
`class_weight_power=1.0` (the old inverse-frequency scheme) and once
with the tempered default, and compares the best
`F-measure_no_offset` on the piano validation subset. Both arms share
the seed, data, and schedule.

```bash
uv run python -m experiments.deep_learning.logmel_cnn.ablation
```

The defaults are the 8-epoch diagnostic scale: 1,024 training melodies
and 128 validation melodies. Pass `--epochs 100 --train-examples 10000
--validation-examples 2000` to match the long run's data and epoch
budget. Each arm writes its usual artifacts under
`artifacts/<run name>/<arm>/`, and the
comparison is written as `ablation.json` and `ablation.md` in
`artifacts/<run name>/`. A summary run tagged `ablation=class-weights`
collects both scores in MLflow.

Arm checkpoints are selected on the piano `F-measure_no_offset`; the
other instruments do not affect selection. Set
`optimization.primary_instrument` in a config to apply that rule to a
regular run; `null` keeps the overall mean.

## Frequency-reduction comparison

Compare the current frequency mean with learned frequency attention:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.frequency
```

The `mean` arm reproduces the configured baseline. The `learned` arm applies
a 1x1 convolution to the convolutional features, normalizes the resulting
scores across frequency at each time step, and takes an attention-weighted
sum before temporal modeling. Its attention weights start at zero, so the
initial function is uniform mean pooling and can learn to retain frequency
information from there.

Both arms receive the exact same training and validation records. Everything
else in the config is preserved, including seeds, schedule, checkpoint
metric, and early stopping. The runner compares best validation
`F-measure_no_offset` (or the configured primary-instrument variant), writes
`frequency.json` and `frequency.md`, and logs a summary run to MLflow. Each
arm retains its usual checkpoints and history under `mean/` and `learned/`.
For a smaller diagnostic run, override the budget without changing the
comparison protocol:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.frequency \
  --epochs 8 --train-examples 1024 --validation-examples 128
```

Set `model.frequency_reduction` to `learned` in a training config to use the
new reduction outside the comparison. Omitting the field retains `mean`, so
older checkpoints keep their original architecture.

## Output-factorization comparison

Compare the joint baseline with separate pitch and note-segmentation heads:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.factorization
```

The `joint` arm retains the 90-class softmax. The `factorized` arm uses an
88-class pitch head and a three-class note-state head (`ONSET`, `HOLD`, and
`NOTE_OFF`). Pitch targets carry the active pitch through holds and are
ignored at note-off steps, while the state head learns note boundaries
separately from pitch identity. Class weights are computed separately for
the two heads.
This encoding can represent repeated notes at the same pitch without
coupling pitch identity to note boundaries.

Both arms receive the exact same training and validation records and preserve
the trunk, seeds, schedule, and early stopping. Checkpoints are still selected
by `F-measure_no_offset` (or its configured primary-instrument variant). The
report pairs offset-aware `F-measure` with the selection metric at each arm's
selected epoch and includes per-epoch histories and factorized-minus-joint
deltas. It writes `factorization.json` and `factorization.md`, with usual arm
artifacts under `joint/` and `factorized/`.

For a smaller diagnostic comparison, override the budget:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.factorization \
  --epochs 8 --train-examples 1024 --validation-examples 128
```

Set `model.output_encoding` to `factorized` in a training config to use the
new heads outside the comparison. Omitting the field retains `joint`, so older
checkpoints keep their original architecture and state dictionaries.

## Temporal-context comparison

Compare the convolutional baseline with bidirectional sequence modeling:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.temporal
```

The `none` arm retains the short temporal convolution and per-step argmax
decoding. The `bigru` arm adds a one-layer bidirectional GRU after features
are resampled onto the 64-step target grid and before the joint or factorized
classifier. `model.temporal_hidden_size` sets the hidden size per direction
and defaults to 128.

Both arms receive the exact same training and validation records and preserve
the output encoding, seeds, schedule, and early stopping. Checkpoints are
selected by `F-measure_no_offset` (or its configured primary-instrument
variant), as in the other comparisons. The report pairs that selection metric
with onset-only `Onset_F-measure`, offset-only `Offset_F-measure`, and joint
pitch/onset/offset-aware `F-measure` at each arm's selected epoch. It includes
per-epoch histories and BiGRU-minus-baseline deltas in `temporal.json` and
`temporal.md`, with usual arm artifacts under `none/` and `bigru/`.

For a smaller diagnostic comparison, override the budget:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.temporal \
  --epochs 8 --train-examples 1024 --validation-examples 128
```

Set `model.temporal_context` to `bigru` in a training config to use recurrence
outside the comparison. Omitting the field retains `none`, so older
checkpoints keep their original architecture and state dictionaries.

## Feature-resolution comparison

Compare the configured analysis window with a shorter window:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.resolution
```

The `baseline` arm retains `features.n_fft` from `config.json` (2,048 samples,
about 92.88 ms at 22,050 Hz). The `short` arm changes only `n_fft` to 1,024
samples (about 46.44 ms) by default. Both arms retain `hop_length=256` and
`num_frames=690`, so the comparison isolates window duration rather than
changing the frame rate or input length. Use `--short-n-fft` to select another
window; it must be shorter than the baseline and at least the hop length.

Both arms receive the exact same training and validation records and preserve
the model, seeds, schedule, and early stopping. Checkpoints are selected by
`F-measure_no_offset` (or its configured primary-instrument variant). The
report pairs that selection metric with onset-only `Onset_F-measure`,
offset-only `Offset_F-measure`, and joint pitch/onset/offset-aware `F-measure`
at each arm's selected epoch. It includes per-epoch histories and
short-minus-baseline deltas in `resolution.json` and `resolution.md`, with
usual arm artifacts under `baseline/` and `short/`. This experiment does not
change the default frontend.

For a smaller diagnostic comparison, override the budget:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.resolution \
  --epochs 8 --train-examples 1024 --validation-examples 128
```

## Hyperparameter tuning

The tuning entry point searches the multi-instrument configuration in
two stages and then trains the final model on the full subset:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.tune
```

Stage 1 screens the full `class_weight_power` by `learning_rate` grid
on 2,000 training melodies, 2,000 validation melodies, and 8 epochs with
seed 42. Stage 2 promotes the top three combinations, re-runs them on
5,000 training melodies and 10 epochs, then searches `dropout` and
`weight_decay` around the best optimizer setting. A representation-only
ablation follows with the optimizer frozen, varying `hop_length` and
`n_mels`. Every stage and the final run use the same 2,000-example
validation subset and select on mean `F-measure_no_offset` across all
four evaluation instruments. The test split is not scored until the
config is frozen.

| Knob | Values |
| --- | --- |
| `optimization.class_weight_power` | 0.25, 0.5, 0.75 |
| `optimization.learning_rate` | 3e-4, 1e-3, 3e-3 (floor at 10%) |
| `model.dropout` | 0.0, 0.1, 0.2, 0.3 |
| `optimization.weight_decay` | 0, 1e-4, 1e-3 |
| `features.hop_length` | 128, 256 (`num_frames` follows the hop) |
| `features.n_mels` | 64, 128, 256 |

The search keeps the model channels, batch size, gradient clip, class
weighting, synthesis settings, training instruments, and evaluation
instruments fixed. It sets `optimization.metric_examples` to 2,000,
matching the fixed validation sample so checkpoint selection is not
decided by a small metric pass.

`--top-k` changes how many stage-1 trials stage 2 promotes (default 3).
`--skip-final` stops after the search, and `--skip-test` leaves the
frozen checkpoint unscored. `--test-examples` sets the one test sample
size (default 512).

To resume an interrupted run, pass `--resume` with the original
`--run-name` (and `--artifacts-dir` if it was overridden). Completed
trials are loaded from `config.json`, `history.json`, and `best.pt`.
An interrupted trial starts over because checkpoints do not store
optimizer state:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.tune \
  --run-name logmel-cnn-tuning-20261203-233435 \
  --resume
```

`--skip-representation` skips the representation ablation and trains the
final model from the best completed optimizer trial. Combine it with
`--resume` when the search has enough results and the final run is the
remaining work:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.tune \
  --run-name logmel-cnn-tuning-20261203-233435 \
  --resume \
  --skip-representation
```

The run writes the trial table and chosen config under
`artifacts/<run name>/`:

- `trials.csv`: every trial with its parameters, best epoch, mean score,
  and per-instrument scores.
- `tuning.json` and `tuning.md`: the search space, baseline comparison,
  chosen values, final validation scores, and test scores.
- `chosen_config.json`: the selected config with the full 10,000-melody,
  30-epoch final budget. It can replace `config.json` after the run.
- `final/best.pt` and `test/report.{json,md}`: the frozen checkpoint and
  its one test evaluation.

The reference is the previous piano-only full run
`logmel_cnn-20261009-002829`, which scored 0.2433 mean
`F-measure_no_offset` at epoch 25 (piano 0.4270, acoustic guitar 0.2060,
electric guitar 0.2016, violin 0.1385) with the old 128-example metric
pass. The report repeats that comparison next to the tuned final score.

## Tracking

Every run logs to the `scribr-deep-learning` MLflow experiment:

- params: the flattened training config
- metrics: `train/loss`, `train/loss_unweighted`, `train/grad_norm`,
  `train/learning_rate`, `train/F-measure_no_offset`, `val/loss`, overall
  and per-group (`pitch`, `hold`, `note_off`) token accuracy, the full
  `mir_eval` suite as `val/<metric>`, and
  `val/<instrument>/F-measure_no_offset`
- artifacts: `best.pt`, `config.json`, `history.json`
- tags: git commit and dirty state, device, training instruments, the
  primary metric label, and SHA-256 fingerprints of the training and
  validation subsets

Transcription scoring runs every `optimization.metric_interval` epochs
and at the final epoch. Training and validation scores each use the
first `optimization.metric_examples` melodies from their fixed samples
and the same evaluation instruments. The training score is diagnostic
only; checkpoint selection still uses validation `F-measure_no_offset`.

View runs locally:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Run metadata lives in `mlflow.db` at the repository root. Artifacts stay
in `mlruns/` beside the database; the migrated file store paths in the
database point there.

Tags and params are the reproducibility contract. The subset
fingerprints cover the training and validation pitch sequences, so two
runs with the same seed, subset size, and fingerprint saw the same data
even if the shard layout changed underneath.

## Evaluation

Score a checkpoint on a held-out split:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.evaluate \
  --checkpoint artifacts/logmel-cnn-smoke/best.pt \
  --split test \
  --max-examples 512
```

The config is loaded from the checkpoint, so the model and features are
rebuilt exactly as trained. The command writes `report.json` and
`report.md` next to the checkpoint and logs a separate MLflow run tagged
with the split. `F-measure_no_offset` is the headline metric; offsets
from synthesized audio are noisy because instrument release tails should
not be transcribed as notes. Only evaluate the test split with a frozen
config.

The evaluator also draws a seeded random sample from the requested
split. `--seed` defaults to `validation.seed` in the checkpoint config.
That sample is not the finalized human evaluation subset. To score the
exact human-baseline recordings, pass its manifest instead of a split:

```bash
uv run python -m experiments.deep_learning.logmel_cnn.evaluate \
  --checkpoint artifacts/logmel-cnn-tuning-20261203-233435/final/best.pt \
  --manifest experiments/human_baseline/artifacts/manifest.json
```

Manifest mode verifies every WAV and reference hash, transcribes the
recorded audio rather than re-synthesizing it, and writes the manifest
provenance into the report. The same flag works for
`experiments.deep_learning.basic_pitch.evaluate`.

## Layout

```text
experiments/deep_learning/logmel_cnn/
├── config.json  # the full training run's configuration
├── pipeline.py  # log-mel feature and CNN builders
├── train.py     # training entry point
├── overfit.py   # tiny-subset overfit gate
├── ablation.py  # old vs tempered class weights
├── frequency.py # mean vs learned frequency-reduction comparison
├── factorization.py # joint vs factorized pitch/note-state outputs
├── temporal.py  # convolutional vs bidirectional sequence-context comparison
├── resolution.py # long vs short analysis-window comparison
├── scale.py     # fixed-compute data/epoch comparison and scale-up
├── tune.py      # two-stage hyperparameter search and final run
├── evaluate.py  # checkpoint scoring entry point
└── artifacts/   # gitignored checkpoints and reports
```

The shared training loop, inference, configuration, and CLI live in
[`experiments/deep_learning/common`](../common/). See the
[deep learning README](../README.md) for how to add an architecture.
The model itself lives in
[`src/scribr/deep_learning/logmel_cnn`](../../../src/scribr/deep_learning/logmel_cnn/).
`DeepLearningTranscriber`, which implements the `Transcriber` protocol,
and the dataset live in
[`src/scribr/deep_learning/common`](../../../src/scribr/deep_learning/common/).
