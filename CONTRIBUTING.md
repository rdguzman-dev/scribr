# Contributing

The repository contains shared infrastructure, a human baseline, and algorithmic
supervised deep learning approaches, and LLM transcribers:

- `scribr.representation` defines the canonical `Note`, `Melody`, and
  `MelodyExample` types, the dataset pitch-sequence codec, and the CSV-like
  note-table codec (`melody_from_text`, `melody_to_text`).
- `scribr.data` streams the TFRecord dataset on demand.
- `scribr.synthesis` renders a `Melody` to audio with FluidSynth.
- `scribr.algorithmic` estimates notes with pYIN and spectral onset detection.
- `scribr.llm` sends in-memory WAV audio to OpenAI (the default), Qwen, or
  Gemini and validates note tables.
- `scribr.deep_learning` trains per-step pitch-sequence models and
  exposes them through `Transcriber`. Shared dataset, target, and
  transcription code lives in `common/`, and each architecture has its
  own sub-package (`logmel_cnn/`, `basic_pitch/`).
- `scribr.midi` exports a `Melody` to a Standard MIDI File.
- `scribr.wav` encodes and decodes WAV bytes and writes synthesized audio
  to a WAV file.
- `scribr.transcription` defines the `Transcriber` protocol that every
  approach implements.
- `scribr.evaluation` scores a transcription against a reference
  `Melody` with `mir_eval`.

## Setup

### Requirements

- Python 3.13 or newer
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- FluidSynth and a General MIDI SoundFont (only for audio synthesis)

`uv sync` installs the runtime dependencies (`librosa`, PyTorch, `torchaudio`,
`numpy`, `scipy`, `mido`, `tfrecord`, `pyfluidsynth`, `mir_eval`,
`google-genai`, `httpx2`) and the development tools (`pytest`, MLflow, Optuna,
`onnx`, `onnxruntime`). TensorFlow is not required.

### 1. Install dependencies

```bash
git clone https://github.com/rdguzman-dev/scribr && cd scribr
uv sync
```

### 2. Download the dataset

The dataset is the 4 Bars Monophonic Melodies Dataset (PitchSequence), which
is not committed to this repository. The download script fetches the published
archives from Zenodo, verifies their MD5 checksums, and extracts the shards into
the layout `MelodyDataset` expects:

```text
data/raw/4-bars-monophonic/
├── train/       # 8 shards, 10,126,676 melodies
├── validation/  # 8 shards, 70,908 melodies
└── test/        # 8 shards, 22,060 melodies
```

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Scribr's source code is licensed under the [MIT License](LICENSE).

**Dataset:** Pettenò, Matteo. *4 Bars Monophonic Melodies Dataset (Pitch
Sequence)*. Zenodo, 2024. [doi:10.5281/zenodo.13369389](https://doi.org/10.5281/zenodo.13369389)

To download all the shards, run:

```bash
uv run python scripts/download_dataset.py  # all splits (~713 MB)
```

To download the shards of a specific split, run:

```bash
uv run python scripts/download_dataset.py --splits <split>
```

Replace `<split>` with one of `train`, `validation`, or `test`.

On macOS, if Python reports an `SSL: CERTIFICATE_VERIFY_FAILED` error when
connecting to Zenodo, run the certificate installer bundled with the
python.org Python installation:

```bash
open "/Applications/Python 3.13/Install Certificates.command"
```

Then retry the download command.

Use `--dest` to extract somewhere else, then set `SCRIBR_DATA_ROOT` to that
directory. Shards already on disk are skipped; `--force` re-extracts them,
downloading the archive again only if the cached copy is missing or its MD5
no longer matches.

### 3. Set up a SoundFont (synthesis only)

Synthesis needs the FluidSynth system library and a General MIDI SoundFont
(`.sf2` or `.sf3`).

To install the library on macOS (using Homebrew), run:

```bash
brew install fluid-synth
```

To install the library on Debian/Ubuntu, run:

```bash
sudo apt install libfluidsynth3
```

Then download a SoundFont such as [GeneralUser GS](https://schristiancollins.com/generaluser.php) and point Scribr at it:

```bash
export SCRIBR_SOUNDFONT=/path/to/GeneralUser-GS.sf2
```

`Synthesizer(soundfont_path=...)` also accepts a path directly. On macOS,
Scribr sets `HOMEBREW_PREFIX` to `/opt/homebrew` when it is unset and the
Homebrew FluidSynth library is present there.

### 4. Verify the install

```bash
uv run pytest
uv run scribr  # prints a short banner if the package is importable
```

Unit tests use committed fixtures and a fake FluidSynth backend, so they pass
without the dataset or a SoundFont. The FluidSynth integration test is
skipped unless `SCRIBR_SOUNDFONT` is set, and the Basic Pitch reference tests
are skipped unless `SCRIBR_BASIC_PITCH_ONNX` is set:

```bash
uv run pytest -m integration
uv run pytest -m basic_pitch
```

## Architecture

### Package layout

```text
experiments/
├── algorithmic/         # algorithmic transcription experiments
├── common/              # shared experiment specs, materialization, scoring
├── deep_learning/       # supervised deep learning experiments
│   ├── basic_pitch/     # Basic Pitch transfer-learning experiment
│   └── logmel_cnn/      # log-mel CNN experiment
├── human_baseline/      # human transcription baseline
└── llm/                 # LLM-based transcription experiments
scripts/
├── build_test_manifest.py  # test-split metadata/reference manifest
├── convert_basic_pitch.py  # Basic Pitch ONNX weight conversion
└── download_dataset.py     # TFRecord shards download
src/scribr/
├── algorithmic/         # algorithmic transcription approach
├── data/                # lazy TFRecord access (MelodyDataset)
├── deep_learning/       # supervised deep learning approach
│   ├── common/          # shared dataset, targets, and transcriber
│   ├── logmel_cnn/      # log-mel CNN features and model
│   └── basic_pitch/     # Basic Pitch CQT frontend and trunk
├── evaluation/          # mir_eval metrics (evaluate, evaluate_transcriber)
├── llm/                 # LLM-based approach
├── midi/                # Melody -> .mid (write_midi)
├── representation/      # Note, Melody, MelodyExample, pitch/note-table codecs
├── synthesis/           # Melody -> audio (Synthesizer)
├── wav/                 # WAV bytes/file I/O (encode_wav, decode_wav, write_wav)
└── transcription.py     # Transcriber protocol (audio -> Melody)
tests/
```

### Data flow

```mermaid
flowchart TD
    A[TFRecord shards] --> B[MelodyExample]
    B --> C[Melody]

    C --> F[audio]
    F --> H[Transcriber]
    H --> I[estimated Melody]

    C --> K[reference Melody]
    K --> J[evaluation metrics]
    I --> J

    C -.-> G[.mid]
    F -.-> L[.wav]
    L -.-> H

    style G stroke-dasharray: 5 5
    style L stroke-dasharray: 5 5

    click A "https://github.com/rdguzman-dev/scribr/blob/main/src/scribr/data/dataset.py"
    click B "https://github.com/rdguzman-dev/scribr/blob/main/src/scribr/representation/melody.py"
    click C "https://github.com/rdguzman-dev/scribr/blob/main/src/scribr/representation/melody.py"
    click F "https://github.com/rdguzman-dev/scribr/blob/main/src/scribr/synthesis/synthesizer.py"
    click H "https://github.com/rdguzman-dev/scribr/blob/main/src/scribr/transcription.py"
    click I "https://github.com/rdguzman-dev/scribr/blob/main/src/scribr/representation/melody.py"
    click K "https://github.com/rdguzman-dev/scribr/blob/main/src/scribr/representation/melody.py"
    click J "https://github.com/rdguzman-dev/scribr/blob/main/src/scribr/evaluation/metrics.py"
    click G "https://github.com/rdguzman-dev/scribr/blob/main/src/scribr/midi/writer.py"
    click L "https://github.com/rdguzman-dev/scribr/blob/main/src/scribr/wav/writer.py"

    classDef clickable fill:#1f2937,stroke:#6b7280,color:#f9fafb
    class A,B,C,F,H,I,K,J,G,L clickable
```

Every approach implements `Transcriber` and returns a `Melody`, so predictions
and ground truth share one type.

The canonical in-memory transcription is a symbolic `Melody`, not a MIDI file
or a pitch-sequence token list. Time is measured in quarter-note beats from
the start of the melody, so `Note(pitch=60, onset=1.5, offset=1.75)` starts
1.5 beats in and lasts one 16th note. Ground truth and predictions use the
same type and the same units, so an evaluator can compare them directly.

### Dataset

`MelodyDataset` lazily streams one split through
`tfrecord.torch.TFRecordDataset` and returns one `MelodyExample` per record:

```python
from scribr.data import MelodyDataset

dataset = MelodyDataset(split="test")
example = next(iter(dataset))      # iterate; there is no indexing or len()
print(example.melody.notes[:3])    # (Note(pitch=63, onset=0.0, offset=0.75), ...)
print(example.attributes["note_density"])
print(example.pitch_sequence[:8])  # (63, 128, 128, 64, ...) pitch-sequence tokens
```

Each melody contains 64 steps: 4 bars of 4/4, quantized to 4 steps per quarter
note. A step is a MIDI pitch (`21-108`), `128` (hold the current note), or `129`
(no note sounding). A new pitch token ends the current note, so consecutive
identical tokens decode to separate notes. The 13 attributes computed by the
dataset authors are preserved on `MelodyExample.attributes`.

`MelodyDataset` subclasses `torch.utils.data.IterableDataset`, so a
`DataLoader` can wrap it. Workers split the shard files round-robin and no
record is read twice. The split is never materialized: there is no index and
no `len()`, because counting records would require a full scan.

To build the versioned metadata/reference manifest for the official test split,
run the asset-building command. It streams records in existing order, assigns
stable IDs `00000`–`22059`, validates counts, attributes, four-bar boundaries,
non-empty references, and (when a SoundFont is configured) silent reference
synthesis, and writes deterministic JSON:

```bash
uv run python scripts/build_test_manifest.py \
  --output outputs/manifests/dataset.json \
  --soundfont GeneralUser-GS.sf2
```

#### Reproducible subsets

The train split has 10 million melodies, so bound it with `max_examples` and
shuffle with a seeded bounded buffer:

```python
dataset = MelodyDataset(
    split="train",
    max_examples=100_000,  # per worker
    seed=42,               # deterministic shuffle order
    shuffle=True,
    shuffle_buffer_size=10_000,
)
```

`max_examples` limits the number of examples yielded per worker, so with
multiple `DataLoader` workers the total can be larger than `max_examples`. The
subset is drawn from the stored shard order, optionally shuffled. Both the
subset and the shuffle are deterministic for a given seed, memory stays bounded
by the buffer, and the official train/validation/test boundaries are always
preserved.

### Synthesis

`Synthesizer` renders a `Melody` to a mono `float32` waveform in memory. Audio
is synthesized on demand from dataset melodies. Experiment runners can
separately save these waveforms for reproducible evaluation.

```python
from scribr.data import MelodyDataset
from scribr.synthesis import Synthesizer

dataset = MelodyDataset(
    split="train",
    max_examples=10,
)
example = next(iter(dataset))
synthesizer = Synthesizer()
audio = synthesizer.synthesize(example.melody)
```

The audio waveform is a 1-D `float32` array in `[-1, 1]`. Each call creates a
fresh FluidSynth instance, so release tails and controller state cannot leak
from one melody into the next, and nothing is written to disk. `soundfont_path`,
`sample_rate`, `tempo`, `program`, `velocity`, `gain`, `release_tail_seconds`,
and `midi_channel` are constructor arguments.

### WAV export

`write_wav` saves a synthesized waveform as a mono 16-bit PCM WAV file:

```python
from scribr.data import MelodyDataset
from scribr.synthesis import Synthesizer
from scribr.wav import write_wav

example = next(iter(MelodyDataset(split="test")))
synthesizer = Synthesizer()
audio = synthesizer.synthesize(example.melody)
write_wav(audio, synthesizer.sample_rate, "output.wav")
```

Samples outside `[-1, 1]` are clipped rather than wrapped, so the writer
also accepts unnormalized audio. `encode_wav(audio, sample_rate)` returns
the same WAV bytes in memory without creating a file. Dataset loading and
synthesis stay lazy; reproducible experiments separately materialize WAVs
and reference tables and verify their manifest hashes before evaluation.

### MIDI export

MIDI is an export format only. Nothing in the dataset, synthesis, or
evaluation path reads it. `write_midi` writes one monophonic track:

```python
from scribr.data import MelodyDataset
from scribr.midi import MidiExportConfig, write_midi

example = next(iter(MelodyDataset(split="test")))
write_midi(
    example.melody,
    "output.mid",
    MidiExportConfig(
        tempo=120.0,
        program=0,  # 0 = Acoustic Grand Piano
    ),
)
```

At the default 480 ticks per beat, one dataset step is 120 ticks. Adjacent
notes with the same pitch are released before being re-attacked, so repeated
pitches stay separate notes instead of merging.

### Transcription approaches

Both supervised deep learning architectures are implemented through the shared
`DeepLearningTranscriber`, which predicts one pitch-sequence token per dataset
step and decodes it to a `Melody`. The log-mel CNN experiment lives in
[`experiments/deep_learning/logmel_cnn`](experiments/deep_learning/logmel_cnn/README.md),
and the Basic Pitch transfer-learning experiment lives in
[`experiments/deep_learning/basic_pitch`](experiments/deep_learning/basic_pitch/README.md)
(no full training run is recorded yet). See [`experiments/deep_learning`](experiments/deep_learning/README.md) for the
shared training infrastructure. The algorithmic approach is implemented by
`AlgorithmicTranscriber`; see [`experiments/algorithmic`](experiments/algorithmic/README.md) for evaluation and a
direct comparison with the human baseline. `LLMTranscriber` uses
Qwen or Gemini audio input and the shared CSV-like note-table format; see
[`experiments/llm`](experiments/llm/README.md) for credentials, caching, evaluation limits, and offline
tests. LLM prompt development uses immutable versions on the validation split,
preserves each run, and compares saved outputs offline; see
[`experiments/llm/PROMPTS.md`](experiments/llm/PROMPTS.md).

The finalized human evaluation subset has 20 examples; the algorithmic, deep
learning, and LLM evaluators all accept its manifest. The human baseline
experiment and its final report live in [`experiments/human_baseline`](experiments/human_baseline/README.md). The
earlier LLM results on the superseded 40-example subset are preserved in
[`experiments/llm/results/human_baseline`](experiments/llm/results/human_baseline/README.md), and the finalized 20-example LLM
scores derived offline from that run are in
[`experiments/llm/results/human_baseline_20`](experiments/llm/results/human_baseline_20/README.md).

Each approach implements `Transcriber` and returns the canonical `Melody`:

```python
import numpy as np

from scribr.representation import Melody


class MyTranscriber:
    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        tempo: float,
    ) -> Melody:
        raise NotImplementedError("algorithmic / DL / LLM approach")
```

The harness should pass raw `Synthesizer.synthesize` output, `sample_rate` in
Hz, and the `tempo` in BPM the audio was rendered at. Any resampling,
normalization, or feature extraction is the approach's business. The returned
`Melody` uses quarter-note beats measured from the first audio sample, the
same convention as the dataset. An empty `Melody` is a valid transcription of
silence.

Approaches don't need to quantize to the dataset's 16th-note grid. `mir_eval`
matches onsets within a tolerance, so near-grid timings still score, and a
model that predicts a pitch sequence can decode it with
`decode_pitch_sequence` before returning.

### Evaluation

`evaluate` scores one prediction against one reference. `evaluate_transcriber`
synthesizes each reference melody, runs an approach, and averages the metrics:

```python
from scribr.data import MelodyDataset
from scribr.evaluation import evaluate, evaluate_transcriber
from scribr.synthesis import Synthesizer

synthesizer = Synthesizer()
dataset = MelodyDataset(
    split="validation",
    max_examples=100,
)

report = evaluate_transcriber(
    MyTranscriber(),
    dataset,
    synthesizer,
)
print(
    report.num_examples,
    report.metrics["F-measure_no_offset"],
)
```

For a single example:

```python
example = next(iter(dataset))
audio = synthesizer.synthesize(example.melody)
estimate = MyTranscriber().transcribe(
    audio,
    synthesizer.sample_rate, 
    synthesizer.tempo,
)
scores = evaluate(
    example.melody,
    estimate,
    tempo=synthesizer.tempo,
)
```

The metrics mirror `mir_eval.transcription.evaluate`:

- `Precision`, `Recall`, `F-measure`: onset, pitch, and offset must match.
- `*_no_offset`: onset and pitch must match, offsets are ignored.
- `Onset_*`: only onsets are compared.
- `Offset_*`: only offsets are compared.

Defaults are 50 ms onset tolerance, 50 cents pitch tolerance, and an offset
tolerance of 20% of the reference note duration (with a 50 ms floor). All are
function arguments. `melody_to_mir_eval` converts beats to seconds and MIDI
numbers to Hz for `mir_eval`; skipping the Hz conversion would make a semitone
look like 28.6 cents instead of 100.

`evaluate_transcriber` averages each metric across examples, so every example
weighs the same regardless of note count. Silent examples score 0 because
`mir_eval` defines the metrics that way; filter them out beforehand if that
skews a comparison. Synthesis also adds a release tail after the last
note-off, and piano releases bleed across short notes, so offsets detected
from audio are fuzzy. Compare approaches on `F-measure_no_offset` first and
treat the offset-aware numbers as a secondary signal.

## Tests

```bash
uv run pytest                 # unit tests, no dataset or SoundFont needed
uv run pytest -m integration  # FluidSynth rendering (needs SCRIBR_SOUNDFONT)
uv run pytest -m basic_pitch  # ONNX checks (needs SCRIBR_BASIC_PITCH_ONNX)
```

Unit tests use byte-identical prefixes of real published shards
(`tests/fixtures/`) and a fake FluidSynth backend. The integration test is
skipped unless `SCRIBR_SOUNDFONT` points at an existing SoundFont, and the
Basic Pitch reference tests are skipped unless `SCRIBR_BASIC_PITCH_ONNX`
points at the `nmp.onnx` export from `basic-pitch==0.4.0`.
