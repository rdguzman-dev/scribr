# Human baseline

This experiment measures how well a person can transcribe the 4 Bars
Monophonic Melodies dataset by ear. It has two phases. Phase 1 materializes a
40-example human evaluation subset as WAV files with reference note tables.
Phase 2 parses the hand-written note tables and scores them against the
references.

## Materialize

Materialization needs a General MIDI SoundFont. Point `SCRIBR_SOUNDFONT` at
one first:

```bash
export SCRIBR_SOUNDFONT=GeneralUser-GS.sf2
uv run python -m experiments.human_baseline.materialize
```

`--soundfont PATH` overrides the environment variable.

The command draws the 40-example subset with a seeded, stratified random
sample. `config.json` sets `sample_size` to 40 and `seed` to 42. Selection
covers the whole test split, and round-robin assignment of the four
instruments (piano, acoustic guitar, electric guitar, and violin) gives 10
examples per instrument. Example IDs use the dataset record index, for
example `1041-piano`, not the position in the sample. It writes:

```text
artifacts/
├── manifest.json
├── reference/<id>.txt
└── wav/<id>.wav
```

Running it again reuses the existing manifest; `--force` rebuilds
everything. The manifest records the config, the selected dataset indices,
and file hashes. It holds no timestamps or filesystem paths, so the same
inputs always produce the same files. The WAVs, references, manifest,
transcriptions, and the completed run's reports are committed. The 40 WAVs add
about 15 MB, which keeps the evaluation inputs available without the dataset
and SoundFont.

## Transcribe

Each file in `artifacts/wav/` is transcribed manually by listening to the
audio and recording the notes heard in `transcriptions/<id>.txt`, using the ID
from the manifest (for example, `1041-piano.txt`).

Each transcription uses one note per row in the following format:

```text
<pitch>, <onset>, <offset>
```

For example:

```text
C4, 0.0, 0.5
E4, 0.5, 1.0
G#4, 1.0, 2.0
```

Each row represents one note, with its pitch, onset, and offset. Pitches use
scientific notation (`C4` is MIDI 60), and sharps and flats both parse. Onset
and offset are quarter-note beats from the start of the WAV. The header row is
optional. Times do not have to be aligned to the 0.25-beat grid. Scoring uses
the times exactly as written and reports how many rows fall off the grid.
Whitespace is ignored.

### Final subset

The final human evaluation uses 20 of the 40 materialized examples, with five
examples per instrument. The final WAVs are in `artifacts/wav/`, the final
transcriptions are in `transcriptions/`, and `timing.csv` contains only their
timing rows. `artifacts/manifest.json` lists only these 20 examples; its
config still records the original 40-example draw.

The other 20 WAVs and transcriptions from the original subset are kept under
`excluded/wav/` and `excluded/transcriptions/`. This includes the two
acoustic-guitar examples dropped from the final subset,
`2848-acoustic_guitar` and `3648-acoustic_guitar`. Their timing rows are in
`excluded/timing.csv`. The reference note tables for all 40 examples remain in
`artifacts/reference/`.

Transcription uses GarageBand, which labels middle C as `C3`. The note
tables use scientific pitch notation to match Scribr's note tables, so they
are one octave above the labels GarageBand displays. Scoring uses the pitches
as written; no octave shift is applied.

### Transcription setup

Transcription is performed in GarageBand. A digital synthesizer capable of
emulating piano, acoustic guitar, electric guitar, and violin is available as
a reference instrument for identifying pitches by ear and using relative
pitch.

Ordinary audio-inspection tools are permitted. The waveform can be zoomed,
navigated, looped, and segmented into smaller regions to make difficult
passages easier to hear. The timing ruler can also be used to estimate note
onsets and offsets. These tools inspect and navigate the audio; they do not
automatically extract musical information.

Automatic transcription or note-extraction tools are not permitted. In
particular, automatic pitch detection, onset or offset detection, MIDI
transcription, and other tools that directly infer note identities or timings
from the audio are prohibited.

The reference note tables in `artifacts/reference/` must not be opened during
transcription. Those tables contain the ground truth, and reading them would
defeat the experiment.

The instrument release tail is ignored. A struck or bowed note may continue
sounding after its notated offset, but a fading tail is not transcribed as a
new note. The transcription represents the attacks that are heard, not the
decay.

### Timing log

The time spent on each transcription is recorded in `timing.csv`, one row
per example. The log is kept separate from the note tables in
`transcriptions/`, and the scoring pipeline does not read it.

Columns:

* `id`: example ID exactly as it appears in `transcriptions/` and the
  manifest (for example `1041-piano`).
* `duration_seconds`: how long the transcription took, recorded in seconds.
  Second-level precision is sufficient; small differences from the actual
  elapsed time are not meaningful.

An example row:

```text
1041-piano,2520
```

## Score

Check progress at any time:

```bash
uv run python -m experiments.human_baseline.evaluate --check
```

`--check` prints the present, missing, and parse-error counts and exits 1 if
anything is missing or unparseable. It does not score.

Run the final evaluation when all 20 final-subset transcriptions exist:

```bash
uv run python -m experiments.human_baseline.evaluate
```

The evaluator reads the final 20-example manifest by default. Pass
`--manifest PATH` to score another materialized subset.

It writes `artifacts/report.json` and `artifacts/report.md` with overall and
per-instrument means, per-example metrics, off-grid counts, and environment
metadata. `F-measure_no_offset` is the headline metric because instrument
release tails make offset-aware scores noisy. To score an incomplete set
anyway, pass `--partial`; the report then lists the missing and unparseable
files instead of failing.

## Render examples and error overlays

Two optional scripts generate the figures used in reports and posters. They
need `verovio` and `cairosvg` in addition to the project environment, so run
them through `uv run --with`:

```bash
uv run --with verovio --with cairosvg python -m \
  experiments.human_baseline.render_example
```

`render_example.py` renders the input log-mel spectrogram and expected sheet
music for one manifest example (default `8024-piano`). It writes
`<id>__input-logmel.png`, `<id>__expected-sheet.svg`,
`<id>__expected-sheet.png`, and `<id>__input-output.png` to
`artifacts/error-overlays/` by default. Pass `--example-id` to choose another
example or `--output-dir` to change the destination.

```bash
uv run --with verovio --with cairosvg python -m \
  experiments.human_baseline.render_errors --approach all
```

`render_errors.py` renders the reference melody with missing notes in blue
and extra predicted notes in red. The default example is `819-electric_guitar`;
`--approach` accepts `human`, `pyin`, `logmel`, `qwen`, or `all` and can be
repeated. By default notes match on onset and pitch only; pass
`--match-offsets` to include offsets. Outputs are `<id>__<approach>.svg` and
`<id>__<approach>.png` under `artifacts/error-overlays/`, with `logmel`
written as `logmel-cnn`. The script loads the algorithmic parameters from
`artifacts/human-baseline/report.json`, the log-mel checkpoint from the tuning
run, and Qwen predictions from `results/human_baseline_20/predictions/`.
`--algorithmic-report`, `--logmel-checkpoint`, and `--qwen-predictions` override
those defaults.

`musicxml.py` builds the MusicXML document and renders it with `verovio` and
`cairosvg`; `paths.py` holds the default manifest, transcriptions, and output
paths shared by both scripts.

## Results

The final 20-example subset is fully transcribed. Its report is committed as
`artifacts/report.json` and `artifacts/report.md`. Scores are unweighted means
over examples, so each melody counts equally regardless of note count.

| Metric | Score |
| --- | --- |
| `F-measure_no_offset` | 0.9033 |
| `Precision_no_offset` | 0.9025 |
| `Recall_no_offset` | 0.9042 |
| `Onset_F-measure` | 0.9932 |
| `F-measure` | 0.8722 |
| `Offset_F-measure` | 0.9656 |

| Instrument | N | `F-measure_no_offset` | `F-measure` |
| --- | --- | --- | --- |
| piano | 5 | 0.9030 | 0.8482 |
| acoustic guitar | 5 | 0.9846 | 0.9541 |
| electric guitar | 5 | 0.9093 | 0.8897 |
| violin | 5 | 0.8164 | 0.7970 |
| All | 20 | 0.9033 | 0.8722 |

### Pilot results (superseded)

The earlier 20-example prefix subset was replaced because its fixed prefix was
denser and more melodic than the full test set. Its transcriptions, timing log,
and report are kept under `pilot/` for reference. The pilot scores below are
unweighted means over examples, so each melody counts equally regardless of
note count. The run used the default tolerances, the pilot manifest's 120 BPM
tempo, and the `GeneralUser-GS.sf2` SoundFont.

| Metric | Score |
| --- | --- |
| `F-measure_no_offset` | 0.9478 |
| `Precision_no_offset` | 0.9492 |
| `Recall_no_offset` | 0.9465 |
| `Onset_F-measure` | 0.9875 |
| `F-measure` | 0.9152 |
| `Offset_F-measure` | 0.9603 |

| Instrument | N | `F-measure_no_offset` | `F-measure` |
| --- | --- | --- | --- |
| piano | 5 | 0.9852 | 0.9852 |
| acoustic guitar | 5 | 0.9724 | 0.8422 |
| electric guitar | 5 | 0.9359 | 0.9359 |
| violin | 5 | 0.8977 | 0.8977 |
| All | 20 | 0.9478 | 0.9152 |
