# Scribr

Scribr is an ML research project exploring different approaches to automatic
music transcription (AMT) for synthetic monophonic audio. In particular, we
analyze the following four approaches:

1. An algorithmic signal processing approach using pYIN and an RMS gate.
2. A supervised deep learning approach using a log-mel CNN.
3. An LLM-based approach using GPT-6.3 Astra.
4. A human baseline done via manual transcription.

The goal of each approach is to take in a short, synthetic, quantized,
monophonic, solo-instrumental audio waveform and reconstruct its underlying
melody as a symbolic sequence of musical notes, identifying each note's pitch,
onset (start), and offset (end).

## Example

Below is a log-mel spectrogram visualizing the audio (the input) for the first
example in the test set, along with its corresponding symbolic representation
(the desired output) formatted as sheet music:

![Test sample 00000 log-mel spectrogram](./assets/test-sample-00000-log-mel-spectrogram.png)

![Test sample 00000 sheet music](./assets/test-sample-00000-sheet-music.jpg)

## Why It Matters

AMT is an open research problem whose continued advancement could make music
more accessible by reducing the effort required to convert audio recordings into
symbolic musical representations. The main use case for a successful AMT
approach would be in generating sheet music (or some other symbolic
representation) for songs that do not yet have an accurate transcription. For
example, a music educator transcribing an obscure piece for their students, or a
songwriter generating guitar tabs of one of their songs to teach a friend how to
play it.

## Results

The results for each approach are summarized in the following figure:

![Results Figure](./assets/results-figure.jpg)

As we can see, the log-mel CNN performed the best, achieving near-perfect results and being the only computational approach to surpass the human baseline. The pYIN and RMS gate did quite well on `F-measure_no_offset`, falling within a few percentage points of the human baseline, but fell noticeably short on offset-aware `F-measure`. GPT-6.3 Astra, evaluated through the ChatGPT web interface on the human evaluation subset, remained last on `F-measure_no_offset` (`0.7607` vs. pYIN `0.8450`, human `0.9033`, and CNN `1.0000`), but beat the pYIN and RMS gate on offset-aware `F-measure` (`0.7438` vs. `0.6441`) while remaining below the human baseline and CNN.

### Inference Times

The inference times for each approach are summarized in the following figure:

![Inference time figure](./assets/inference-time-figure.jpg)

As we can see, the log-mel CNN had the fastest average inference time, achieving sub-40-millisecond inference. The pYIN and RMS gate came in second place, being (on average) over 7x slower than the log-mel CNN. GPT-6.3 Astra came in third place, with an approximately ChatGPT-interface-reported average inference time of 8.875 seconds per example, being roughly 250x slower than the log-mel CNN; this is an approximate UI-reported time rather than measured API latency. The human baseline came in last place, being roughly 26,880x slower than the log-mel CNN.

### Key Takeaway

The log-mel CNN is by far the best computational approach to AMT for synthetic monophonic audio, achieving near-perfect results across both the primary and secondary metric, with inference speeds of around 35 ms.

## Methodology

### Dataset

We use the [4 Bars Monophonic Melodies Dataset (Pitch Sequence)](https://zenodo.org/records/13369389) for our melody
labels, synthesizing the corresponding audio inputs using FluidSynth with the
GeneralUser GS SoundFont and assigning piano, acoustic guitar, electric guitar
(clean), and violin presets round-robin.

### Evaluation Suite

We use [`mir_eval.transcription`](https://mir-eval.readthedocs.io/latest/api/transcription.html) as our evaluation suite, taking
`F-measure_no_offset` as our primary metric and offset-aware `F-measure` as our
secondary metric. Specifically, we report our aggregate metrics as the
unweighted mean over melodies, where each melody counts once regardless of how
many notes it has. A predicted note is scored as correct if its pitch, onset,
and (in the case of offset-aware `F-measure`) offset match a reference note.

## Approaches

### Human Baseline

The human evaluation subset comprises 20 examples selected from the test set
via simple random reservoir sampling. The human transcriber (Ricardo) then
manually transcribed each of the 20 examples by ear using GarageBand, where he
had access to a timeline for splitting and looping segments, a MIDI synthesizer
for matching pitch by ear, and a timing ruler for estimating onsets and offsets.

### Algorithmic

Our algorithmic signal processing approach uses pYIN for pitch estimation and
[`librosa.onset.onset_detect`](https://librosa.org/doc/0.11.0/generated/librosa.onset.onset_detect.html) for onset detection, deriving offsets separately
using an RMS gate. We also ran a two-stage algorithmic parameter search using
Optuna, improving validation `F-measure_no_offset` by 7.4 percentage points.

### Deep Learning

Our supervised deep learning approach uses a CNN that takes in a log-mel
spectrogram and predicts a sequence of tokens: One of 88 MIDI pitches, or the
special `HOLD` and `NOTE_OFF` tokens. Additionally, we tempered the class
weights to discourage the model from collapsing onto the majority classes.

### LLM

Our LLM-based approach uses zero-shot prompting with GPT-6.3 Astra through the
official ChatGPT web interface on the 20-example human evaluation subset. For
each example, we start a fresh isolated conversation, upload the committed WAV
file directly without resynthesis or file substitution, and send a prompt
specifying the tempo, duration, and notation rules; the model returns a
CSV-like table of pitch, onset, and offset in quarter-note beats. Tools were
allowed and used by the model (specifically, it wrote and executed Python
code). This web-interface run is a separate external baseline rather than a
direct API arm.

## Limitations

A few notable limitations of this project include:

1. The evaluation was limited to short, synthetic, quantized, monophonic,
   solo-instrumental audio. Real-world music is much longer, uses more
   expressive timings, has more complex timbres, has overlapping notes, and
   often has multiple overlapping instruments.
2. The human evaluation subset only included 20 melodies and one transcriber,
   limiting the generalizability of the comparison.
3. The approaches were not optimized to the same degree. The algorithmic and CNN approaches underwent considerable parameter and architecture tuning, while the LLM approach was evaluated using zero-shot prompting with limited prompt exploration. The comparison therefore reflects our specific implementations and tuning budgets, not the inherent ceiling of each approach.
4. The LLM web-interface baseline ran through the ChatGPT web interface, which did not expose generation settings such as temperature or reasoning effort, and tools were allowed and used (ChatGPT wrote and executed Python code). It also used the committed WAVs directly rather than the direct API baseline's leading-silence trimming, so interface comparisons are not controlled. Its `8.875`-second average inference time is an approximate ChatGPT-interface-reported figure rather than measured API latency, and not all conversation timings were captured.

## Future Work

Some notable areas this project could be expanded upon in future work include:

1. Expanding the evaluation to polyphonic and real-world recordings. This would
   require a new dataset and new implementations for the algorithmic and deep
   learning approaches, but the LLM approach could remain as-is for the most
   part.
2. Improving the note segmentation capabilities of the algorithmic approach.
   This was the largest weak point that held this approach back and prevented it
   from surpassing the human baseline.
3. Expanding the log-mel CNN approach to support monophonic audio clips of arbitrary length. This would make it a more useful—albeit still very niche—tool for transcribing real-world examples.

## License

The Scribr source code is licensed under the [MIT License](./LICENSE). The
dataset is licensed separately under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
