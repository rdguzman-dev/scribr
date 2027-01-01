# GPT-6.3 Astra ChatGPT-interface baselines on the human evaluation subset

This bundle records the external ChatGPT-interface baselines requested by
issues #190 (`v0`) and #192 (`v5-step-events`). GPT-6.3 Astra transcribed the
finalized 20-example human evaluation subset
(`experiments/human_baseline/artifacts/manifest.json`, SHA-256
`0bd81723f091d4975506bce4cd5f285bb34e3dbe29c4cab2fde7a1a8806357c0`)
using the committed WAV files directly. They are separate external baselines,
not direct API arms, and were not used to select prompts or settings.

## Run procedure

The run used the immutable `v0` prompt with `audio` input and no reference
notes. For each manifest example, the procedure was:

1. Prepare the exact prompt, shown input name, and WAV SHA-256 for every
   example with `chatgpt prepare`:

   ```bash
   uv run python -m experiments.llm.chatgpt prepare \
     --manifest experiments/human_baseline/artifacts/manifest.json \
     --output-dir experiments/llm/artifacts/astra-chatgpt/prepared \
     --prompt-version v0 --model gpt-6.3-astra
   ```

2. In the official ChatGPT web interface, start a new isolated conversation
   for each of the 20 examples in `prompt_packet.md`. Upload only the listed
   committed WAV file, paste the exact prompt rendered for that file's
   duration, and save the raw assistant response as
   `responses/<id>.txt`. The run used the raw committed WAVs without
   resynthesis, file substitution, or leading-silence trimming.

3. Collect the 20 response files into the external transcript and score it
   offline with the shared parser and `mir_eval` pipeline:

   ```bash
   uv run python -m experiments.llm.chatgpt collect \
     --prepared experiments/llm/artifacts/astra-chatgpt/prepared/prepared.json \
     --output experiments/llm/artifacts/astra-chatgpt/transcript.json
   uv run python -m experiments.llm.external \
     --transcript experiments/llm/artifacts/astra-chatgpt/transcript.json \
     --manifest experiments/human_baseline/artifacts/manifest.json \
     --output-dir experiments/llm/artifacts/astra-chatgpt/runs/v0/external-01
   ```

The collected transcript SHA-256 is
`3249ad692e6b91209d42e450a946e46944bd1aa10764c167cc846b545578447b`.
It records all 20 examples in manifest order with their exact prompts and
shown WAV names/hashes. Every example used a fresh conversation, and ChatGPT
wrote and executed Python code (code execution counts as a tool). The saved
transcripts have empty `tool_use` lists because the web interface did not
expose machine-readable tool-call records, and the recorded protocol label is
`chatgpt`. The recorded environment
is `{"product": "ChatGPT", "interface": "web", "model": "gpt-6.3-astra",
"tools_allowed": true}`. Prompt/settings were `v0`, audio input, 0.25-beat
quantization, time origin `0.0`, and otherwise empty `generation_options`
because the web interface did not expose generation parameters.

## Results

All 20 examples completed with valid note tables: 0 invalid outputs, 0 request
failures, 20 conversations, and 0 harness API requests. Aggregate unweighted
means over the 20 examples:

| Metric | Score |
| --- | ---: |
| `F-measure_no_offset` | 0.7607 |
| `Precision_no_offset` | 0.7635 |
| `Recall_no_offset` | 0.7581 |
| `F-measure` | 0.7438 |
| `Onset_F-measure` | 0.9962 |
| `Offset_F-measure` | 0.9851 |

| Instrument | N | `F-measure_no_offset` | `F-measure` |
| --- | ---: | ---: | ---: |
| piano | 5 | 0.9500 | 0.8992 |
| acoustic guitar | 5 | 0.9333 | 0.9333 |
| electric guitar | 5 | 0.4167 | 0.4167 |
| violin | 5 | 0.7430 | 0.7261 |
| All | 20 | 0.7607 | 0.7438 |

Offline error analysis (descriptive only) reported timing-independent pitch
accuracy `0.7950`, aligned pitch accuracy `0.8043`, mean absolute semitone
error `3.3659`, octave error rate `0.1233` (63 notes), and mean absolute onset
deviation `0.0837` beats. Most remaining errors came from `7164-violin`,
`21295-electric_guitar`, and `5094-electric_guitar`, where onset detection was
strong but pitches were wrong.

### Timing

The average ChatGPT-interface-reported inference time for the `v0` run was
approximately `8.875` seconds per example. This is an approximate UI-reported
timing rather than measured API latency; the committed external transcript
does not store per-conversation timings, and not all conversation timings were
captured, so the average cannot be independently verified from the saved run
files.

## Run files

Under `runs/v0/external-01/`:

- `external_transcript.json`: exact raw transcript with recorded provenance
  fields.
- `responses.json`: standard run records with parsed predictions and
  per-example external metadata.
- `predictions/<id>.txt`: canonical note-table predictions.
- `report.json` and `report.md`: aggregate, per-instrument, and per-example
  `mir_eval` scores plus setup provenance.

## `v5-step-events` baseline (issue #192)

The follow-up run repeated the same procedure with the retained
`v5-step-events` prompt, which requests integer 16th-note step events
(`midi onset_step offset_step`), on the same manifest, WAVs, and 20 examples.
It used 20 fresh ChatGPT conversations, one committed WAV upload per
conversation, no reference notes, Python code execution by ChatGPT (tool use),
and no harness API requests. The recorded environment was `{"product":
"ChatGPT", "interface": "web", "model": "gpt-6.3-astra",
"tools_allowed": true}`; prompt settings were audio input, 0.25-beat
quantization, time origin `0.0`, and empty
`generation_options` because the web interface did not expose generation
parameters.

### Run procedure

1. Prepare the exact per-example `v5-step-events` prompts and response files:

   ```bash
   uv run python -m experiments.llm.chatgpt prepare \
     --manifest experiments/human_baseline/artifacts/manifest.json \
     --output-dir experiments/llm/artifacts/astra-chatgpt/prepared-v5-step-events \
     --prompt-version v5-step-events --model gpt-6.3-astra
   ```

2. In the official ChatGPT web interface, start a new isolated conversation
   for each of the 20 examples in `prompt_packet.md`, upload only the listed
   committed WAV, paste the exact `v5-step-events` prompt, and save the raw
   assistant response as `responses/<id>.txt`.

3. Collect the response files into a separate transcript and score it offline
   into the separate `v5-step-events` run directory:

   ```bash
   uv run python -m experiments.llm.chatgpt collect \
     --prepared experiments/llm/artifacts/astra-chatgpt/prepared-v5-step-events/prepared.json \
     --output experiments/llm/artifacts/astra-chatgpt-v5-step-events/transcript.json
   uv run python -m experiments.llm.external \
     --transcript experiments/llm/artifacts/astra-chatgpt-v5-step-events/transcript.json \
     --manifest experiments/human_baseline/artifacts/manifest.json \
     --output-dir experiments/llm/results/astra_chatgpt/runs/v5-step-events/external-01
   ```

The collected transcript SHA-256 is
`0277d65946f87541b69ca1f4229684bed01979742f61610bdbceb1140b327e04`.
It records all 20 examples in manifest order with the exact `v5-step-events`
prompts, shown WAV names/hashes, fresh-conversation state, and raw responses.
Its `tool_use` lists are empty because the web interface did not expose
machine-readable tool-call records, even though ChatGPT wrote and executed
Python code.

### Results

All 20 examples completed with valid note tables: 0 invalid outputs, 0 request
failures, 20 conversations, and 0 harness API requests. Aggregate unweighted
means over the 20 examples:

| Metric | `v0` ChatGPT | `v5-step-events` ChatGPT | Delta |
| --- | ---: | ---: | ---: |
| `F-measure_no_offset` | 0.7607 | 0.7906 | +0.0298 |
| `Precision_no_offset` | 0.7635 | 0.8322 | +0.0686 |
| `Recall_no_offset` | 0.7581 | 0.7716 | +0.0135 |
| `F-measure` | 0.7438 | 0.7411 | -0.0027 |
| `Onset_F-measure` | 0.9962 | 0.9521 | -0.0440 |
| `Offset_F-measure` | 0.9851 | 0.9491 | -0.0360 |

| Instrument | N | `v0` primary F1 | `v5` primary F1 | Primary delta | `v0` offset-aware F1 | `v5` offset-aware F1 | Offset-aware delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| piano | 5 | 0.9500 | 0.8878 | -0.0621 | 0.8992 | 0.8140 | -0.0851 |
| acoustic guitar | 5 | 0.9333 | 0.9166 | -0.0167 | 0.9333 | 0.8890 | -0.0444 |
| electric guitar | 5 | 0.4167 | 0.5778 | +0.1611 | 0.4167 | 0.5111 | +0.0944 |
| violin | 5 | 0.7430 | 0.7801 | +0.0371 | 0.7261 | 0.7502 | +0.0241 |
| All | 20 | 0.7607 | 0.7906 | +0.0298 | 0.7438 | 0.7411 | -0.0027 |

Offline error analysis (descriptive only) reported timing-independent pitch
accuracy `0.7427`, aligned pitch accuracy `0.8591`, mean absolute semitone
error `2.0984`, octave error rate `0.1141` (51 notes), and mean absolute onset
deviation `0.0928` beats, with 0/20 invalid examples. Compared with `v0`,
aligned pitch accuracy, mean absolute semitone error, and octave error rate
improved, while timing-independent pitch accuracy and onset F-measure fell.
Primary F1 improved on 5 examples and regressed on 5; the largest gain was
`5094-electric_guitar` (`0.0000` to `1.0000`), and the largest regression was
`13746-piano` (`0.8906` to `0.4390`, 18 predicted notes for 64 references).

### Run files

Under `runs/v5-step-events/external-01/`:

- `external_transcript.json`: exact raw transcript with recorded provenance
  fields.
- `responses.json`: standard run records with parsed predictions and
  per-example external metadata.
- `predictions/<id>.txt`: canonical note-table predictions.
- `report.json` and `report.md`: aggregate, per-instrument, and per-example
  `mir_eval` scores plus setup provenance.

See `experiments/llm/PROMPTS.md` for the per-example comparison with the `v0`
ChatGPT baseline and the direct API audio/CQT baselines and their caveats.
