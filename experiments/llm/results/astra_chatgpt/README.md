# GPT-6.3 Astra ChatGPT-interface baseline on the human evaluation subset

This bundle records the external ChatGPT-interface baseline requested by issue
#190. GPT-6.3 Astra transcribed the finalized 20-example human evaluation
subset (`experiments/human_baseline/artifacts/manifest.json`, SHA-256
`0bd81723f091d4975506bce4cd5f285bb34e3dbe29c4cab2fde7a1a8806357c0`)
using the committed WAV files directly. It is a separate external baseline,
not a direct API arm, and was not used to select prompts or settings.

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
shown WAV names/hashes. Every example used a fresh conversation, no tools were
used (`tool_use: []`), and the protocol is `chatgpt`. The recorded environment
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

## Run files

Under `runs/v0/external-01/`:

- `external_transcript.json`: exact raw transcript with all provenance fields.
- `responses.json`: standard run records with parsed predictions and
  per-example external metadata.
- `predictions/<id>.txt`: canonical note-table predictions.
- `report.json` and `report.md`: aggregate, per-instrument, and per-example
  `mir_eval` scores plus setup provenance.

See `experiments/llm/PROMPTS.md` for the comparison with the direct API
audio/CQT baselines and the observed caveats.
