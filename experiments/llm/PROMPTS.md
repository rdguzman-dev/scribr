# LLM prompt experiments

The registry in `src/scribr/llm/prompts.py` preserves every scored version.
Create a new ID for a new change; never edit an old scored template or remove
a losing version. Each variant below changes one instruction relative to `v0`.
For Qwen, the complete provider-specific `v0` text matches the earlier
implementation byte for byte, including Qwen timing instructions. OpenAI uses
the base instructions without Qwen's timing suffix.

| Version | Change | Hypothesis |
| --- | --- | --- |
| `v0` | Existing instructions. | Establish the reference score. |
| `v1-control` | Reword the table request without changing meaning. | Measure sensitivity to a neutral wording change. |
| `v2-attacks` | Emphasize every separate audible re-attack. | Reduce merged or omitted repeated notes. |
| `v3-timing` | Add a per-timestamp seconds-to-beats check. | Reduce timing-unit errors and improve onset matching. |
| `v4-midi-events` | Use continuous-time MIDI note rows instead of scientific pitch names. | MIDI numbers will reduce pitch-name errors while preserving timing. |
| `v5-step-events` | Use integer 16th-note step indices instead of decimal beat times. | Native integer steps will reduce timing conversion and onset drift errors. |
| `v6-step-tokens` | Use a fixed-length 64-token dataset pitch sequence. | The fixed 64-step token grid will improve quantized onset and offset accuracy. |

## Validation protocol

The initial study uses `qwen3.8-omni-flash`, temperature `0`, the four-example
`validation_config.json` (seed `42`, reservoir sampling), 120 BPM, 22,050 Hz,
0.25-beat output quantization, and leading-silence trimming at `2/32768`.
Request settings are fixed at one attempt, a 90-second timeout, a 15-second
minimum interval, and the unchanged 8,192-token output budget. No reference
notes or evaluated examples are used as demonstrations. The test split is
reserved for the final comparison.

Each run retains the complete #62 run record, predictions, errors, and report
under `artifacts/prompt-validation/runs/<version>/validation-20261130/`.
The shared input manifest, WAVs, and references stay at the study root; the
source hashes and selected IDs are recorded in each report. These local
generated artifacts are Git-ignored and must be retained with the study.

The old test pilot is not `v0` for this study: it used different clips and
omitted Qwen temperature. Compare new versions only on the same validation
manifest and request settings.

## Results and decisions

Live validation on November 30, 2026, used the selected IDs `22771-piano`,
`59711-acoustic_guitar`, `29551-electric_guitar`, and `18151-violin` for every
version. The saved input manifest's SHA-256 is
`ff3c191bb5d51d3d7b6080a8b7217ebbc6a76e17e73d636584b365617e9f5393`.

| Version | Pitch/onset F1 | Offset-aware F1 | Primary delta vs. `v0` | Rejected outputs | Request failures | Total seconds | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v0` | 0.2692 | 0.2500 | 0.0000 | 0 | 2 | 238.282 | Keep as the reference and default. |
| `v1-control` | 0.1003 | 0.0000 | -0.1689 | 0 | 1 | 210.306 | Keep as the control only. |
| `v2-attacks` | 0.3285 | 0.2273 | +0.0593 | 0 | 1 | 285.045 | Drop from promotion for now; retain the version and outputs. |
| `v3-timing` | 0.1451 | 0.0874 | -0.1241 | 0 | 1 | 225.171 | Drop from promotion; retain the version and outputs. |

There were exactly 16 API requests and zero cache hits. All 11 completed
answers parsed successfully. Five requests hit the time/connection limit;
these remain empty predictions in the four-example means, not omitted cases.
Their unavailable usage stays `null` with a reason. Raw answers, failures,
token usage, prompt lengths, and per-example timings remain in the run records.
Offline comparisons against `v0` are saved under
`artifacts/prompt-validation/comparisons/<version>/` as JSON and Markdown,
including fixed/broken IDs and onset-matched pitch confusion matrices.

Keep `v0` as the reference and `v1-control` as the control. A treatment is only
a candidate for a larger validation run if its primary improvement exceeds
the observed absolute control shift without increasing the invalid count.
Otherwise drop it from promotion while retaining its code and outputs. With
four examples and no repeated runs, this is a pilot decision rather than a
claim of statistical significance or reliable generalization.

The observed absolute control shift is `0.1689` F1. The attack variant's
`0.0593` gain does not clear it, and offset-aware F1 decreased. The timing
variant decreased both metrics. No treatment is promoted based on this pilot.
The control's large shift and the five timeouts make a larger, repeated
validation study necessary before attributing a gain to prompt semantics.
These are actual live scores, not mocked test results, and they are not
comparable to the earlier test-split Qwen pilot. No final test comparison was
used to make the decisions above.

## OpenAI provider pilot

On December 23, 2026, a bounded live run evaluated OpenAI `gpt-6.3-astra` on
the same four selected IDs as the Qwen `v0` comparison above. It used one
attempt per example, a 90-second timeout, a 15-second minimum interval, the
8,192-token output budget, leading-silence trimming, and no response cache.
All four requests completed with valid tables and zero cache hits. The run
recorded 1,634 provider-reported input tokens and saved predictions, raw
responses, metrics, and per-example/attempt timing under
`artifacts/openai-validation/runs/v0/gpt-6.3-astra-v0-20261223/`.

| Provider / model | Prompt text | Pitch/onset F1 | Offset-aware F1 | Failed examples | Total seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen / `qwen3.8-omni-flash` | `v0` plus Qwen timing instructions | 0.2692 | 0.2500 | 2 | 238.282 |
| OpenAI / `gpt-6.3-astra` | `v0` base instructions | 0.3527 | 0.3527 | 0 | 96.435 |

OpenAI used fixed `medium` reasoning, `store: false`, no sampling temperature,
and a non-streaming Responses request. These descriptive differences are not
a controlled provider-only comparison: the prompt text and generation settings
also differ, and four examples do not establish generalization.

The freshly materialized manifest has SHA-256
`e2e1760a54667f59edc37485312e22f791415903a72658481bae107d4baab593`.
The historical study records
`ff3c191bb5d51d3d7b6080a8b7217ebbc6a76e17e73d636584b365617e9f5393`, but its
generated artifacts are not present in this checkout. Selected IDs
were verified against the historical record; byte-for-byte WAV equality with
that older run could not be independently checked.


## GPT-6.3 Astra controlled experiment (issue #188)

The full staged protocol, arms, fixed/isolated variables, repeat counts,
selection thresholds, request/cost caps, and held-out gate are in
[`ASTRA_PROTOCOL.md`](ASTRA_PROTOCOL.md). The offline harness, parser checks,
error analysis, timbre materialization, and external-transcript scoring are
implemented; no live #188 runs have been executed yet.

### Confirmed observations

Confirmed from the saved `openai-human-rerun` and `openai-validation`
artifacts, not inferred from this code change:

- On the 20-example human subset, electric guitar and violin have
  `F-measure_no_offset` near zero while `Onset_F-measure` is substantially
  higher.
- Two repeat runs on identical inputs differ: primary F1 `0.2175` versus
  `0.1740`.

### Hypothesis registry (unconfirmed)

| Arm | Hypothesis | Status |
| --- | --- | --- |
| `v4-midi-events` | Simplified MIDI rows reduce pitch-name errors without changing timing semantics. | Hypothesis; Stage 1 screen pending. |
| `v5-step-events` | Integer step indices remove seconds-to-beats conversion and timing drift. | Hypothesis; Stage 1 screen pending. |
| `v6-step-tokens` | Fixed 64-token sequences improve quantized onset and offset alignment. | Hypothesis; Stage 1 screen pending. |
| Effort/budget factorial | `high` effort and a larger output budget reduce truncation and pitch errors independently. | Hypothesis; Stage 1b pending. |
| CQT / audio+CQT | A fixed MIDI-aligned spectrogram improves pitch accuracy and timing drift. | Hypothesis; Stage 1c pending. |
| Timbre sensitivity | Errors differ across piano, guitars, violin, and pure sine. | Hypothesis; Stage 2b pending. |
| ChatGPT / tool-assisted | External and tool-assisted inference differ from direct API runs. | Descriptively supported on the human evaluation subset: ChatGPT-interface audio primary/offset-aware F1 `0.7607`/`0.7438` (20/20 valid, 0 tools) vs. direct API human-subset audio `0.2175`/`0.2005`; not controlled because preprocessing and interface settings differ. Kept as a separate baseline. |

### Dropped configurations

No #188 configurations have been dropped yet because no live runs have been
executed. Record every dropped arm here with its hypothesis, scores, paired
deltas, invalid/failure counts, error analysis, and reason for dropping; keep
the prompt version and artifacts.

## ChatGPT interface baseline on the human evaluation subset (issue #190)

On January 1, 2027, GPT-6.3 Astra ran through the official ChatGPT web
interface on the finalized 20-example human evaluation subset
(`experiments/human_baseline/artifacts/manifest.json`, manifest SHA-256
`0bd81723f091d4975506bce4cd5f285bb34e3dbe29c4cab2fde7a1a8806357c0`).
The run used the immutable `v0` prompt with audio input, a fresh isolated
conversation per example, and the committed manifest WAVs uploaded directly
without resynthesis, file substitution, or leading-silence trimming. No
reference notes were shown. The recorded environment is `{"product":
"ChatGPT", "interface": "web", "model": "gpt-6.3-astra", "tools_allowed":
true}`; all 20 examples recorded `conversation_state` as `fresh conversation`
and an empty `tool_use` list, so the protocol is `chatgpt` rather than
`tool_assisted`. The run used 20 conversations (one user turn and one
assistant response each) and no harness API requests. Prompt parameters were
audio input, 0.25-beat quantization, and time origin `0.0`; the web interface
exposed no generation settings, so `generation_options` remains empty.

The 20 responses were collected into an external transcript (SHA-256
`3249ad692e6b91209d42e450a946e46944bd1aa10764c167cc846b545578447b`) and
scored offline with `experiments/llm/external.py`. All 20 examples produced
valid note tables: 0 invalid outputs and 0 failures. The transcript and scored
run are preserved under
`experiments/llm/results/astra_chatgpt/runs/v0/external-01/`, and the
concrete run procedure is in `experiments/llm/results/astra_chatgpt/README.md`.

| Metric | Score |
| --- | ---: |
| `F-measure_no_offset` | 0.7607 |
| `Precision_no_offset` | 0.7635 |
| `Recall_no_offset` | 0.7581 |
| `F-measure` | 0.7438 |
| `Onset_F-measure` | 0.9962 |
| `Offset_F-measure` | 0.9851 |

Per-instrument primary and offset-aware F1:

| Instrument | N | `F-measure_no_offset` | `F-measure` |
| --- | ---: | ---: | ---: |
| piano | 5 | 0.9500 | 0.8992 |
| acoustic guitar | 5 | 0.9333 | 0.9333 |
| electric guitar | 5 | 0.4167 | 0.4167 |
| violin | 5 | 0.7430 | 0.7261 |
| All | 20 | 0.7607 | 0.7438 |

Per-example primary and offset-aware F1:

| Example | Instrument | Primary F1 | Offset-aware F1 |
| --- | --- | ---: | ---: |
| `819-electric_guitar` | electric_guitar | 1.0000 | 1.0000 |
| `8024-piano` | piano | 0.8750 | 0.8750 |
| `3358-violin` | violin | 1.0000 | 1.0000 |
| `13825-violin` | violin | 0.7475 | 0.7273 |
| `1041-piano` | piano | 1.0000 | 1.0000 |
| `976-acoustic_guitar` | acoustic_guitar | 1.0000 | 1.0000 |
| `3070-electric_guitar` | electric_guitar | 0.2500 | 0.2500 |
| `7164-violin` | violin | 0.0000 | 0.0000 |
| `7623-piano` | piano | 1.0000 | 1.0000 |
| `16559-acoustic_guitar` | acoustic_guitar | 1.0000 | 1.0000 |
| `869-violin` | violin | 1.0000 | 1.0000 |
| `6515-acoustic_guitar` | acoustic_guitar | 1.0000 | 1.0000 |
| `21295-electric_guitar` | electric_guitar | 0.0000 | 0.0000 |
| `17856-violin` | violin | 0.9677 | 0.9032 |
| `13746-piano` | piano | 0.8906 | 0.8906 |
| `9115-piano` | piano | 0.9841 | 0.7302 |
| `212-acoustic_guitar` | acoustic_guitar | 1.0000 | 1.0000 |
| `5094-electric_guitar` | electric_guitar | 0.0000 | 0.0000 |
| `3349-acoustic_guitar` | acoustic_guitar | 0.6667 | 0.6667 |
| `3039-electric_guitar` | electric_guitar | 0.8333 | 0.8333 |

Offline error analysis was generated for the external run as descriptive
evidence. Timing-independent pitch accuracy was `0.7950`, aligned pitch
accuracy `0.8043`, mean absolute semitone error `3.3659`, octave error rate
`0.1233` (63 notes), and mean absolute onset deviation `0.0837` beats, with
0/20 invalid examples. Most remaining error was concentrated in
`7164-violin`, `21295-electric_guitar`, and `5094-electric_guitar`, where
onset F-measure was `0.9818`-`1.0000` but pitch/onset F1 was `0.0000`; the
three errors are pitch/octave errors rather than timing misses.

### Differences from the direct API baselines

On the same human evaluation subset, the saved direct API audio baseline
(`artifacts/openai-human-rerun/runs/v0/gpt-6.3-astra-v0-human-trimmed` and
its repeat) scored primary/offset-aware F1 `0.2175`/`0.2005` and
`0.1740`/`0.1677`, with 0 invalid outputs. The ChatGPT-interface run's
`0.7607`/`0.7438` is `+0.5432` primary F1 above the first direct API repeat
and `+0.5868` above the second, with per-instrument primary F1 improvements
over the first repeat for piano (`0.9500` vs. `0.5843`), acoustic guitar
(`0.9333` vs. `0.2570`), electric guitar (`0.4167` vs. `0.0167`), and violin
(`0.7430` vs. `0.0122`). This is not a controlled interface comparison: the
direct API baseline applied leading-silence trimming (its prompt duration was
`16.9917460317` beats for the first example versus `17` for the untrimmed
committed WAV) and recorded API settings (`medium` reasoning, `25000`
max-output tokens, three attempts, 180-second timeout, `store: false`), while
the web interface's generation settings were not exposed. Two direct API
repeats also differed by `0.0435` primary F1, much less than the observed
interface gap.

The direct API Stage 3 validation baselines on the separate 20-example
`astra_validation_config.json` manifest (seed 42) had mean primary/offset-aware
F1 `0.1303`/`0.1055` for audio and `0.5268`/`0.2982` for `cqt`. The ChatGPT
baseline's `0.7607`/`0.7438` is numerically higher than both, but those
baselines use different examples and the `cqt` arm sends a fixed spectrogram
image rather than audio only; no direct API `cqt` run exists on the human
subset, so these differences are descriptive rather than paired comparisons.

No provenance fields were omitted: the transcript records the exact prompts,
shown input names and WAV SHA-256 hashes, model environment, fresh
conversation state, empty tool-use lists, and raw responses. As with any
external transcript, provider-reported token usage and API timing are
unavailable. The run is kept as a separate external baseline and was not used
to select prompts or generation settings.
