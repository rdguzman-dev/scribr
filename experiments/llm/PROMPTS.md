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
| ChatGPT / tool-assisted | External and tool-assisted inference differ from direct API runs. | Hypothesis; evaluated as separate baselines. |

### Dropped configurations

No #188 configurations have been dropped yet because no live runs have been
executed. Record every dropped arm here with its hypothesis, scores, paired
deltas, invalid/failure counts, error analysis, and reason for dropping; keep
the prompt version and artifacts.
