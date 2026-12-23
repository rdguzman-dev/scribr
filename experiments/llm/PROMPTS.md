# LLM prompt experiments

The registry in `src/scribr/llm/prompts.py` preserves every scored version.
Create a new ID for a new change; never edit an old scored template or remove
a losing version. Each variant below changes one instruction relative to `v0`.
For Qwen and Gemini, the complete provider-specific `v0` text matches the
earlier implementation byte for byte, including Qwen timing instructions.
OpenAI uses the base instructions without Qwen's timing suffix.

| Version | Change | Hypothesis |
| --- | --- | --- |
| `v0` | Existing instructions. | Establish the reference score. |
| `v1-control` | Reword the table request without changing meaning. | Measure sensitivity to a neutral wording change. |
| `v2-attacks` | Emphasize every separate audible re-attack. | Reduce merged or omitted repeated notes. |
| `v3-timing` | Add a per-timestamp seconds-to-beats check. | Reduce timing-unit errors and improve onset matching. |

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
