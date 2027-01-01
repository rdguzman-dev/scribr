# GPT-6.3 Astra controlled transcription experiment

This protocol implements the experiment design in issue #188. It is a
staged, cost-capped plan for investigating GPT-6.3 Astra transcription. The
harness and offline checks are implemented; the live study is not run by the
automated checks.

## Confirmed observations and hypotheses

**Confirmed observations** (from the saved runs named in issue #188,
`artifacts/openai-human-rerun/` and `artifacts/openai-validation/`):

- On the 20-example human subset, `F-measure_no_offset` is near zero for
  electric guitar and violin while `Onset_F-measure` is substantially higher.
- Two repeat runs on identical inputs differ: primary F1 `0.2175` versus
  `0.1740`.

**Hypotheses to test** (not confirmed findings):

- The pitch/onset gap is caused by timing-unit or beat-conversion errors, by
  octave/harmonic confusion, or by the `v0` scientific-pitch note-table format.
- `medium` reasoning and the combined `8192`-token budget truncate reasoning
  or limit pitch analysis; raising reasoning effort and output budget should
  reduce errors. Effort and budget are separate factors.
- Native audio only may lose pitch detail; a deterministic MIDI-aligned CQT,
  or audio plus CQT, may improve pitch accuracy.
- Errors are timbre-dependent; a pure-sine control separates pitch-detection
  errors from timbre-dependent errors.
- Direct API inference and ChatGPT/tool-assisted inference differ because of
  tools and conversation state; tool assistance is a separate baseline, not an
  arm mixed with direct API runs.

Error-analysis output is descriptive. A cause becomes a confirmed finding only
after a controlled arm shows a repeatable change on validation examples and is
recorded in `PROMPTS.md` under results/decisions.

## Fixed variables

Unless an arm explicitly isolates one of them, keep these fixed:

- Model: `gpt-6.3-astra`; provider: OpenAI Responses API.
- Dataset split: `validation`; the same selected IDs and reference/WAV hashes.
- Synthesis: 22,050 Hz, 120 BPM, velocity 80, gain 1.0, 0.5 s release tail.
- Preprocessing: leading-silence trimming at `2/32768`; 0.25-beat output
  quantization.
- Request policy: `max_attempts=1`, 90-second timeout, 15-second minimum
  interval, `store: false`, no sampling temperature.
- Scoring: the shared `mir_eval` options and report code, including invalid
  and failed examples as empty predictions in the denominator.
- CQT grid: fixed MIDI A0-C8 (88 semitones) and sixteenth-note time steps
  derived from the clip tempo; never reference notes.

Change one factor at a time. `compare.py` keeps strict prompt-only comparison
as its default; `--arm` explicitly reports allowed differences in prompt
format, reasoning effort, output budget, input representation, or timbre.

## Stages, caps, and stopping rules

| Stage | Work | Arms | Requests cap | Stop / advance rule |
| --- | --- | --- | ---: | --- |
| 0 | Offline plumbing and parser checks; error analysis of existing saved runs | None | 0 | All offline tests pass; no provider requests. |
| 1a | Prompt-format screen on 4 validation examples | `v0`, `v4-midi-events`, `v5-step-events`, `v6-step-tokens` (one run each, shared `v0`) | 16 | Advance any format whose primary F1 improves by more than `0.0435` (the observed repeat-run spread) with no invalid increase; `v0` retained. |
| 1b | Effort/budget screen on the same 4 examples | `medium/8192` (`v0` baseline), `high/8192`, `medium/16384`, `high/16384` | 16 | Advance a setting if it beats its paired effort/budget control; separate the two factors. |
| 1c | Input-representation screen on the same 4 examples | `audio` (`v0` baseline), `cqt`, `audio_cqt` | 12 | Advance if primary F1 or timing-independent pitch accuracy improves with no invalid increase. |
| 1 | Small-screen total (new requests) | Up to 9 distinct arms | 44 | Stop if no arm improves beyond the control threshold or invalid count rises. |
| 2 | Repeat promising configurations on 4 examples with fresh run names and `--no-cache` | Up to 2 arms x 3 fresh repeats each | 24 | Require the mean paired gain to exceed the repeat spread and at least 2 of 3 repeats to improve; drop otherwise. |
| 2b | Timbre sensitivity | 4 source melodies x 5 timbres (4 instruments + sine) in one frozen-config run | 20 | Descriptive diagnosis; no tuning on test. |
| 3 | Larger validation confirmation using `astra_validation_config.json` (20 examples, seed 42) | Up to 2 finalists x 2 repeats | 80 | Freeze a configuration only if primary F1 improves over `v0` with no invalid increase and the improvement exceeds its repeat spread. |
| 4 | Single held-out test comparison | Frozen finalists plus `v0` on `config.json` test examples | 20 | Run once only after configurations are frozen; no prompt/setting selection on test. |

Hard stop: do not exceed the per-stage request cap. Every arm uses
`max_attempts=1`, so one example consumes at most one paid request and a failed
request still consumes an attempt in the cap. Cost is additionally bounded by
`max_output_tokens`: Stage 1 arms stop at `8192` or `16384` per request
(at most 720,896 combined output/reasoning tokens), Stage 2 at `16384` per
request (at most 393,216), Stage 2b at the frozen setting (at most 327,680),
Stage 3 at the frozen setting (at most 1,310,720), and Stage 4 at the frozen
setting (at most 327,680). These token caps plus the request caps are the hard
cost limits; provider-reported input tokens are recorded for audit but are not
estimated locally. If any stage reaches its request or token cap, or a
provider-reported run exceeds the stage's planned spend, stop that stage and
record the partial result; do not launch additional arms without a new
protocol revision.

## Arm commands

Use the existing default validation root or a fresh per-stage artifacts root.
Run the same four IDs (`22771-piano`, `59711-acoustic_guitar`,
`29551-electric_guitar`, `18151-violin`) for Stage 1 screens:

```bash
# Prompt formats (Stage 1a)
uv run --env-file .env python -m experiments.llm.evaluate \
  --model gpt-6.3-astra --prompt-version v4-midi-events \
  --config experiments/llm/validation_config.json --max-examples 4 \
  --max-attempts 1 --max-output-tokens 8192 --reasoning-effort medium \
  --trim-leading-silence --min-interval-seconds 15 --timeout-seconds 90 \
  --artifacts-dir experiments/llm/artifacts/astra-stage1 \
  --run-name midi-events-medium-8192

# High reasoning with the same output budget (Stage 1b)
uv run --env-file .env python -m experiments.llm.evaluate \
  --model gpt-6.3-astra --prompt-version v0 \
  --reasoning-effort high --max-output-tokens 8192 \
  --config experiments/llm/validation_config.json --max-examples 4 \
  --max-attempts 1 --trim-leading-silence \
  --min-interval-seconds 15 --timeout-seconds 90 \
  --artifacts-dir experiments/llm/artifacts/astra-stage1 \
  --run-name v0-high-8192

# CQT and combined representations (Stage 1c)
uv run --env-file .env python -m experiments.llm.evaluate \
  --model gpt-6.3-astra --prompt-version v0 \
  --input-representation audio_cqt --reasoning-effort medium \
  --max-output-tokens 8192 \
  --config experiments/llm/validation_config.json --max-examples 4 \
  --max-attempts 1 --trim-leading-silence \
  --min-interval-seconds 15 --timeout-seconds 90 \
  --artifacts-dir experiments/llm/artifacts/astra-stage1 \
  --run-name v0-audio-cqt-medium-8192
```

Other Stage 1 arms use the same command with `--reasoning-effort high`,
`--max-output-tokens 16384`, `--input-representation cqt`, or the other prompt
versions. Stage 2 repeats add `--no-cache` and a fresh `--run-name`. Stage 3
uses `--config experiments/llm/astra_validation_config.json --max-examples 20`.
Stage 4 uses `--config experiments/llm/config.json` only after the freeze
decision.

Compare runs with `--arm` for single-factor arms, and strict `compare.py` for
prompt-only comparisons:

```bash
uv run python -m experiments.llm.compare \
  <baseline-run> <candidate-run> --arm \
  --output-dir experiments/llm/artifacts/astra-stage1/comparisons/<name>
```

## Timbre sensitivity

Prepare identical reference melodies across all four instruments and a
deterministic pure-sine control from a validation manifest:

```bash
uv run python -m experiments.llm.timbre \
  --manifest experiments/llm/artifacts/astra-stage1/manifest.json \
  --output-dir experiments/llm/artifacts/astra-timbre
```

The timbre manifest records every WAV/reference SHA-256 and labels each
example group (`piano`, `acoustic_guitar`, `electric_guitar`, `violin`,
`sine`). Run it with a frozen configuration; per-group report metrics compare
timbre sensitivity without changing the melody.

## Error analysis

Run offline over any saved run's `responses.json`, predictions, and references:

```bash
uv run python -m experiments.llm.error_analysis \
  --run experiments/llm/artifacts/astra-stage1/runs/v0/<run-name> \
  --output-dir experiments/llm/artifacts/astra-stage1/error-analysis/<run-name>
```

The JSON/Markdown output reports aggregate and per-example signed semitone
error, octave error, harmonic confusion, onset drift by note position
(including quartiles and linear slope), pitch accuracy independent of timing,
onset-matched accuracy, and invalid/failure counts. It makes no API requests.

## ChatGPT and tool-assisted baseline protocol

Run these as separate baselines, never mixed with direct API arms. For each
selected validation ID, record a transcript JSON with schema version 1 and:

- `protocol`: `"chatgpt"` or `"tool_assisted"`.
- `model`, `environment`, and `parameters` (including quantization and input
  representation).
- `prompt_version` and the exact full prompt shown.
- Per example: `id`, exact `prompt`, `shown_inputs` as name/SHA-256 pairs,
  `model_environment`, `conversation_state` (for example fresh conversation
  or exact prior-turn summary), `tool_use` list, and raw model response.
- No reference notes or evaluated answers may be shown.

Prepare exact prompts, shown-input hashes, and response files for a manifest:

```bash
uv run python -m experiments.llm.chatgpt prepare \
  --manifest path/to/manifest.json \
  --output-dir path/to/prepared \
  --prompt-version v0 --model gpt-6.3-astra
```

Run each example in an isolated fresh conversation, upload only the listed
committed WAV, paste the exact prompt from `prompt_packet.md`, and save the raw
response in `responses/<id>.txt`. If any response uses a tool, edit
`prepared.json` to set `protocol` to `tool_assisted` and record the exact
environment, conversation state, and `tool_use` list. Then collect and score
the transcript offline:

```bash
uv run python -m experiments.llm.chatgpt collect \
  --prepared path/to/prepared/prepared.json \
  --output path/to/transcript.json
uv run python -m experiments.llm.external \
  --transcript path/to/transcript.json \
  --manifest path/to/manifest.json \
  --output-dir experiments/llm/artifacts/astra-chatgpt/runs/v0/external-01
```

`external.py` copies the raw transcript, validates the provenance fields and
that each example's shown inputs include the manifest WAV SHA-256, parses
answers with the versioned parser, and writes standard `responses.json`,
predictions, and reports with zero harness API requests. Tool-assisted runs
retain the recorded tool calls and are compared as a separate baseline.

## Recording decisions

Before each live run, append the hypothesis and planned cap to `PROMPTS.md`.
After each stage, record aggregate and per-example scores, invalid/failure
counts, paired deltas, error-analysis findings, and keep/drop decisions.
Distinguish confirmed findings from speculation; retain dropped configurations
and their artifacts. Never select configurations or prompts using test scores.
