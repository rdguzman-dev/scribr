# LLM evaluation on the 40-example human baseline subset

This directory preserves the earlier 40-example run. The finalized human
evaluation subset has 20 examples; this historical bundle is kept unchanged
for provenance and does not describe the final subset.

Completed on December 4, 2026: all 40 selected examples were attempted and
included in the aggregate scores. The primary pitch-and-onset F1 is
**0.0836283180**; secondary offset-aware F1 is **0.0366583190**.

| Instrument | Examples | Valid answers | Request failures | Pitch/onset F1 | Offset-aware F1 |
| --- | --- | --- | --- | --- | --- |
| Piano | 10 | 6 | 4 | 0.0801 | 0.0728 |
| Acoustic guitar | 10 | 9 | 1 | 0.0676 | 0.0170 |
| Electric guitar | 10 | 7 | 3 | 0.0685 | 0.0215 |
| Violin | 10 | 7 | 3 | 0.1183 | 0.0354 |
| All | 40 | 29 | 11 | 0.0836 | 0.0367 |

There were 40 API requests, zero cache hits, 29 parseable answers, and 11
timeout/connection failures. There were no completed answers rejected for
invalid table format. A parseable answer is not necessarily musically correct;
transcription accuracy remains low. All failures are retained as empty scoring
predictions, not dropped from the mean.

Total measured run time was 2,240.226 seconds (about 37 minutes 20 seconds),
or 56.006 seconds per example. API attempt time was 2,236.583 seconds including
network time. Prompt token usage is recorded for reported attempts; the total
is `null` because usage was unavailable for the 11 failed attempts. No total
is estimated.

The saved prediction files were independently re-scored offline. All aggregate,
per-instrument, and per-example metrics match `report.json` to within `1e-12`.
All 40 source WAV/reference hashes, selected IDs, recorded prompts, and frozen
settings were checked. The publishable files were also checked for configured
API keys; none were present. No additional API calls were used for verification.

This directory publishes the earlier LLM results on the 40-example human
evaluation subset, rather than the earlier four-example pilot or
prompt-validation set. It is intentionally outside the ignored
`experiments/llm/artifacts/` tree so the predictions, reports, and raw answer
records can be committed together.

## Inputs and frozen method

- Source manifest: the 40-example [human baseline manifest](../../../human_baseline/artifacts/manifest.json)
  as it existed at commit `29ffd5b`; the live manifest now contains the final
  20 examples.
- Manifest SHA-256: `1140bc9b80072b71383ac60e98982345153797271c1415a1484b23f31e3e7f52`
  (the 40-example manifest used by this run).
- Source code commit: `29ffd5b97e12ff74c4249ea20500dc1213d262a7`.
- Selection: all 40 manifest examples in order, 10 each for piano, acoustic
  guitar, electric guitar, and violin; test split, sample seed `42`.
- Inputs: the committed WAVs from PR #70, verified against every WAV and
  reference hash before the first API request. No recreated audio was used for
  evaluation.
- Provider/model: Qwen / `qwen3.8-omni-flash`.
- Prompt: immutable `v0`, kept as the default after the validation study in
  [PROMPTS.md](../../PROMPTS.md). The prompt and request settings are fixed
  before scoring this test subset; no prompt selection uses these scores.
- Generation: temperature `0`, output budget `8192`, provider-default thinking.
- Timing: manifest sample rate `22050` Hz and tempo `120` BPM; predictions use
  quarter-note beats and local 0.25-beat quantization.
- Preprocessing: leading-silence trimming at normalized amplitude `2/32768`,
  with the removed duration restored before quantization.
- Request budget: one attempt per example, 90-second timeout, and a minimum
  15-second interval between request starts.
  The configured timeout is not a strict wall-clock cap for the streaming
  transport: some observed requests exceed 90 seconds. Records retain their
  actual measured durations; the method is not changed mid-run.
- Invalid or failed answers remain empty predictions in the 40-example mean.
  They are counted and described separately in the records and reports.
- No reference note identities or timings are sent to the provider. References
  are used locally for scoring only.

## Run files

The frozen run is under `runs/v0/qwen-v0-20261204/`:

- `predictions/<id>.txt`: one canonical pitch/onset/offset note table per
  selected example. Invalid answers have an empty scoring prediction; use the
  run record to distinguish them from a valid silence prediction.
- [responses.json](runs/v0/qwen-v0-20261204/responses.json): the complete setup, exact prompts, raw answers, parsed
  predictions or `null`, failure reasons, provider token usage, and timings.
- [report.json](runs/v0/qwen-v0-20261204/report.json): aggregate, per-instrument, and per-example `mir_eval` scores,
  source manifest, selected IDs, parameters, and environment metadata.
- [report.md](runs/v0/qwen-v0-20261204/report.md): readable score tables.

The 11 failed example IDs are `4572-electric_guitar`, `3358-violin`,
`17870-piano`, `2848-acoustic_guitar`, `19349-electric_guitar`, `1041-piano`,
`7623-piano`, `14719-electric_guitar`, `19309-violin`, `13848-violin`, and
`11029-piano`. Their individual reasons and measured durations are retained
in the run record.

The primary metric is `F-measure_no_offset` (pitch and onset); `F-measure`
(pitch, onset, and offset) is secondary. These are unweighted means across
all 40 examples, including failed requests. Do not compare these directly
with the old human pilot or the four-example LLM pilots, which used different
recordings. Compare approaches on this same 40-example manifest.

## Reproduction

From the repository root, with `QWEN_API_KEY` and `QWEN_BASE_URL` in the ignored
`.env`, the run command was:

```bash
uv run --env-file .env python -m experiments.llm.evaluate \
  --provider qwen --model qwen3.8-omni-flash --prompt-version v0 \
  --manifest experiments/human_baseline/artifacts/manifest.json \
  --max-examples 40 --max-attempts 1 \
  --min-interval-seconds 15 --timeout-seconds 90 --trim-leading-silence \
  --cache-dir experiments/llm/artifacts/human-baseline-cache \
  --artifacts-dir experiments/llm/results/human_baseline \
  --run-name qwen-v0-20261204
```

For a later run, omit `--run-name` to create a unique output directory; the
published run cannot be overwritten. Successful response caching remains in
the ignored artifacts tree, not in this results bundle. A fully independent
repeat also requires `--no-cache` and makes new API requests. No additional
requests or configuration changes are used to improve this run's test score.
