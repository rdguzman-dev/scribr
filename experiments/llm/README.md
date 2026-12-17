# Qwen and Gemini transcription

`scribr.llm.LLMTranscriber` implements the unchanged `Transcriber` protocol.
It receives synthesized mono floating-point audio, sample rate, and tempo.
`scribr.wav.encode_wav` encodes mono PCM16 WAV bytes in memory; the request
sends these bytes inline without a temporary file or a Files API upload.
Qwen is the default provider. Gemini is available only when explicitly
selected with `--provider gemini` or `LLMConfig(provider="gemini")`. Both
providers share the same WAV encoder, note-table parser, canonical `Melody`,
and evaluation metrics.

## Setup

Run `uv sync`. Qwen is the default, so set `QWEN_API_KEY` and `QWEN_BASE_URL`
in your terminal environment or ignored `.env`, and set `LLM_MODEL` to an
audio-input-capable Qwen model ID such as `qwen3.8-omni-flash`.
`SCRIBR_LLM_MODEL` remains a supported fallback; `LLM_MODEL` takes precedence
when present. There is no hardcoded model default. `--model` overrides either
environment variable. Keys are read only from the environment and never
placed in configs, prompts, reports, or caches.
Setting variables in one terminal does not set them in other terminals.
`.env` files are ignored by Git but are not automatically loaded.
To load a local `.env` containing `QWEN_API_KEY`, `QWEN_BASE_URL`,
`LLM_MODEL`, and optionally `SCRIBR_SOUNDFONT`, use uv's explicit
environment-file option:

```bash
uv run --env-file .env python -m experiments.llm.evaluate
```

Use this same prefix with the evaluation options below. Do not commit `.env`.

### Qwen3.8-Omni-Flash (default)

The Qwen base URL must match the key's region and workspace, for example
`https://WORKSPACE.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1`.
A console URL ending in `/api/v1` is normalized to `/compatible-mode/v1`
on the same host. Credentials or query parameters in the URL are rejected.

```bash
uv run --env-file .env python -m experiments.llm.evaluate \
  --model qwen3.8-omni-flash \
  --config experiments/llm/validation_config.json \
  --max-examples 4 --max-attempts 1 \
  --trim-leading-silence \
  --artifacts-dir experiments/llm/artifacts/qwen-pilot
```

`--base-url` overrides `QWEN_BASE_URL`. Qwen requests use the existing
`httpx2` dependency and Alibaba's streamed Chat Completions endpoint.
The request sends inline base64 WAV audio and requests text output only.
Model thinking settings are left at the provider default; reasoning chunks
are ignored. Only a completed final answer is parsed and cached. A missing
completion marker, output-limit finish, refusal, or malformed stream fails
within the same bounded retry budget. Qwen uses a 7 MiB WAV limit to leave
room for base64 under the provider's 10 MB encoded-data limit. Its cache
includes provider, regional endpoint, model, and request settings, so a
Gemini result is never reused for Qwen.

`scribr.llm.prompts` owns the full versioned text, including Qwen's file
duration and seconds-to-beats examples. There is no provider-specific prompt
suffix in the transcriber. `v0` preserves each provider's previous prompt
byte for byte. All versions request quarter-note beats and supply no evaluated
reference pitches or event times. Both providers now explicitly request
temperature `0`; the older Qwen pilot omitted temperature and is not a
controlled baseline for the new experiments.

`--trim-leading-silence` is optional and off by default. It crops leading
samples below a small amplitude floor, records their duration, and adds it back to
every returned onset and offset before quantizing onto the original grid.
The default `--silence-threshold` is `2/32768` in normalized amplitude,
about -84 dBFS, to exclude FluidSynth's low-level dither. Set it to `0` to
crop exactly zero samples only. Very quiet sounds below a nonzero floor
are treated as silence, so the threshold is explicit and reported. No
reference notes enter this processing. Cached tables remain relative to the supplied cropped audio; the
original time origin is restored on cache hits too. This preprocessing is
recorded in report parameters. It addresses models that reset time zero to
the first sounding note. It does not correct other timing or pitch errors.

Qwen credentials are read only from `QWEN_API_KEY`; the adapter does not
fall back to the Gemini key. Model Studio quotas and billing apply to live
requests. The unit tests mock the HTTP stream and make no paid calls.

### Gemini (explicit)

Select Gemini with `--provider gemini` or `LLMConfig(provider="gemini")`.
Set `LLM_API_KEY` (falling back to `GEMINI_API_KEY`) to your Gemini Developer
API key and `LLM_MODEL` to an audio-input-capable Gemini model ID. Keep Gemini
credentials separate from Qwen credentials.

```bash
uv run --env-file .env python -m experiments.llm.evaluate \
  --provider gemini --model GEMINI_MODEL_ID
```

The official `google-genai` dependency handles Gemini's inline audio requests
and provider responses. Its default HTTP transport, `httpx2`, is an explicit
dependency so connection failures and timeouts use the same bounded retry
handling as HTTP errors. SDK retries are disabled so `max_attempts` is the
total application request budget per clip. Requests use a configurable
timeout, a minimum interval, and exponential backoff for transient HTTP
failures. Invalid or incomplete tables also consume this same retry budget.
Authentication and other permanent HTTP errors fail immediately.

## Audio to melody

1. Validate mono finite floating-point audio in `[-1, 1]`, sample rate, and
   tempo. Empty or exactly zero audio returns an empty `Melody` locally.
2. Encode WAV bytes and build a prompt containing tempo, duration, and
   notation rules. No ground-truth notes, reference files, or dataset
   attributes are supplied to the provider.
3. Request only a CSV-like table, for example:

   ```text
   pitch, onset, offset
   C4, 0.25, 0.75
   F#4, 1.00, 1.50
   ```

4. Reject absent, blocked, or truncated responses. Use the existing
   `melody_from_text` parser, then enforce dataset pitches A0-C8, ordered
   non-overlapping notes, and offsets within the audio duration. Header-only
   output means silence; an empty response is an error. One Markdown fence
   is tolerated, but explanatory prose and malformed rows are rejected.
5. Round to 0.25-beat boundaries by default, rounding half steps upward.
   Bound offsets to the last grid point inside the clip and drop notes
   collapsed by rounding. `--unquantized` preserves validated raw timings.
   Leading rests, gaps, and repeated pitches stay separate. Returned times
   are quarter-note beats from the first audio sample, never seconds or MIDI.

The prompt asks for physical note releases rather than instrument tails.
Parsing cannot verify musical correctness; a valid table can still be an
inaccurate transcription. Actual quality requires a live evaluation.

## Evaluation

The default `validation_config.json` selects four validation examples with
seed `42` and reservoir sampling across the whole split, assigning one per
instrument. It uses the same synthesis settings as the algorithmic baseline.
The existing `config.json` selects test examples and must be passed explicitly
for the final comparison, after prompt development is finished.

With the dataset, FluidSynth, and `SCRIBR_SOUNDFONT` configured:

```bash
uv run python -m experiments.llm.evaluate
```

This preserves the common persistent `wav/`, `reference/`, and `manifest.json`
workflow. Each file is verified against its manifest hash before decoding.
To compare against the exact human/algorithmic baseline recordings instead:

```bash
uv run python -m experiments.llm.evaluate \
  --manifest experiments/human_baseline/artifacts/manifest.json
```

The manifest command requires those existing WAVs on disk, but no dataset or
SoundFont to resynthesize them. Do not substitute other recordings for missing
files. Both modes default to at most **4 examples**, even if the source config
or manifest is larger. `--max-examples 40` explicitly raises that cap.
For a config, the cap is applied before synthesis; changing materialization
settings requires a fresh `--artifacts-dir` to preserve manifest provenance.
Saved WAVs and references remain at that input root. Every invocation writes
its results to a new `runs/<prompt-version>/<run-name>/` subdirectory there.
The default run name is a UTC timestamp plus a random suffix. `--run-name`
sets a label; reusing a label within a version is rejected before any request,
so earlier reports and raw responses cannot be overwritten.

Useful controls:

```bash
uv run python -m experiments.llm.evaluate --unquantized
uv run python -m experiments.llm.evaluate --max-examples 8 --max-attempts 2 \
  --min-interval-seconds 2 --timeout-seconds 90 \
  --artifacts-dir experiments/llm/artifacts/eight
uv run python -m experiments.llm.evaluate --no-cache
```

By default, successful raw tables are cached under
`<artifacts-dir>/responses/` (by default under
`experiments/llm/artifacts/validation/`). `--cache-dir` changes this location;
`--no-cache` disables reuse and writing. For a custom location outside the
ignored artifacts tree, use the ignored `.scribr-llm-cache/` directory.
Cache keys cover encoded audio, tempo/duration prompt, model, prompt version,
and generation settings. Quantization is local, so both timing modes reuse
the same raw table without another request. Invalid cache entries are ignored.
Valid cache hits work without an API key, but still require the same model ID.
Successful clips are cached immediately. New cache entries also have a small
JSON sidecar with the original provider-reported usage and request duration.
Existing text-only entries remain valid: missing or corrupt usage metadata
never causes a new request or an invented token count.
Caching does not coordinate simultaneous processes or prevent charges for
failed requests. Four uncached, non-silent clips with three attempts allow
at most twelve API requests in one sequential run.

After its retry budget is exhausted, an invalid answer or failed API request
is recorded as invalid and scored as an empty prediction. Evaluation continues
through every selected example, so failures stay in the aggregate denominator.
The invalid count is printed separately; a valid header-only silence response
is not invalid. Bad input hashes, missing files, invalid configuration, and
local programming errors still stop the run. API credentials and provider error
payloads are never saved. The library's `transcribe()` still raises
`LLMTranscriptionError`; this scoring policy belongs to the LLM experiment.

The full prompt for the first selected example is printed before cache lookup
or the first request, including Qwen timing instructions. Each attempt's exact
prompt, including any format-repair suffix, is saved. No reference note table
or evaluated example's notes enter a prompt.

Run outputs are `predictions/*.txt`, `report.json`, and `report.md`, using common
`mir_eval` scoring and report utilities:

- Primary: **`F-measure_no_offset`**, combined pitch-and-onset F1.
- Secondary: **`F-measure`**, pitch, onset, and offset F1.

Reports include the complete source manifest, selected IDs, request/cache
counts, model, quantization, prompt version, generation settings, package
versions, and per-instrument/per-example metrics. A four-example pilot is
not a complete evaluation of the split. Compare approaches on identical IDs.

### Run records

Each run also writes `responses.json`, independently of the response cache.
Each run has its own directory, even when `--artifacts-dir` is reused. Records
are saved after each completed example, including invalid answers and cache
hits. The format is owned by `experiments/llm/records.py`:

- `schema_version`: currently `1`.
- `setup`: provider, model, generation options, parameters, prompt version,
  the exact first-example prompt and its character length, selected IDs,
  dataset selection configuration, and prediction timing units. A `null`
  generation option means it was left to the provider default.
- `examples`: one entry per selected example, in manifest order, with `id`,
  instrument, complete prompt, prompt length, `raw_response`, parsed
  `prediction` (`{"notes": [...]}` in quarter-note beats) or `null`, `status`
  (`valid`, `invalid`, or `failed`), `invalid_reason`, `elapsed_seconds`,
  `cache_hit`, `source`, prompt tokens, and token-usage reason.
- `attempts` within each example: every request, including rejected,
  truncated, or partially received answer text, its exact prompt, status,
  invalid reason, provider prompt tokens, and request elapsed seconds.
- `summary`: invalid count, completed count, total and per-example wall time,
  API request time, local cache reuse time, cache hits, and new prompt tokens.

Gemini usage comes from `usage_metadata.prompt_token_count`; Qwen requests
`stream_options.include_usage` and reads `usage.prompt_tokens`, including the
final usage-only stream event. These counts include the provider's audio
input accounting. If usage is absent, tokens are `null` with a reason, never
estimated. Example usage sums retries only when every attempt reported usage;
otherwise the individual known counts remain available in `attempts`.

For cache hits, `attempts` is empty and `api_elapsed_seconds` is zero. Any
saved prompt token count and `cached_api_elapsed_seconds` describe the original
request, not new usage. A legacy cache hit has `null` usage with a reason.
The summary's `new_prompt_tokens` excludes cached usage. `elapsed_seconds`
is local wall time, including waits or reuse; API request time includes network
time but excludes cache access, rate-limit waits, and retry backoff. Console
output labels cache reuse and prints primary and secondary F1, invalid count,
total time, and time per example.

## Prompt experiments

`--prompt-version` selects an immutable entry from `scribr.llm.prompts`:

- `v0`: unchanged baseline prompt.
- `v1-control`: reword only the table request, preserving its meaning.
- `v2-attacks`: emphasize separate audible attacks, including repeated pitches.
- `v3-timing`: add a per-timestamp seconds-to-beats check.

Each variant changes one instruction relative to `v0`, rather than building
on the previous variant. Change/hypothesis comments sit above the registry
entries. After a version has been scored, retain it unchanged and create a new
ID for the next idea. Frozen entries and exact-text regression tests protect
the scored versions. Cache keys include the rendered text, version ID, model,
audio, and generation settings; versions never share cached answers. Legacy
integer-version caches are not treated as responses for the new version IDs.

Keep the model, temperature, quantization, preprocessing, retry budget, and
selected WAVs fixed. Use validation data for all prompt decisions. The control
measures observed wording sensitivity, not a statistical confidence interval;
even temperature `0` does not guarantee a provider returns identical answers.
Do not select versions using test scores or supply evaluated reference notes.
Any future few-shot examples must come from outside the evaluation subset.
To repeat a study for output variability, use a fresh run name and `--no-cache`
for every version. A replay of successful cached answers is not an independent
model sample.

For a four-example study (at most 16 requests with one attempt per example):

```bash
for version in v0 v1-control v2-attacks v3-timing; do
  uv run --env-file .env python -m experiments.llm.evaluate \
    --model qwen3.8-omni-flash \
    --prompt-version "$version" --run-name my-validation-01 \
    --config experiments/llm/validation_config.json \
    --artifacts-dir experiments/llm/artifacts/prompt-validation \
    --max-examples 4 --max-attempts 1 --trim-leading-silence \
    --min-interval-seconds 15 --timeout-seconds 90
done
```

Compare any variant against the baseline without an API key or new requests:

```bash
uv run python -m experiments.llm.compare \
  experiments/llm/artifacts/prompt-validation/runs/v0/my-validation-01 \
  experiments/llm/artifacts/prompt-validation/runs/v2-attacks/my-validation-01 \
  --output-dir experiments/llm/artifacts/prompt-validation/comparisons/v2-attacks
```

The comparison consumes #62's `responses.json` and the saved report. It rejects
different models, providers, generation options, preprocessing, selected IDs,
dataset selection, WAV/reference hashes, tempos, or scoring tolerances. It
verifies the saved references before using them locally; they never enter a
provider request. Keep the input root alongside the runs when moving a study,
because report input paths are relative to each run directory.

Output includes metric deltas, fixed/broken IDs (increased/decreased per-example
pitch-and-onset F1, not necessarily perfect transcriptions), invalid output
and request-failure counts, elapsed time, prompt length, and pitch confusion
matrices. Matrix matches are one-to-one by onset only at the run's tolerance,
so wrong pitches appear off the diagonal instead of being filtered out.
Unmatched reference and predicted notes are reported separately. Cache reuse
is explicitly flagged so local reuse time is not interpreted as model speed.
An optional output directory saves both JSON and Markdown comparison reports.

Record every change, hypothesis, validation result, and keep/drop decision in
[`PROMPTS.md`](PROMPTS.md), including the losing versions. A four-example pilot
is a development check; confirm candidates on a larger validation sample before
the final held-out test comparison. The exact first prompt and ID also appear
in `report.json` under `setup`; per-example and repair prompts stay in the
shared run records.

For a larger validation study, increase `dataset.sample_size` in a separate
config and raise `--max-examples` as well. Use a new input artifacts root;
the existing four-example manifest must not be overwritten or silently
substituted. For the final test comparison, explicitly pass `--config
experiments/llm/config.json` and a separate `--artifacts-dir` for test inputs.

## Human evaluation subset

The finalized human evaluation subset has 20 examples, five per instrument. Use
the committed WAVs and references directly, and raise the default four-example
cap to cover the whole manifest:

```bash
uv run --env-file .env python -m experiments.llm.evaluate \
  --manifest experiments/human_baseline/artifacts/manifest.json \
  --max-examples 20
```

Add provider, model, run, and cache options as needed. The earlier 40-example
LLM run is preserved under
[`results/human_baseline`](results/human_baseline/README.md); it predates the
final subset. That bundle keeps the predictions, raw answer records, and
reports together outside the ignored artifacts tree.

When a saved run already covers the final subset, re-score its predictions
without calling the provider:

```bash
uv run python -m experiments.llm.rescore \
  --run experiments/llm/results/human_baseline/runs/v0/qwen-v0-20261204 \
  --manifest experiments/human_baseline/artifacts/manifest.json \
  --output-dir experiments/llm/results/human_baseline_20
```

`rescore.py` reads the saved `predictions/` and `responses.json`, verifies the
selected reference hashes, and writes filtered predictions plus new
`report.json` and `report.md`. Saved failed or invalid answers remain empty
predictions in the mean. It makes no API requests and does not modify the
source run.

## Offline tests

```bash
uv run pytest tests/test_llm_transcriber.py tests/test_qwen_transcriber.py tests/test_llm_experiment.py tests/test_wav_writer.py
uv run pytest
```

All LLM requests in tests are mocked. No API key, dataset download, or paid
requests are needed. The existing optional FluidSynth and Basic Pitch
artifact checks retain their normal skip conditions.
