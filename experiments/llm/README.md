# OpenAI and Qwen transcription

`scribr.llm.LLMTranscriber` implements the unchanged `Transcriber` protocol.
It receives synthesized mono floating-point audio, sample rate, and tempo.
`scribr.wav.encode_wav` encodes mono PCM16 WAV bytes in memory; the request
sends these bytes inline without a temporary file or a Files API upload.
OpenAI is the default provider. Qwen is available only when explicitly
selected with `--provider qwen` or the equivalent `LLMConfig` setting. Both
providers share the same WAV encoder,
note-table parser, canonical `Melody`, and evaluation metrics.

## Setup

Run `uv sync`. OpenAI is the default, so set `OPENAI_API_KEY` in your terminal
environment or ignored `.env`, and set `LLM_MODEL=gpt-6.3-astra`.
`SCRIBR_LLM_MODEL` remains a supported fallback; `LLM_MODEL` takes precedence
when present. There is no hardcoded model default. `--model` overrides either
environment variable. Keys are read only from the environment and never
placed in configs, prompts, reports, or caches.
Setting variables in one terminal does not set them in other terminals.
`.env` files are ignored by Git but are not automatically loaded.
To load a local `.env` containing `OPENAI_API_KEY`, `LLM_MODEL`, and
optionally `SCRIBR_SOUNDFONT`, use uv's explicit environment-file option:

```bash
uv run --env-file .env python -m experiments.llm.evaluate
```

Use this same prefix with the evaluation options below. Do not commit `.env`.

### Qwen3.8-Omni-Flash (explicit)

Select Qwen with `--provider qwen` or `LLMConfig(provider="qwen")`. Set
`QWEN_API_KEY` and `QWEN_BASE_URL` in the environment or ignored `.env`. The
Qwen base URL must match the key's region and workspace, for example
`https://WORKSPACE.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1`.
A console URL ending in `/api/v1` is normalized to `/compatible-mode/v1`
on the same host. Credentials or query parameters in the URL are rejected.

```bash
uv run --env-file .env python -m experiments.llm.evaluate \
  --provider qwen --model qwen3.8-omni-flash \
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
includes provider, regional endpoint, model, and request settings, so an
OpenAI result is never reused for Qwen.

`scribr.llm.prompts` owns the full versioned text, including Qwen's file
duration and seconds-to-beats examples. There is no provider-specific prompt
suffix in the transcriber. `v0` preserves the previous Qwen prompt byte for
byte; OpenAI uses the base text without Qwen's timing suffix. All versions
request the canonical quarter-note beat timing (or native step/token grids that
convert directly to it) and supply no evaluated reference pitches or event
times. Qwen explicitly requests temperature `0`; the older Qwen pilot omitted
temperature and is not a controlled baseline for the new experiments. OpenAI
omits sampling temperature and records its configured reasoning effort instead.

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
fall back to the OpenAI key. Model Studio quotas and billing apply
to live requests. The unit tests mock the HTTP stream and make no paid calls.

### GPT-6.3 Astra (OpenAI default)

OpenAI is the default provider and can also be selected with
`--provider openai` or `LLMConfig(provider="openai")`. Set `OPENAI_API_KEY`
and `LLM_MODEL=gpt-6.3-astra` in the environment, or pass
`--model gpt-6.3-astra`. The key is read only from `OPENAI_API_KEY`; it never
falls back to the Qwen credentials. The
[official model catalog](https://platform.openai.com/docs/models/gpt-6.3-astra)
identifies `gpt-6.3-astra` as supporting audio input and text output. Its
[audio-understanding guide](https://platform.openai.com/docs/guides/audio-understanding)
documents inline WAV data and Bearer authentication with `OPENAI_API_KEY`.

The existing `httpx2` dependency sends a non-streaming `POST /v1/responses`
request. The payload contains `input_text` and an `input_audio` data URL with
base64-encoded WAV bytes, so no Files API upload or temporary file is used.
OpenAI requests use `store: false` and no sampling temperature. Reasoning
effort defaults to `medium` and is configurable with `--reasoning-effort`
(`minimal`, `low`, `medium`, `high`) or `LLMConfig(reasoning_effort=...)`.
`max_output_tokens` covers both reasoning and visible output; it defaults to
`8192` and can be bounded explicitly with `--max-output-tokens`. OpenAI
recommends starting with at least 25,000 tokens for reasoning models, but the
command below retains `8192` to match the selected Qwen validation comparison;
changing either reasoning effort or output budget is a generation-settings
change and is recorded in run setup and cache keys. The shared timeout, retry,
and minimum-interval controls apply. The shared 10 MiB decoded-WAV guard stays
below OpenAI's 50 MiB inline data-URL limit. Provider-reported
`usage.input_tokens` is saved as prompt usage; it is never estimated.

For a four-example validation pilot with at most four API requests:

```bash
uv run --env-file .env python -m experiments.llm.evaluate \
  --model gpt-6.3-astra --prompt-version v0 \
  --config experiments/llm/validation_config.json \
  --max-examples 4 --max-attempts 1 --max-output-tokens 8192 \
  --trim-leading-silence \
  --artifacts-dir experiments/llm/artifacts/openai-pilot \
  --run-name gpt-6.3-astra-v0
```

Configure the dataset and `SCRIBR_SOUNDFONT` as described above, or pass
`--soundfont`. Omit `--run-name` for subsequent runs because run directories
are immutable. Use the same manifest, selected IDs, prompt version,
preprocessing, quantization, and output budget as the comparison run when
comparing quality or runtime. The December 2026 four-example live result and
its comparison limitations are recorded in
[`PROMPTS.md`](PROMPTS.md#openai-provider-pilot).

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
Cache keys cover provider, encoded audio, tempo/duration prompt, model, prompt
version, generation settings, reasoning effort, input representation, and
derived-input hashes. OpenAI keys also cover `store: false`; they do not invent
a temperature setting.
Quantization is local, so both timing modes reuse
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
or the first request, including provider-specific instructions when present.
Each attempt's exact prompt, including any format-repair suffix, is saved. No
reference note table or evaluated example's notes enter a prompt.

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

Qwen requests `stream_options.include_usage` and reads `usage.prompt_tokens`,
including the final usage-only stream event. OpenAI reads
`usage.input_tokens` from the Responses API. These counts include the
provider's audio input accounting. If
usage is absent, tokens are `null` with a reason, never estimated. Example
usage sums retries only when every attempt reported usage;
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
- `v4-midi-events`: simplified continuous-time MIDI note rows (`midi onset offset`).
- `v5-step-events`: quantization-aware integer step rows (`midi onset_step offset_step`).
- `v6-step-tokens`: fixed-length 64-token dataset pitch sequence.

Each variant changes one instruction relative to `v0`, rather than building
on the previous variant. Change/hypothesis comments sit above the registry
entries. After a version has been scored, retain it unchanged and create a new
ID for the next idea. Frozen entries and exact-text regression tests protect
the scored versions. Cache keys include the rendered text, version ID, model,
audio, and generation settings; versions never share cached answers. Legacy
integer-version caches are not treated as responses for the new version IDs.

Keep the model, provider generation settings, quantization, preprocessing,
retry budget, and selected WAVs fixed. This means temperature `0` for Qwen,
and no sampling temperature for OpenAI; for prompt-only comparisons keep the
same reasoning effort and input representation. Use validation data for all
prompt decisions. The control measures observed
wording sensitivity, not a statistical confidence interval;
even temperature `0` does not guarantee a provider returns identical answers.
Do not select versions using test scores or supply evaluated reference notes.
Any future few-shot examples must come from outside the evaluation subset.
To repeat a study for output variability, use a fresh run name and `--no-cache`
for every version. A replay of successful cached answers is not an independent
model sample.

To repeat the four-example Qwen study (at most 16 requests with one attempt
per example), select Qwen explicitly:

```bash
for version in v0 v1-control v2-attacks v3-timing; do
  uv run --env-file .env python -m experiments.llm.evaluate \
    --provider qwen --model qwen3.8-omni-flash \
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

## Controlled GPT-6.3 Astra experiment

The staged, cost-capped design for investigating GPT-6.3 Astra is documented
in [`ASTRA_PROTOCOL.md`](ASTRA_PROTOCOL.md). It covers prompt-format
ablations, reasoning-effort/output-budget separation, derived input
representations, timbre sensitivity, offline error analysis, and separate
ChatGPT/tool-assisted baselines. Validation examples are used for all
selection; the test split is reserved for frozen configurations only.

### Derived input representations

`--input-representation` (or `LLMConfig(input_representation=...)`) selects:

- `audio`: native inline WAV audio (default).
- `cqt`: deterministic MIDI-aligned CQT spectrogram PNG sent as `input_image`.
- `audio_cqt`: both inline audio and the CQT image.

The CQT uses a fixed pitch grid of MIDI A0-C8 (88 semitones) and a fixed
sixteenth-note time grid derived from the clip tempo, never reference notes.
Generation is deterministic, and each run records the input representation,
source audio hash, and derived CQT PNG hash per example in
`setup.derived_input_hashes`. Cache keys include reasoning effort, output
budget, input representation, and derived-input hashes. Non-audio
representations require the OpenAI provider.

### Offline error analysis

`experiments/llm/error_analysis.py` reads an existing run's `responses.json`,
predictions, and verified references without making API requests:

```bash
uv run python -m experiments.llm.error_analysis \
  --run experiments/llm/artifacts/astra-stage1/runs/v0/<run-name> \
  --output-dir experiments/llm/artifacts/astra-stage1/error-analysis/<run-name>
```

Output includes aggregate and per-example signed semitone error, octave error,
harmonic confusion, onset drift by reference-note position (including
quartiles and slope), timing-independent pitch accuracy, onset-matched
accuracy, and invalid/failure counts. The report marks its measurements as
descriptive evidence rather than confirmed causal findings.

### Timbre sensitivity

```bash
uv run python -m experiments.llm.timbre \
  --manifest experiments/llm/artifacts/astra-stage1/manifest.json \
  --output-dir experiments/llm/artifacts/astra-timbre
```

This re-renders each reference melody with piano, acoustic guitar, electric
guitar, violin, and a deterministic pure-sine control. The new manifest
records every WAV/reference hash and uses the timbre label as the metric group,
so one frozen-config run reports per-timbre scores.

### Arm comparison

`compare.py` remains strict by default for prompt-only comparisons. Pass
`--arm` (or call `compare_arm_runs`) to compare runs that intentionally differ
in prompt format/version, reasoning effort, output budget, input
representation, or timbre. The same model, provider, selected IDs, dataset,
references, and scoring are still required, and all setup differences are
reported explicitly.

### ChatGPT and tool-assisted baseline protocol

External runs are recorded as transcript JSON files with schema version 1:
protocol (`chatgpt` or `tool_assisted`), model/environment, parameters, exact
prompt version, and per example the exact prompt, shown input name/SHA-256
pairs, model environment, conversation state, tool use list, and raw response.
Prepare a ChatGPT-interface run with exact per-example prompts and empty
response files:

```bash
uv run python -m experiments.llm.chatgpt prepare \
  --manifest experiments/human_baseline/artifacts/manifest.json \
  --output-dir experiments/llm/artifacts/astra-chatgpt/prepared \
  --prompt-version v0 --model gpt-6.3-astra
```

`prompt_packet.md` lists the manifest WAVs, shown names, SHA-256 digests, and
exact prompts in manifest order. For each example, start a fresh conversation,
upload only the listed committed WAV directly, paste the exact prompt, and
save the raw response in the listed `responses/<id>.txt` file. Never show
reference notes. If a conversation uses a tool, edit `prepared.json` before
collecting to set `protocol` to `tool_assisted`, record the `tool_use` entries,
and fill in the exact environment or conversation state.

After all response files are filled, collect the transcript and score it
offline with the same versioned parser and metrics:

```bash
uv run python -m experiments.llm.chatgpt collect \
  --prepared experiments/llm/artifacts/astra-chatgpt/prepared/prepared.json \
  --output experiments/llm/artifacts/astra-chatgpt/transcript.json
uv run python -m experiments.llm.external \
  --transcript experiments/llm/artifacts/astra-chatgpt/transcript.json \
  --manifest experiments/human_baseline/artifacts/manifest.json \
  --output-dir experiments/llm/artifacts/astra-chatgpt/runs/v0/external-01
```

The scorer copies the raw transcript into the run directory, validates
provenance including each manifest WAV SHA-256 in the shown inputs, writes
standard `responses.json`, predictions, and reports, and makes no harness API
requests. Tool-assisted transcription is a separate baseline and is never
mixed with direct API arms. The completed GPT-6.3 Astra human-subset ChatGPT
baselines (`v0` and `v5-step-events`) and their concrete procedures are
recorded in [`results/astra_chatgpt`](results/astra_chatgpt/README.md).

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
uv run pytest tests/test_llm_transcriber.py tests/test_qwen_transcriber.py \
  tests/test_openai_transcriber.py tests/test_llm_experiment.py \
  tests/test_llm_prompts.py tests/test_llm_formats.py \
  tests/test_llm_representations.py tests/test_llm_compare.py \
  tests/test_llm_error_analysis.py tests/test_llm_external.py \
  tests/test_llm_timbre.py tests/test_wav_writer.py
uv run pytest
```

All LLM requests in tests are mocked. No API key, dataset download, or paid
requests are needed. The existing optional FluidSynth check retains its
normal skip condition.
