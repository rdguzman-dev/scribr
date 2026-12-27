# Demo architecture and dependency decisions

This record captures the Phase 1 implementation choices for the Scribr live
transcription demo described in `PROJECT-DEMO.md` and `DEMO-ROADMAP.md`. It
covers the open choices from `PROJECT-DEMO.md` §12 and §15, the hosting
comparison, cost estimates, and the rationale for planned dependencies.

Decisions are marked **Decided** when confirmed by the developer and
**Provisional** when they are an implementation recommendation that remains
reversible until the cost, benchmark, and feasibility review is complete. No
production infrastructure, frontend, or backend has been created yet, so every
choice in this record can still be changed before its dependents are built.

All prices are approximate order-of-magnitude list-price estimates in USD,
converted at 1 USD = 1.38 CAD. They are intended to compare alternatives and
expose cost drivers, not to serve as a quote; revalidate prices in
`ca-central-1` and the current OpenAI model catalog before provisioning. The
detailed monthly CAD and offline asset-build estimate is in
`docs/demo/cost-estimate.md`.

## Decision summary

| Area | Decision | Status | Reversibility |
| --- | --- | --- | --- |
| AWS region | `ca-central-1`; no other region is explicitly required | Decided | Region change requires redeploying IaC and recreating resources |
| Frontend hosting | Static Next.js export in S3 behind CloudFront with a custom domain and ACM TLS certificate | Decided | Can move to server-rendered Next.js or another static host |
| Backend compute | FastAPI on its own EC2 instance; bounded worker processes on a separate EC2 instance | Decided | Instance sizes and worker count can change in IaC |
| Queue | Amazon SQS standard queue between API and workers | Decided | Queue send/receive code can be wrapped behind a small interface |
| Job state | PostgreSQL stores durable job, approach, and coalescing state | Decided | Schema and database host are reversible before launch |
| Database host | PostgreSQL runs on the API EC2 instance's persistent EBS volume; RDS is the priced fallback | Provisional | Can move to RDS without changing the application schema |
| Progressive transport | Server-Sent Events (SSE) from a job-events endpoint | Decided | A polling status endpoint remains available as a fallback |
| API schema | Pydantic v2 models on the backend; camelCase JSON on the wire for TypeScript | Decided | Alias configuration can change before frontend contracts settle |
| Frontend stack | Next.js static export, TypeScript, Tailwind CSS, no component library; TanStack Table + Virtual for the browser; `wavesurfer.js` for waveform/audio playback | Decided | Components can be replaced independently |
| Notation rendering | Server-side MusicXML generation reusing the existing builder, engraved to SVG with Verovio | Decided | Renderer can be swapped if notation requirements change |
| Spectrogram rendering | Static PNG generated offline from the existing librosa + matplotlib stack; no frontend plotting library | Decided | Image format can change with a manifest version change |
| Reference-asset storage | Versioned immutable S3 prefixes; shared ground-truth scores are content-addressed | Decided | Versioned keys make future layout changes safe |
| Reference-asset build | Temporary 2–4 vCPU EC2 build instance in `ca-central-1` writing reference assets directly to S3 | Decided | Build instance size and orchestration can change without changing asset keys |
| Evaluation cache | Version-scoped S3 objects plus PostgreSQL job/coalescing state; cache successful predictions, metrics, rendered SVGs, and prediction WAVs; coalesce identical concurrent misses | Decided | Cache contents can be regenerated from predictions and manifests |
| LLM approach | OpenAI `gpt-6.3-astra` replaces Qwen as the third approach, using the existing prompt and quantization settings | Decided | Approach manifest update is required to change provider or model |
| LLM timeout/retry | 40 s per attempt, up to 3 attempts, 2 s then 5 s backoff with jitter, 150 s overall deadline | Decided | Configurable values to be tuned against live provider behavior |
| IaC | Terraform with a pinned AWS provider, checked-in state backend configuration, and plan/apply scripts | Provisional | Resource definitions can be ported to CDK or CloudFormation |
| Secrets | AWS Systems Manager Parameter Store `SecureString` for the OpenAI key | Decided | Can move to Secrets Manager without application changes |
| Logging and alerts | Structured JSON logs to CloudWatch with 14-day retention; warnings and budget alerts emailed to `rdguzman.dev@gmail.com` via SNS | Decided | Destinations and retention are configuration |
| Domain and TLS | Custom domain purchased by the developer, Route 53 DNS, ACM certificate for CloudFront, public HTTPS | Decided | DNS provider and CDN configuration are reversible |
| IP abuse controls | Per-IP limits at the CloudFront/WAF layer and exact Evaluate limits in the API; 14-day IP retention, 4-hour configurable block, email warnings | Decided | Thresholds and block duration are configurable |
| Global worker cap | Configurable cap of 2 concurrent evaluation jobs on the `t4g.medium` worker; benchmarked at 1,914.8 MiB aggregate peak RSS and 0.90 parallel efficiency (single worker: 1,072.2 MiB) | Decided | A configuration change and redeploy |

## Application architecture

### Production topology

The production deployment uses:

- **Static frontend:** the Next.js static export is stored in a private S3 bucket
  and served through CloudFront with an Origin Access Control. CloudFront uses
  the custom domain certificate from ACM.
- **API:** one small EC2 instance runs FastAPI and serves the metadata, reference
  manifests, evaluation job creation/status, SSE streams, and cached artifact
  endpoints exposed through CloudFront's `/api/*` behavior. No inference runs in
  the API process.
- **Workers:** a separate EC2 instance runs bounded worker processes that
  consume SQS jobs, invoke pYIN, the log-mel CNN, GPT-6.3 Astra, and FluidSynth,
  and write evaluation-cache artifacts. The API and workers are isolated so a
  heavy inference job cannot block request handling or SSE streams.
- **Queue and state:** Amazon SQS standard queue decouples API and workers.
  PostgreSQL on persistent EBS stores job records, per-approach statuses,
  coalescing leases, and IP activity counters.
- **Storage:** S3 stores immutable reference assets and evaluation-cache
  objects. Local development and tests use local filesystem evaluation-cache
  storage with the same logical keys.
- **Offline build:** reference assets for all 88,240 example + preset
  combinations are generated on a temporary EC2 build instance in
  `ca-central-1` and written directly to S3. The build instance is terminated
  after publishing; the visitor request path never synthesizes reference audio.

CloudFront routes `/api/*` to the API instance origin with caching disabled and
buffering-aware headers. The API origin accepts requests only with the
CloudFront origin secret header and, where practical, security-group
restrictions to CloudFront/prefix-list addresses. The frontend calls the API on
the same custom domain so the browser needs no cross-origin configuration. SSE
streams send periodic heartbeat comments so intermediaries do not time out idle
connections.

### Queue and job lifecycle

- A standard SQS queue connects the API and workers; a separate dead-letter
  queue retains messages that repeatedly fail processing. The standard queue
  is sufficient because job identity lives in PostgreSQL and the API coalesces
  duplicate requests before enqueueing.
- PostgreSQL records each evaluation job keyed by example ID, preset, reference
  manifest hash, and approach manifest hash. Per-approach rows record `queued`,
  `running`, `succeeded`, or `failed` status, attempt counts, timestamps, and
  error summaries.
- The API checks completed cache entries before creating a job. If an identical
  active job is queued or running, the API joins that job instead of enqueueing
  a duplicate; this coalesces identical cache misses so concurrent visitors do
  not trigger duplicate GPT-6.3 Astra requests or charges.
- A job always writes results under its original example + preset cache key,
  even if the browser switches selections, refreshes, or disconnects.
- Workers use an SQS visibility timeout with heartbeats/extension while a job
  runs and mark the job record before acknowledging the message. A job whose
  worker process restarts returns to the queue after visibility timeout and is
  retried from its persisted approach state, so queued and running work
  survives a restart where feasible.
- Idempotent cache writes make worker retries safe. Failed approaches are not
  cached as successes and are recorded as retryable failures.

### API and job schemas

The backend uses Pydantic v2 models. Wire payloads use camelCase to match
TypeScript conventions while Python uses snake_case, configured through
Pydantic alias generation. Error responses use a structured
`{"code": "...", "message": "..."}` shape.

Planned endpoints:

- `GET /api/v1/health` — process and dependency liveness/readiness.
- `GET /api/v1/examples` — paginated/filterable metadata, or a static manifest
  endpoint suitable for the virtualized browser. The exact pagination shape is
  an implementation detail; the manifest is immutable for a deployed version.
- `POST /api/v1/evaluations` — request body
  `{"exampleId": "00000", "preset": "piano"}`. The server validates the active
  manifests, creates or joins a job, runs missing/failed approaches, and
  returns the job snapshot (including completed cached results when present).
- `GET /api/v1/evaluations/{jobId}` — returns the current job snapshot.
- `GET /api/v1/evaluations/{jobId}/events` — SSE stream. Events are `snapshot`,
  `approach`, `done`, and `error`; each carries the job or affected
  per-approach state. A completed approach event includes its metrics and
  artifact URLs, allowing the frontend to render results progressively.
- `GET /api/v1/evaluations/{jobId}/approaches/{approach}/score.svg` and
  `.../prediction.wav` — serve cached derived artifacts, or return a structured
  missing-artifact error if unavailable.

Approach identifiers are stable: `pyin`, `logmel_cnn`, and `gpt_6_3_astra`.
Reference assets are served from CloudFront/S3 keys resolved from the active
reference manifest; the frontend never constructs or guesses older version
keys.

When Evaluate is clicked for a combination with any failed approach, the API
reuses completed approaches and only runs the failed ones. Valid empty
predictions are stored and returned as successful results; malformed, blank,
truncated, or provider-failed responses remain failures and are not cached as
empty successes.

### Frontend stack

- Next.js with static export (`output: "export"`), TypeScript, and the App
  Router. Static export satisfies every MVP requirement, including SSE, because
  job updates come from the API rather than Next.js server routes.
- Tailwind CSS for styling, with no component library. The visual design is
  small and custom, so a component library would add dependency weight without
  saving meaningful work.
- TanStack Table for column definitions, multi-column sorting, and numeric
  filters, plus TanStack Virtual for windowed rendering of all 22,060 rows. The
  table needs sorting, filtering, and virtualization simultaneously; these two
  headless libraries solve those concrete problems without imposing styles.
- `wavesurfer.js` for the reference waveform timeline and shared audio-player
  behavior (play, pause, resume, replay, click-to-seek, fixed 8.5-second
  timeline). It can render the reference waveform from the pre-rendered WAV
  without a separately stored waveform asset and supports simultaneous players.
- Browser `fetch` and `EventSource` handle API calls and SSE. No separate
  state-management or data-fetching library is planned; component state plus a
  small context/reducer is enough for the single-page selection model.
- No frontend notation, charting, or spectrogram library is planned. Notation
  arrives as server-rendered SVG and spectrograms as static PNGs.

### Notation and spectrogram rendering

- Ground-truth and color-coded prediction scores reuse the existing MusicXML
  generation approach from `experiments/human_baseline/musicxml.py` and the
  existing Verovio engraving path. Shared engraving code should be extracted
  into a reusable module when the app services are implemented; the experiment
  remains untouched until then.
- Reference spectrograms are generated offline with the existing librosa
  feature stack and matplotlib's Agg backend as static PNGs using the required
  settings and 736-frame length. PNG remains the format, matching the existing
  repository artifact. No interactive or frontend plotting library is needed.
- Prediction SVGs and prediction WAVs are generated on demand and then cached
  as derived artifacts under the evaluation-cache key.

### Reference-asset and evaluation-cache layouts

Reference assets are immutable and versioned by the reference-asset manifest,
which includes synthesis configuration, SoundFont SHA-256, and coverage
metadata. The logical S3 layout is:

```text
reference-assets/<reference-manifest-version>/
  manifests/reference.json
  manifests/dataset.json
  shared/scores/<score-sha256>.svg
  examples/<example-id>/<preset>/reference.wav
  examples/<example-id>/<preset>/spectrogram.png
```

Preset-independent ground-truth scores are stored once as content-addressed
shared objects and referenced by every applicable example + preset combination
through the manifest. Audio and spectrogram objects are per example + preset.

Evaluation-cache keys include both the active reference-asset manifest hash and
the active approach manifest hash (which itself pins model/prompt/config
versions), plus example ID, preset, and approach ID:

```text
evaluation-cache/<reference-manifest-hash>/<approach-manifest-hash>/
  <example-id>/<preset>/<approach-id>/
    result.json
    prediction.txt
    metrics.json
    score.svg
    prediction.wav
```

Successful predictions, metrics, rendered scores, and prediction audio are
cached. Failed attempts are not cached as successes. Cache writes are
idempotent; older cache entries may remain in storage but are never served for
the active manifests. PostgreSQL stores the job/coalescing index while the
canonical result artifacts live in the cache store.

## Provider and evaluation settings

- The LLM approach uses OpenAI `gpt-6.3-astra` instead of Qwen. The approach
  manifest selects provider `openai`, `gpt-6.3-astra`, prompt `v0` with the
  existing OpenAI base instructions, fixed `medium` reasoning effort,
  `store: false`, no sampling temperature, output quantization, leading-silence
  trimming at `2/32768`, and an 8192-token output budget.
- Initial retry configuration is 40 seconds per attempt, up to 3 attempts,
  exponential backoff with jitter (2 seconds, then 5 seconds), and a 150-second
  overall deadline. Values remain configurable and must be tested against real
  provider behavior toward the 2–4 minute total evaluation target.
- A minimum request-start interval of 20 seconds and the existing per-IP and
  global worker caps bound provider spend. Tests mock paid OpenAI requests;
  live provider checks are explicit operational commands only.
- The existing pYIN tuning configuration and pinned log-mel CNN checkpoint plus
  `config.json` remain the other two approaches. All three run concurrently
  after Evaluate, with progressive SSE results.

## AWS operations, security, and abuse controls

- **Region and account:** `ca-central-1` with the developer's AWS account and
  free credits. The app itself is region-agnostic and can serve visitors
  globally through CloudFront.
- **DNS and TLS:** the developer purchases a custom domain. Route 53 hosts the
  zone, ACM issues the CloudFront certificate in `us-east-1`, and CloudFront
  provides public HTTPS. The default CloudFront certificate is not used in
  production.
- **IaC:** Terraform with a pinned AWS provider and remote state configuration.
  Terraform keeps the small resource set declarative and reviewable without
  adding CDK runtime/tooling. Plan/apply scripts live in the repository, and
  resources are tagged by environment and project.
- **Secrets:** the OpenAI API key is stored in SSM Parameter Store as a
  `SecureString` and injected into the worker environment/instance role at
  deploy/runtime. Local development reads `OPENAI_API_KEY` from the ignored
  `.env` file. The key never reaches the frontend, source control, logs,
  prompts, or cache. SSM avoids Secrets Manager's per-secret monthly charge;
  the application reads the value through a small config boundary, so moving to
  Secrets Manager later is reversible.
- **Logging:** structured JSON logs go to CloudWatch Logs with 14-day
  retention. Application warnings include structured event names and request
  metadata without credentials or audio payloads. CloudWatch metric filters or
  alarms on suspicious-volume warnings publish to an SNS topic subscribed by
  `rdguzman.dev@gmail.com`.
- **Budget alerts:** AWS Budgets sends alerts to the same email/SNS destination
  for the monthly cost target and a higher warning threshold.
- **IP limits:** CloudFront/WAF rate-based rules provide the outer per-IP
  throttle on `/api/*` and browsable paths. The API enforces the exact
  configurable Evaluate limits: 2 Evaluate actions per IP per minute as the
  starting threshold, with an internal warning above 10 per hour, a configurable
  block duration defaulting to 4 hours, and an operator option to block an IP at
  the WAF layer. Retry attempts are counted separately from visitor-triggered
  Evaluate actions. IP activity rows in PostgreSQL and CloudWatch logs are
  retained for 14 days; rows and log entries older than that are pruned.
- **Global cap:** the worker configuration limits concurrent evaluation jobs
  to 2 on `t4g.medium`, supported by measured aggregate peak RSS of 1,914.8
  MiB (within the 2,676.8 MiB memory limit) and 0.90 parallel efficiency. The
  previously proposed `t4g.small` (2 GiB) would be limited to one worker under
  the same 70% memory limit. Excess work waits in SQS rather than dropping or
  running unbounded inference. CPU-only evaluation work is about 2 s per job;
  GPT-6.3 Astra provider latency and queue waiting remain outside the benchmark
  and must be reviewed against the 2–4 minute total evaluation target.

## Hosting comparison and monthly cost estimates

The table compares the selected isolated EC2 architecture with smaller
CPU-hosted and managed alternatives. All figures are approximate monthly USD
before OpenAI usage unless noted, with CAD in parentheses using the assumed
1 USD = 1.38 CAD rate. Shared edge/storage estimates assume modest traffic
(handful of users per week, peaks of 10–20 simultaneous users) and about 20 GB
of monthly CloudFront delivery.

| Option | Approximate monthly cost (USD / CAD) | Assessment |
| --- | --- | --- |
| **Selected:** 2 EC2 instances (`t4g.micro` API + `t4g.medium` worker), 2 IPv4 addresses, ~40 GB EBS, S3 ~60 GB, CloudFront, WAF rate rule, SQS, SSM, Route 53, 14-day logs, domain amortized | ~$58–60 infrastructure + $2–10 OpenAI estimate = **~$60–70 / ~$83–97 CAD** | Meets API/worker isolation, durable SQS/PostgreSQL state, HTTPS/custom domain, CDN/WAF controls, and no managed-container premium. Above the <30 CAD ideal; within the 50+ CAD range the developer is willing to consider if traffic justifies it. Free credits offset early months. |
| Single EC2 all-in-one (`t4g.small` running API, worker, PostgreSQL) + same edge/WAF/domain | ~$33–41 / ~$45–56 CAD | Cheaper, but API and workers share a failure/CPU domain and a heavy evaluation can degrade request handling. Rejected because API/worker isolation is required. |
| Two Lightsail instances (e.g. $7 API + $12 worker, bundled SSD/IPv4) + same edge/WAF/domain | ~$33–41 / ~$45–56 CAD | Comparable cost to single EC2 while retaining instance separation, but less consistent with VPC/IAM/Security Group/Terraform patterns. Documented as a cost-reduction fallback, not selected. |
| Amazon ECS Fargate: 2 small always-on tasks + Application Load Balancer + same edge/WAF/domain | ~$70–80 / ~$97–110 CAD | Managed container convenience and scaling are not needed at this traffic level; ALB and per-task overhead dominate. Rejected. |
| AWS App Runner: 2 small always-on services + same edge/WAF/domain | ~$42–50 before a separate database / ~$58–69 CAD | Simpler managed container hosting, but still requires database/secrets/queue glue and costs more than EC2 for low, spiky traffic. Rejected. |
| Wrap any option with Managed RDS PostgreSQL `db.t4g.micro` + 20 GB gp3 | +~$16–20 USD / +~$22–28 CAD | Managed backups/failover are nice, but the cost is significant relative to the 30 CAD target. Self-hosted PostgreSQL on the API EBS volume is selected provisionally; RDS remains the clean upgrade path. |
| ALB in front of EC2 | +~$18–25 USD / +~$25–35 CAD | Unnecessary when CloudFront can front the API origin and terminate viewer TLS. Rejected. |
| Managed cache/queue (e.g. ElastiCache Redis) | +~$12–15+ USD / +~$17–21+ CAD | SQS plus PostgreSQL already provides durable queueing and coalescing. Rejected as unnecessary convenience cost. |

The selected architecture is therefore above the ideal 30 CAD target mainly
because of two always-on instances, two public IPv4 addresses, WAF, and domain
costs. Measured benchmarks support `t4g.medium` for the two-worker cap;
downgrading the worker to `t4g.small` would save about $14 USD (~$19 CAD) per
month but limit concurrency to one worker under the 70% memory limit. Other
remaining cost-reduction choices are Lightsail if its operational tradeoffs are
acceptable, or dropping the CDN/WAF layer only if the security/HTTPS tradeoff
is revisited. None of those changes requires reworking the application.

### Expected GPT-6.3 Astra usage

At average traffic of a handful of users per week, most requests should hit
the evaluation cache. A conservative planning example is under 100 uncached
evaluation jobs per month. The recorded validation pilot used about 400 input
tokens per request; visible note tables are small, while reasoning tokens count
against the 8192-token output budget. Actual provider pricing for
`gpt-6.3-astra` must be checked in the OpenAI catalog before launch. As a
budgeting placeholder, the estimate above assumes roughly $2–10 USD/month;
higher traffic or repeated retries could exceed it, which is why per-IP limits,
the global worker cap, caching, coalescing, and budget alerts are required.

### Offline reference-asset build estimate

The offline build produces 22,060 unique ground-truth scores (shared
content-addressed) and 88,240 per-preset WAV clips plus 88,240 PNG
spectrograms:

- Measured working set: ~30.8 GiB WAV (375 KB average for 8.5 s mono
  22,050 Hz PCM16), ~21.1 GiB spectrogram PNGs (about 257 KB each), and
  ~0.7 GiB shared SVG scores (about 35 KB each). Total S3 storage is roughly
  52.7 GiB (~56.6 GB), or ~55–60 GB including manifests and request/version
  overhead.
- Measured compute and direct-to-S3 writes: 8.47 CPU-hours for synthesis,
  score rendering, and spectrogram generation, plus 1.89 hours for sequential
  S3 PUTs across all 198,540 objects (~0.35 s compute per combination). Total
  single-process time is 10.36 hours.
- On the temporary 2–4 vCPU EC2 build instance, expect roughly 5.18 hours on 2
  workers or 2.59 hours on 4 workers under linear scaling (about 3–5 hours of
  wall-clock time). Writing directly to S3 avoids any home upload step; S3 PUT
  requests for roughly 198,540 objects are about $1.00–1.33 USD. The one-time
  build cost is therefore roughly $1.50–2.00 USD (~$2–3 CAD), excluding
  developer time; offline S3 write timings were measured in `us-east-1` rather
  than `ca-central-1`. Terminate the build instance after publishing to avoid
  ongoing charges.

## Dependency rationale

The project already depends on `librosa`, `numpy`, `scipy`, `torch`,
`torchaudio`, `mir_eval`, `pyfluidsynth`, `httpx2`, `mido`, and the existing
representation/synthesis/evaluation modules. Those remain the core for audio
features, synthesis, inference, matching, and metrics.

### New Python dependencies

| Package | Purpose and rationale |
| --- | --- |
| `fastapi` | Dedicated HTTP API required by the project specification; provides typed request/response handling, OpenAPI generation, and streaming responses for SSE. |
| `uvicorn` | ASGI server that runs the FastAPI application in production and local development. No additional gunicorn/process-manager dependency is planned initially; systemd can supervise the process. |
| `pydantic` | Explicit request/response and manifest validation models. FastAPI uses Pydantic v2 internally, so declaring it directly pins the model layer used by the API and tests. |
| `psycopg[binary]` | PostgreSQL driver for durable job state, coalescing leases, and IP activity. Plain SQL migrations/helpers keep the small schema simple without adding SQLAlchemy and Alembic. |
| `boto3` | Official AWS SDK for S3, SQS, SSM Parameter Store, and optional WAF IP-set updates. It replaces custom HTTP signing and supports both production AWS and local provider abstractions. |
| `verovio` | Reuses the repository's proven MusicXML-to-SVG engraving path for ground-truth and color-coded prediction scores. A browser notation library would duplicate existing rendering and complicate the API contract. |
| `matplotlib` | Generates the static log-mel spectrogram PNGs offline using the same Agg-backend plotting path already used by the existing human-baseline scripts. Static PNGs avoid adding a frontend plotting dependency. |

Not planned: `sse-starlette` (Starlette's built-in streaming response is
sufficient), `python-dotenv` (local `.env` loading already uses uv's
`--env-file` or shell environment), SQLAlchemy/Alembic (the schema is small and
plain `psycopg` is clearer), `requests` (`httpx2` is already present), and
analysis/plotting packages beyond the existing stack.

### New npm dependencies

| Package | Purpose and rationale |
| --- | --- |
| `next`, `react`, `react-dom` | Required React/Next.js frontend foundation; static export satisfies the MVP hosting plan. |
| `typescript`, `@types/node`, `@types/react`, `@types/react-dom` | TypeScript development and build tooling required by the frontend specification. |
| `tailwindcss`, `@tailwindcss/postcss`, `postcss`, `autoprefixer` | Tailwind CSS utility styling and its standard build pipeline; no component library is added. |
| `@tanstack/react-table` | Headless table state for multi-column sorting, column definitions, and numeric filters across 13 attributes. |
| `@tanstack/react-virtual` | Windowed rendering for the 22,060-row example table so all records remain browsable without rendering the full DOM. |
| `wavesurfer.js` | Frontend waveform timeline and audio playback/seeking behavior for the reference clip and prediction players, avoiding custom waveform decoding/rendering code. |
| `eslint`, `eslint-config-next` | Standard linting for Next.js/TypeScript code and CI checks. |
| `vitest`, `jsdom`, `@testing-library/react` | Frontend unit/component testing for selection, stale-response, player, and table behavior without requiring a browser. |

Not planned: component libraries, frontend charting/spectrogram libraries,
frontend notation libraries, a separate state manager, a data-fetching cache
library, or an HTTP client library; the browser's `fetch`/`EventSource` and
React state cover the MVP UI.

### Infrastructure and system dependencies

| Dependency | Purpose and rationale |
| --- | --- |
| Terraform and the pinned AWS provider | Declarative, reviewable infrastructure as code for VPC/security groups, EC2, EBS, Elastic IPs, S3, CloudFront, ACM, Route 53, WAF, SQS, SSM, IAM, CloudWatch, SNS, and Budgets. No CDK runtime or CloudFormation wrapper is needed. |
| Amazon S3 | Required production store for pre-rendered reference assets and the evaluation cache; static frontend hosting uses a separate bucket. |
| Amazon CloudFront + ACM + Route 53 | HTTPS custom-domain delivery, global caching for static/reference assets, and controlled API origin fronting. |
| AWS WAF | CDN-layer per-IP rate limiting for the abuse-control requirement; paired with API-level exact limits. |
| Amazon EC2 + EBS + Elastic IPs | Isolated API and worker hosts with persistent disk for self-hosted PostgreSQL and application state; a temporary EC2 build instance runs the offline reference-asset build and writes directly to S3. |
| Amazon SQS + dead-letter queue | Durable asynchronous queue between API and isolated workers. |
| PostgreSQL server (system package on the API host) | Durable job, approach-status, coalescing, and IP-activity state without the monthly cost of a managed database. |
| SSM Parameter Store | Free `SecureString` secret injection for the OpenAI API key; Secrets Manager is priced and rejected for MVP cost. |
| CloudWatch Logs, alarms, SNS, AWS Budgets | 14-day structured logging, warning email delivery, and cost alerts to the developer address. |
| FluidSynth + pinned GeneralUser GS SoundFont | Existing synthesis engine/configuration for offline reference audio and on-demand prediction audio; the SoundFont is hash-pinned in manifests. |
| uv + Python 3.13 | Existing project toolchain; no new Python package manager is introduced. |

## Reversibility and review triggers

The decisions above are intentionally easy to change until benchmarks and the
first cost review are complete:

- Instance sizes, worker count, queue visibility settings, and the global
  worker cap are Terraform/configuration values.
- Self-hosted PostgreSQL can move to RDS with the same schema and `psycopg`
  layer if durability or operational simplicity justifies the cost.
- Next.js static export can later adopt server rendering or another host;
  TanStack and `wavesurfer.js` are isolated to components; Verovio and
  matplotlib outputs are versioned assets.
- The approach and reference-asset manifests are versioned, so changing LLM
  provider/model, prompt, renderer, feature settings, or asset layout requires
  a deliberate manifest update rather than mutating existing data.
- SSE can fall back to polling because the job snapshot endpoint is the same
  source of truth.
- WAF, CloudFront, DNS, secrets service, email destination, and retention
  periods are infrastructure configuration.

Review triggers for revisiting a decision: measured monthly cost materially
above the target without traffic justification; CPU/memory benchmarks showing a
worker cannot sustain the target latency; S3/CloudFront usage exceeding the
planning envelope; provider timeout/retry behavior missing the 2–4 minute
target; or a reliability issue that makes managed PostgreSQL, managed
containers, or a larger worker justified.
