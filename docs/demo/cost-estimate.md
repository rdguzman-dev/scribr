# Demo operating and offline asset-build cost estimate

This estimate covers the provisional demo architecture selected in
`docs/demo/architecture-decisions.md`: two EC2 instances (API and isolated
worker), self-hosted PostgreSQL on the API EBS volume, S3, CloudFront, WAF,
SQS, SSM Parameter Store, CloudWatch Logs, SNS, and AWS Budgets. It itemizes
monthly operating cost in CAD and separately estimates the one-time offline
reference-asset build for all 88,240 example + preset combinations.

All figures are approximate order-of-magnitude list-price estimates as of
**2026-12-23** (UTC), converted at **1 USD = 1.38 CAD**. They are intended to
expose cost drivers and traffic sensitivity, not to serve as a quote.
Revalidate current `ca-central-1` and OpenAI prices before provisioning.

## Cost targets and headline

- Ideal ongoing cost: **under 30 CAD per month**, treated as a goal rather than
  a guaranteed SLA.
- The developer is willing to consider **50+ CAD per month** if actual traffic
  justifies it.
- The selected two-instance architecture has a gross list-price baseline of
  about **$56 USD (~$77 CAD) per month before OpenAI usage**, so it is already
  above the 30 CAD ideal and in the 50+ CAD range at list price. Free AWS
  credits are expected to offset a significant portion of early compute and
  hosting costs; the estimates below show gross list price before credits.
- At the planning traffic envelope (a handful of users per week and fewer than
  100 uncached evaluations per month), the total is about **$61 USD (~$84 CAD)
  per month** before credits, with a range of roughly **$83–91 CAD** depending
  on OpenAI retries and spend within the $10 USD/month OpenAI budget.
- The one-time offline asset build is separate: synthesizing on a temporary
  EC2 build instance and writing directly to S3 costs about **$1.50–2.00 USD
  (~$2–3 CAD)**, including temporary EC2/EBS compute and S3 requests, with no
  local upload requirement.

## Assumptions

- **Traffic:** a handful of users per week; conservative peak planning envelope
  of 10–20 simultaneous users; about 20 GB of CloudFront delivery per month;
  fewer than 100 uncached evaluation jobs per month because most requests hit
  the evaluation cache. About 20% of uncached jobs are assumed to require one
  retry.
- **Evaluation cache growth:** about 1.5 MB per cached job across the three
  approaches (prediction WAV, rendered SVG, metrics and result JSON) and
  prediction text, producing roughly 150 MB per month at 100 jobs/month.
- **Region and topology:** single `ca-central-1` region, no multi-AZ,
  autoscaling, load balancer, managed database, managed container service, or
  GPU. PostgreSQL runs on the API instance's EBS volume.
- **Logs:** structured JSON logs to CloudWatch Logs with 14-day retention and
  roughly 1–2 GB ingested per month, plus a small number of alarms and email
  notifications.
- **OpenAI model:** `gpt-6.3-astra` with the existing prompt and quantization
  settings, `store: false`, and an 8,192-token maximum output budget. The
  configured retry policy can attempt up to three requests per failed job.
- **Excluded fixed costs:** the one-time custom domain purchase and recurring
  Route 53 hosted zone (~$0.50 USD/month, ~$0.69 CAD) are excluded as fixed
  costs at developer direction. Adding Route 53 would increase the monthly
  total by about $0.69 CAD.
- **Excluded non-cloud costs:** developer time, taxes, and any ISP charges.
- **Credits:** AWS free credits are assumed to offset a significant portion of
  compute and hosting costs, but credit balance and expiry are not modeled in
  the gross list-price totals.

## Monthly operating estimate

### Always-on compute

| Item | Assumption | USD/month | CAD/month |
| --- | --- | ---: | ---: |
| API EC2 instance | `t4g.micro`, Linux on-demand, 730 hours | $7.00 | $9.66 |
| Worker EC2 instance | `t4g.medium`, Linux on-demand, 730 hours | $28.00 | $38.64 |
| Public IPv4 addresses | 2 Elastic IPs at ~$0.005/hour each | $7.30 | $10.07 |
| Persistent EBS volume | 40 GB gp3 at ~$0.08/GB-month | $3.20 | $4.42 |
| **Compute subtotal** | | **$45.50** | **$62.79** |

Measured Phase 2 benchmarks set the initial global worker cap at two concurrent
jobs on `t4g.medium` (1,914.8 MiB aggregate peak RSS and 0.90 parallel
efficiency at two workers). The previously proposed `t4g.small` (2 GiB) would
be limited to one worker under the 70% memory limit; downgrading to it would
save about $14 USD (~$19 CAD) per month at the cost of halving concurrency.
Lightsail remains a documented cost-reduction fallback.

### Pre-rendered reference-asset storage and evaluation cache

| Item | Assumption | USD/month | CAD/month |
| --- | --- | ---: | ---: |
| Reference-asset storage | ~60 GB S3 Standard at ~$0.0245/GB-month (88,240 WAVs, 88,240 spectrograms, 22,060 shared SVGs, manifests) | $1.47 | $2.03 |
| Evaluation-cache storage | ~1 GB S3 Standard in year one at 100 cached jobs/month (~$0.03–0.12/month as it grows) | $0.03 | $0.04 |
| **Storage subtotal** | | **$1.50** | **$2.07** |

### Delivery, requests, queueing, logs, and secrets

| Item | Assumption | USD/month | CAD/month |
| --- | --- | ---: | ---: |
| CDN (CloudFront data transfer) | ~20 GB/month at ~$0.085/GB | $1.70 | $2.35 |
| Requests | S3 GET/PUT and CloudFront HTTPS requests at modest traffic (~100,000 requests/month) | $0.15 | $0.21 |
| Queueing (SQS) | Standard queue + dead-letter queue; ~0.25 million long-poll API requests/month at ~$0.40/million | $0.10 | $0.14 |
| Logs, alarms, and alerts | CloudWatch Logs ~1–2 GB/month with 14-day retention, metric alarms, SNS email, and first two AWS Budgets free | $1.00 | $1.38 |
| Secrets | SSM Parameter Store standard `SecureString` for the OpenAI key (standard parameters free) | $0.00 | $0.00 |
| WAF abuse control | Web ACL plus one rate-based rule at ~$6/month and negligible request charges | $6.10 | $8.42 |
| **Delivery and operations subtotal** | | **$9.05** | **$12.50** |

### Expected GPT-6.3 Astra usage

Developer-provided rates for `gpt-6.3-astra`:

- Input: **$8.00 per 1M tokens**.
- Output: **$40.00 per 1M tokens**.
- Cached input reads: **$0.40 per 1M tokens**.
- Cache writes: **$10.00 per 1M tokens** for 30-minute retention or **$20.00
  per 1M tokens** for 12-hour retention.

The 20-example human evaluation subset used 8,197 input tokens (~410 input
tokens/request) and 17,302 output tokens (~865 output tokens/request). At the
uncached input rate, one request costs:

```text
(410 × $8.00 + 865 × $40.00) / 1,000,000 ≈ $0.0379 USD per request
```

The approach sets `store: false`, so prompt-cache persistence across requests
is not assumed, and the input tokens per request are small. Cache writes cost
more than the uncached input they would replace at this volume and are not
assumed.

| Traffic assumption | Requests/month | USD/month | CAD/month |
| --- | ---: | ---: | ---: |
| Planning: 100 uncached jobs, one attempt each | 100 | $3.79 | $5.23 |
| Planning with 20% retry rate | 120 | $4.55 | $6.27 |
| $10 USD/month budgeting cap | ~264 | $10.00 | $13.80 |
| Worst case: 100 jobs each attempting 3 times | 300 | $11.36 | $15.68 |

The $10 USD/month OpenAI budget covers roughly 260 uncached evaluations at one
attempt each, or about 220 with a 20% retry rate. Per-IP rate limits, the global
worker cap of two concurrent jobs, evaluation caching, and coalescing of
identical concurrent misses bound this spend.

### Monthly total

| Category | USD/month | CAD/month |
| --- | ---: | ---: |
| Always-on compute | $45.50 | $62.79 |
| Reference-asset and evaluation-cache storage | $1.50 | $2.07 |
| CDN, requests, queueing, logs, secrets, WAF | $9.05 | $12.50 |
| Expected GPT-6.3 Astra usage (120 requests/month) | $4.55 | $6.27 |
| **Total before AWS credits and excluded fixed costs** | **$60.60** | **$83.63** |

At one OpenAI attempt per job the total is about **$83 CAD/month**; at the
$10 USD OpenAI budget the total is about **$91 CAD/month**. Free AWS credits
reduce the near-term cash outflow below these gross list-price figures, but the
list price is the basis for deciding whether traffic justifies 50+ CAD/month.

## Traffic-dependent deviations and the 50+ CAD threshold

The selected architecture already crosses 50 CAD/month at list price because
of always-on compute ($56.05 USD, ~$77 CAD before OpenAI). In other words, if
free credits do not cover the instances, 50+ CAD/month is justified
immediately by the selected topology even with near-zero traffic. The 30 CAD
ideal is not met by the selected two-instance topology at list price; reaching
it requires free credits, downgrading the worker to `t4g.small` with a
one-worker cap, or one of the other documented cost-reduction fallbacks
(single EC2, Lightsail, or revisiting the CDN/WAF tradeoff).

Traffic adds to that baseline as follows:

- Each additional 100 uncached evaluation jobs/month adds about **$4.55 USD
  (~$6.28 CAD/month)** at the 20% retry assumption.
- Adding 100 GB/month of CloudFront delivery adds about **$8.50 USD
  (~$11.73 CAD/month)** above the included 20 GB.
- Evaluation-cache growth is minor at this scale: 100 cached jobs/month adds
  ~150 MB/month, so one year of traffic adds a few GB and under ~$0.10
  USD/month. Sustained 1,000 uncached jobs/month adds ~1.5 GB/month and
  roughly $0.44 USD/month at the end of the first year.

| Scenario | Uncached jobs/month | CloudFront GB/month | USD/month | CAD/month |
| --- | ---: | ---: | ---: | ---: |
| Idle (always-on only) | 0 | 20 | $56.05 | $77.36 |
| Planning envelope (20% retries) | 100 | 20 | $60.60 | $83.63 |
| 2× planning envelope | 200 | 40 | $66.84 | $92.24 |
| 5× planning envelope | 500 | 100 | $85.58 | $118.10 |
| 10× planning envelope | 1,000 | 200 | $116.81 | $161.20 |

Traffic would justify the 50+ CAD/month range rather than the 30 CAD ideal
when always-on compute is in place (immediately at list price), or when
otherwise-cheaper credits expire and any of the following occur:

- Uncached evaluations exceed about **260/month**, pushing OpenAI spend past
  the $10 USD (~$13.80 CAD) budget, or retries cause >$10 USD OpenAI spend at
  ~220 jobs/month.
- CloudFront delivery exceeds about **20 GB/month**; beyond ~100 GB/month the
  CDN alone adds more than ~$10 CAD above the planning baseline.
- Sustained traffic reaches hundreds of uncached evaluations or ~100 GB/month
  delivery, at which point the 30 CAD ideal is no longer realistic on the
  selected topology and 50+ CAD/month is directly attributable to usage.
- A budget alert should fire before spend reaches 50 CAD/month so the developer
  can review traffic and decide whether to retain or downsize the topology.

## Offline reference-asset build estimate

This is a one-time or periodic rebuild cost, separate from the monthly
operating estimate. The selected approach is **synthesis on a temporary EC2
build instance in `ca-central-1`, writing reference assets directly to S3**.

### Scope and output size

The build produces 22,060 unique ground-truth SVGs (shared content-addressed),
88,240 per-preset reference WAVs, and 88,240 per-preset spectrogram PNGs:

| Output | Count | Measured size each | Total |
| --- | ---: | ---: | ---: |
| Reference WAVs | 88,240 | ~375 KB | ~30.8 GiB (~33.1 GB) |
| Spectrogram PNGs | 88,240 | ~257 KB | ~21.1 GiB (~22.7 GB) |
| Shared ground-truth SVGs | 22,060 | ~35 KB | ~0.72 GiB (~0.77 GB) |
| **Total objects / data** | **~198,540 objects** | | **~52.7 GiB (~56.6 GB)** (~55–60 GB with manifests and metadata) |

### EC2 build duration

Measured on `c7g.xlarge` from a 128-combination sample (issue #156):

- Compute (synthesis + score rendering + spectrogram rendering): **8.47
  CPU-hours**, about 0.35 s per combination.
- Sequential direct-to-S3 writes: **1.89 hours** for all 198,540 objects.
- Total single-process time: **10.36 hours**.
- Linear 2- and 4-worker wall-time estimates: **5.18 hours** and **2.59
  hours**, depending on vCPU count. The actual build should parallelize across
  the build instance's vCPUs.
- Direct S3 writes avoid home upload time entirely. Writing ~55–60 GB directly
  to S3 adds request overhead for ~199,000 small PUTs but no separate local
  upload step.
- Realistic elapsed build time: roughly **3–5 hours** on a 2–4 vCPU instance.
  The build is resumable and scripted so failed S3 writes can be retried
  without re-synthesizing existing assets. Terminate the build instance after
  publishing to avoid ongoing charges.

### EC2 build cost

| Item | Assumption | One-time USD | One-time CAD |
| --- | --- | ---: | ---: |
| Temporary EC2 compute | 2–4 vCPU instance, 2.6–5.2 hours wall clock, on-demand or spot | ~$0.40–0.60 | ~$0.55–0.83 |
| Pro-rated EBS volume | Ephemeral build volume for the same duration | negligible | negligible |
| S3 PUT requests | ~198,540 objects at $0.005 per 1,000 requests | ~$0.99–1.33 | ~$1.37–1.84 |
| S3 inbound data transfer | Direct EC2-to-S3 write within `ca-central-1` is free | $0.00 | $0.00 |
| **One-time build total** | | **~$1.50–2.00** | **~$2–3** |

Ongoing S3 storage for the built assets (~$1.35–1.47 USD/month) is included in
the monthly operating estimate rather than in this one-time figure. Periodic
rebuilds repeat the EC2 compute and PUT costs; versioned prefixes may
temporarily retain old assets until the developer removes them.

### Alternative: local build (not selected)

If a local-machine build is ever preferred, the same script can synthesize on
the developer's machine and upload to S3:

- Local compute and electricity: 10.36 CPU-hours at ~100–200 W and
  ~$0.15/kWh, about ~$0.15–0.40 USD (~$0.20–0.55 CAD), using an existing
  machine.
- S3 PUT requests: ~$1.00–1.33 USD.
- Upload: ~1.3–6.7 hours for ~55–60 GB at 20–100 Mbps home upload speeds, with
  slower connections scaling proportionally (for example, ~13 hours at
  10 Mbps).
- Total: roughly **$1–2 USD (~$2–3 CAD)**, excluding developer time.

The direct dollar difference is small compared with the monthly operating cost.
The temporary EC2 build was selected instead to avoid home upload bandwidth
requirements, make full rebuilds repeatable in the production AWS environment,
and write directly to S3.

## Pricing sources and revalidation

- **Date of estimate:** 2026-12-23 (UTC); benchmark measurements added
  2026-12-27 (UTC).
- **Currency:** 1 USD = 1.38 CAD, matching
  `docs/demo/architecture-decisions.md`.
- **AWS pricing:** approximate standard `ca-central-1` on-demand list rates
  for EC2, public IPv4, EBS gp3, S3 Standard storage and requests, CloudFront,
  SQS, CloudWatch Logs, SNS, AWS Budgets, SSM Parameter Store, and AWS WAF,
  carried from the architecture review and standard public list-price
  knowledge. AWS pricing pages were not reachable from the build sandbox
  (HTTP 403), so these are order-of-magnitude rates rather than a verified
  quote. Revalidate in `ca-central-1` before provisioning.
- **OpenAI pricing:** developer-provided rates for `gpt-6.3-astra`:
  $8.00/1M input tokens, $40.00/1M output tokens, $0.40/1M cached input read
  tokens, $10.00/1M cache-write tokens for 30-minute retention, and $20.00/1M
  cache-write tokens for 12-hour retention.
- **Token usage:** observed 20-example human evaluation subset run: 8,197
  input tokens total (~410/request) and 17,302 output tokens total
  (~865/request).
- **Benchmark measurements:** 2026-12-27 runs at commit
  `a2bd6d70a04d2a1d00b0322c7481f48e6d9d807c` (see
  `docs/demo/benchmarks.md`) measured 8.47 CPU-hours, 10.36 single-process
  hours, 52.66 GiB estimated storage, and a worker cap of two on
  `t4g.medium`. Offline S3 writes were measured to `us-east-1` rather than
  the runbook default `ca-central-1`.
- **Free credits:** expected to offset a significant portion of early compute
  and hosting costs, but not itemized or netted against the list-price totals.
