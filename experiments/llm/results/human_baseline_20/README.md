# LLM results on the final 20-example human baseline subset

These scores are derived offline from the saved 40-example Qwen run in
[`../human_baseline/runs/v0/qwen-v0-20261204`](../human_baseline/runs/v0/qwen-v0-20261204).
No inference requests were made. The saved prediction files and response
records were filtered to the final 20-example human-baseline manifest, then
scored with the shared `mir_eval` pipeline.

| Instrument | Examples | Valid answers | Failed answers | Pitch/onset F1 | Offset-aware F1 |
| --- | --- | --- | --- | --- | --- |
| Piano | 5 | 4 | 1 | 0.1268 | 0.1122 |
| Acoustic guitar | 5 | 5 | 0 | 0.0671 | 0.0000 |
| Electric guitar | 5 | 5 | 0 | 0.0805 | 0.0324 |
| Violin | 5 | 4 | 1 | 0.0926 | 0.0235 |
| All | 20 | 17 | 3 | 0.0917 | 0.0420 |

The three saved failures are `3358-violin`, `1041-piano`, and
`7623-piano`. They remain empty predictions in the aggregate mean, matching
the original evaluation policy. A parseable answer is not necessarily
musically correct; the low scores reflect the saved run's transcriptions.

## Reproduction

```bash
uv run python -m experiments.llm.rescore \
  --run experiments/llm/results/human_baseline/runs/v0/qwen-v0-20261204 \
  --manifest experiments/human_baseline/artifacts/manifest.json \
  --output-dir experiments/llm/results/human_baseline_20
```

The run directory contains filtered `predictions/`, `report.json`, and
`report.md`. The source run is read-only and remains the canonical record of
the raw API responses and prompts.
