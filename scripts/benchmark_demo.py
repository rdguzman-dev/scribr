"""Benchmark demo CPU evaluation or offline reference-asset workloads.

Subcommands:

- `evaluation`: benchmark pYIN, log-mel CNN inference, and prediction-audio
  rendering across one or more worker-process counts.
- `offline-assets`: benchmark reference synthesis, score rendering, static
  spectrogram rendering, and optional direct-to-S3 writes for a sample of
  test-split examples at all four presets.

Both commands write JSON and Markdown reports. The offline command needs the
optional `verovio` package (and `boto3` when `--s3-bucket` is set):

```bash
uv run --with verovio --with boto3 python -m scripts.benchmark_demo \
  offline-assets --examples 16 --s3-bucket my-bucket
```
"""

import argparse
import sys
from pathlib import Path

from experiments.common.synthesis import resolve_soundfont_path
from experiments.demo.benchmark_common import (
    DEFAULT_CNN_CHECKPOINT,
    DEFAULT_PARAMETERS_PATH,
)
from experiments.demo.benchmark_evaluation import (
    EvaluationBenchmarkOptions,
    run_evaluation_benchmark,
)
from experiments.demo.benchmark_offline import (
    OfflineBenchmarkOptions,
    run_offline_benchmark,
)
from experiments.demo.benchmark_report import write_benchmark_reports

DEFAULT_OUTPUT_DIR = Path("outputs") / "benchmarks"


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the selected benchmark, and write its reports."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)

    evaluation = subparsers.add_parser(
        "evaluation",
        help="benchmark CPU evaluation workloads",
    )
    _add_common_arguments(evaluation)
    evaluation.add_argument(
        "--parameters",
        type=Path,
        default=DEFAULT_PARAMETERS_PATH,
        help="pYIN tuning parameters JSON",
    )
    evaluation.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CNN_CHECKPOINT,
        help="log-mel CNN checkpoint",
    )
    evaluation.add_argument(
        "--cnn-config",
        type=Path,
        default=None,
        help="adjacent CNN config.json (defaults to config.json beside checkpoint)",
    )
    evaluation.add_argument(
        "--examples",
        type=int,
        default=64,
        help="number of test-split examples to benchmark",
    )
    evaluation.add_argument(
        "--workers",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="worker-process counts to benchmark",
    )
    evaluation.add_argument(
        "--warmup-rounds",
        type=int,
        default=2,
        help="untimed warmup passes per worker",
    )
    evaluation.add_argument(
        "--torch-threads",
        type=int,
        default=1,
        help="intra-op CPU threads per worker process",
    )
    evaluation.add_argument(
        "--report-name",
        default="evaluation",
        help="report base name under --output-dir",
    )

    offline = subparsers.add_parser(
        "offline-assets",
        help="benchmark offline reference-asset generation and S3 writes",
    )
    _add_common_arguments(offline)
    offline.add_argument(
        "--examples",
        type=int,
        default=16,
        help="number of test-split examples rendered at all four presets",
    )
    offline.add_argument(
        "--s3-bucket",
        default=None,
        help="route benchmark objects directly to this S3 bucket",
    )
    offline.add_argument(
        "--s3-prefix",
        default="benchmarks/reference-assets",
        help="S3 key prefix for benchmark objects",
    )
    offline.add_argument(
        "--s3-region",
        default=None,
        help="optional AWS region override for the S3 client",
    )
    offline.add_argument(
        "--report-name",
        default="offline-assets",
        help="report base name under --output-dir",
    )

    args = parser.parse_args(argv)

    try:
        soundfont = resolve_soundfont_path(args.soundfont)
        assert soundfont is not None
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2

    output_dir = Path(args.output_dir)

    try:
        if args.command == "evaluation":
            checkpoint = Path(args.checkpoint)
            config_path = (
                Path(args.cnn_config)
                if args.cnn_config is not None
                else checkpoint.with_name("config.json")
            )
            options = EvaluationBenchmarkOptions(
                soundfont=soundfont,
                data_root=Path(args.data_root) if args.data_root else None,
                parameters_path=Path(args.parameters),
                checkpoint_path=checkpoint,
                config_path=config_path,
                examples=args.examples,
                worker_counts=tuple(args.workers),
                warmup_rounds=args.warmup_rounds,
                torch_threads=args.torch_threads,
                label=args.label,
            )
            report = run_evaluation_benchmark(options)
            json_path, markdown_path = write_benchmark_reports(
                report,
                output_dir,
                name=args.report_name,
            )
            print(
                "Recommended initial worker cap: "
                f"{report['recommendation']['recommended_cap']}"
            )
            print(f"Wrote {json_path}")
            print(f"Wrote {markdown_path}")
            return 0

        options = OfflineBenchmarkOptions(
            soundfont=soundfont,
            data_root=Path(args.data_root) if args.data_root else None,
            examples=args.examples,
            s3_bucket=args.s3_bucket,
            s3_prefix=args.s3_prefix,
            s3_region=args.s3_region,
            label=args.label,
        )
        report = run_offline_benchmark(options)
        json_path, markdown_path = write_benchmark_reports(
            report,
            output_dir,
            name=args.report_name,
        )
    except (ImportError, FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1

    if args.s3_bucket is None:
        print(
            "Note: --s3-bucket was not set; direct-to-S3 writes were "
            "skipped.",
            file=sys.stderr,
        )

    extrapolation = report["extrapolation"]
    print(
        "Estimated full-build compute: "
        f"{extrapolation['compute_cpu_hours']:.2f} CPU-hours"
    )
    print(
        "Estimated full-build wall time: "
        f"{extrapolation['wall_hours_2_workers_linear']:.2f} h "
        "(2 workers), "
        f"{extrapolation['wall_hours_4_workers_linear']:.2f} h "
        "(4 workers)"
    )
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")
    return 0


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="directory for JSON and Markdown reports",
    )
    parser.add_argument(
        "--soundfont",
        type=Path,
        default=None,
        help="SoundFont path; defaults to $SCRIBR_SOUNDFONT",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="dataset root; defaults to $SCRIBR_DATA_ROOT",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="optional instance label written into the report",
    )


if __name__ == "__main__":
    raise SystemExit(main())
