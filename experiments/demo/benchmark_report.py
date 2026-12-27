"""JSON and Markdown reports for the demo workload benchmarks."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from experiments.common.json import write_json
from experiments.common.markdown import display, markdown_table


def write_benchmark_reports(
    report: Mapping[str, Any],
    output_dir: Path,
    *,
    name: str,
) -> tuple[Path, Path]:
    """Write `<name>.json` and `<name>.md` into `output_dir`."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / f"{name}.json"
    markdown_path = destination / f"{name}.md"
    write_json(dict(report), json_path)

    if report.get("kind") == "evaluation":
        text = render_evaluation_report(report)
    elif report.get("kind") == "offline_assets":
        text = render_offline_report(report)
    else:
        raise ValueError(
            f"unknown benchmark report kind {report.get('kind')!r}"
        )

    markdown_path.write_text(text, encoding="utf-8")
    return json_path, markdown_path


def render_evaluation_report(report: Mapping[str, Any]) -> str:
    """Render the CPU evaluation benchmark report as Markdown."""
    lines = ["# Demo CPU evaluation benchmark", ""]
    lines.extend(_environment_section(report.get("environment", {})))
    options = report.get("options", {})
    fixture = report.get("fixture", {})
    lines.extend(
        [
            "## Sample",
            "",
            markdown_table(
                ("Field", "Value"),
                [
                    ("Examples", display(fixture.get("examples"))),
                    (
                        "Fixture preparation (s)",
                        _seconds(fixture.get("fixture_preparation_seconds")),
                    ),
                    ("Warmup rounds", display(options.get("warmup_rounds"))),
                    (
                        "Torch threads per worker",
                        display(options.get("torch_threads")),
                    ),
                    ("SoundFont", display(options.get("soundfont"))),
                    (
                        "pYIN parameters",
                        display(options.get("parameters_path")),
                    ),
                    (
                        "CNN checkpoint",
                        display(options.get("checkpoint_path")),
                    ),
                    ("CNN config", display(options.get("config_path"))),
                ],
            ),
            "",
            "## Concurrency results",
            "",
            markdown_table(
                (
                    "Workers",
                    "Tasks",
                    "Wall (s)",
                    "Work wall (s)",
                    "Startup max (s)",
                    "Jobs/s",
                    "Mean job CPU (s)",
                    "Max worker RSS (MiB)",
                    "Sum worker RSS (MiB)",
                    "Speedup",
                    "Efficiency",
                ),
                [
                    (
                        str(run["workers"]),
                        str(run["tasks"]),
                        _seconds(run.get("wall_seconds_including_startup")),
                        _seconds(run.get("worker_work_seconds")),
                        _seconds(run.get("worker_startup_seconds_max")),
                        _number(run.get("jobs_per_second"), 3),
                        _seconds(run.get("mean_job_cpu_seconds"), 4),
                        _number(
                            run["memory"].get("max_worker_peak_rss_mib"),
                            1,
                        ),
                        _number(
                            run["memory"].get("sum_worker_peak_rss_mib"),
                            1,
                        ),
                        _number(run.get("speedup_vs_single"), 2),
                        _number(run.get("parallel_efficiency"), 2),
                    )
                    for run in report.get("runs", [])
                ],
            ),
            "",
            "## Workload latency",
            "",
            markdown_table(
                (
                    "Workers",
                    "Workload",
                    "Count",
                    "Mean (ms)",
                    "Median (ms)",
                    "p95 (ms)",
                    "Max (ms)",
                    "Total (s)",
                ),
                [
                    (
                        str(run["workers"]),
                        name,
                        str(stats["count"]),
                        _millis(stats.get("mean_seconds")),
                        _millis(stats.get("median_seconds")),
                        _millis(stats.get("p95_seconds")),
                        _millis(stats.get("max_seconds")),
                        _seconds(stats.get("total_seconds")),
                    )
                    for run in report.get("runs", [])
                    for name, stats in run.get("workloads", {}).items()
                ],
            ),
            "",
        ]
    )
    lines.extend(_evaluation_recommendation(report))
    return "\n".join(lines).rstrip() + "\n"


def _evaluation_recommendation(report: Mapping[str, Any]) -> list[str]:
    recommendation = report.get("recommendation", {})
    recommended = recommendation.get("recommended_cap")
    environment = report.get("environment", {})
    lines = [
        "## Recommended initial global evaluation-worker cap",
        "",
        (
            "Provisional recommendation from the measured CPU/memory runs: "
            f"**{display(recommended)}** concurrent evaluation worker(s)."
        ),
        "",
        (
            "A concurrency level is accepted when aggregate worker peak RSS "
            f"stays within {recommendation.get('memory_fraction_limit')} of "
            "host memory and parallel efficiency is at least "
            f"{recommendation.get('min_parallel_efficiency')}. This covers "
            "CPU-only evaluation work; GPT-6.3 Astra provider latency and "
            "queue waiting are outside this benchmark and must be reviewed "
            "against the 2–4 minute total evaluation target."
        ),
        "",
        (
            f"Host logical CPUs: {display(environment.get('logical_cpus'))}; "
            f"host memory (MiB): "
            f"{_number(environment.get('total_memory_mib'), 1)}; "
            f"recommendation memory limit (MiB): "
            f"{_number(recommendation.get('memory_limit_mib'), 1)}."
        ),
        "",
        markdown_table(
            (
                "Workers",
                "Sum worker RSS (MiB)",
                "Memory within limit",
                "Parallel efficiency",
                "Efficiency within limit",
                "Accepted",
            ),
            [
                (
                    str(item["workers"]),
                    _number(item.get("sum_worker_peak_rss_mib"), 1),
                    _yes_no(item.get("memory_within_limit")),
                    _number(item.get("parallel_efficiency"), 2),
                    _yes_no(item.get("efficiency_within_limit")),
                    _yes_no(item.get("accepted")),
                )
                for item in recommendation.get("evaluations", [])
            ],
        ),
        "",
    ]
    return lines


def render_offline_report(report: Mapping[str, Any]) -> str:
    """Render the offline reference-asset benchmark report as Markdown."""
    lines = ["# Demo offline reference-asset benchmark", ""]
    lines.extend(_environment_section(report.get("environment", {})))
    options = report.get("options", {})
    sample = report.get("sample", {})
    lines.extend(
        [
            "## Sample and destination",
            "",
            markdown_table(
                ("Field", "Value"),
                [
                    ("Examples", display(sample.get("examples"))),
                    ("Combinations", display(sample.get("combinations"))),
                    (
                        "Presets",
                        ", ".join(sample.get("presets", [])),
                    ),
                    ("SoundFont", display(options.get("soundfont"))),
                    ("S3 enabled", _yes_no(options.get("s3_bucket"))),
                    ("S3 bucket", display(options.get("s3_bucket"))),
                    ("S3 prefix", display(options.get("s3_prefix"))),
                    ("S3 region", display(options.get("s3_region"))),
                ],
            ),
            "",
            "## Stage latency",
            "",
            markdown_table(
                (
                    "Stage",
                    "Count",
                    "Mean (ms)",
                    "Median (ms)",
                    "p95 (ms)",
                    "Max (ms)",
                    "Total (s)",
                ),
                [
                    (
                        name,
                        str(stats["count"]),
                        _millis(stats.get("mean_seconds")),
                        _millis(stats.get("median_seconds")),
                        _millis(stats.get("p95_seconds")),
                        _millis(stats.get("max_seconds")),
                        _seconds(stats.get("total_seconds")),
                    )
                    for name, stats in report.get("stages", {}).items()
                ],
            ),
            "",
            "## Full 88,240-combination extrapolation",
            "",
        ]
    )
    extrapolation = report.get("extrapolation", {})
    lines.append(
        markdown_table(
            ("Metric", "Value"),
            [
                (
                    "Example + preset combinations",
                    str(extrapolation.get("combinations")),
                ),
                (
                    "Unique ground-truth scores",
                    str(extrapolation.get("examples")),
                ),
                (
                    "Expected objects (WAV + PNG + SVG)",
                    str(extrapolation.get("objects")),
                ),
                (
                    "Compute CPU hours (synthesis + score + spectrogram)",
                    _number(extrapolation.get("compute_cpu_hours"), 2),
                ),
                (
                    "Direct-to-S3 write time (h, sequential)",
                    _hours(extrapolation.get("s3_write_seconds")),
                ),
                (
                    "Total single-process time (h)",
                    _number(extrapolation.get("total_single_process_hours"), 2),
                ),
                (
                    "Wall time with 2 workers (h, linear estimate)",
                    _number(extrapolation.get("wall_hours_2_workers_linear"), 2),
                ),
                (
                    "Wall time with 4 workers (h, linear estimate)",
                    _number(extrapolation.get("wall_hours_4_workers_linear"), 2),
                ),
                (
                    "Estimated WAV storage (GiB)",
                    _number(
                        extrapolation.get("storage_gib", {}).get("wav"), 2
                    ),
                ),
                (
                    "Estimated PNG storage (GiB)",
                    _number(
                        extrapolation.get("storage_gib", {}).get("png"), 2
                    ),
                ),
                (
                    "Estimated SVG storage (GiB)",
                    _number(
                        extrapolation.get("storage_gib", {}).get("svg"), 2
                    ),
                ),
                (
                    "Estimated total storage (GiB)",
                    _number(
                        extrapolation.get("storage_gib", {}).get("total"), 2
                    ),
                ),
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Memory",
            "",
            markdown_table(
                ("Field", "MiB"),
                [
                    (
                        "Peak RSS after imports and synthesizer setup",
                        _number(
                            report.get("memory", {}).get(
                                "peak_rss_after_init_mib"
                            ),
                            1,
                        ),
                    ),
                    (
                        "Peak RSS after workload",
                        _number(
                            report.get("memory", {}).get("peak_rss_mib"),
                            1,
                        ),
                    ),
                ],
            ),
            "",
            "## Notes",
            "",
            (
                "- The benchmark ran sequentially in one process; the 2- and "
                "4-worker wall-time estimates assume linear parallel scaling "
                "and no contention."
            ),
            (
                "- Direct-to-S3 timings cover object PUT calls from the EC2 "
                "instance in the selected region and omit manifest writes."
            ),
            (
                "- The pre-benchmark cost estimate assumed roughly 12–37 "
                "CPU-hours and 3–19 wall-clock hours on 2–4 vCPUs for the "
                "full build; compare those bounds with the extrapolation "
                "above."
            ),
            "",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _environment_section(
    environment: Mapping[str, Any],
) -> list[str]:
    packages = environment.get("packages", {})
    package_summary = ", ".join(
        f"{name} {version}"
        for name, version in packages.items()
        if version is not None
    )
    return [
        "## Environment",
        "",
        markdown_table(
            ("Field", "Value"),
            [
                ("Label", display(environment.get("label"))),
                ("Timestamp (UTC)", display(environment.get("timestamp_utc"))),
                ("Platform", display(environment.get("platform"))),
                ("Processor", display(environment.get("processor"))),
                ("Logical CPUs", display(environment.get("logical_cpus"))),
                (
                    "Total memory (MiB)",
                    _number(environment.get("total_memory_mib"), 1),
                ),
                ("Python", display(environment.get("python"))),
                ("Git commit", display(environment.get("git_commit"))),
                ("Packages", package_summary or "n/a"),
            ],
        ),
        "",
    ]


def _number(value: Any, digits: int) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _seconds(value: Any, digits: int = 3) -> str:
    return _number(value, digits)


def _millis(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value) * 1000.0:.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _hours(seconds: Any, digits: int = 2) -> str:
    if seconds is None:
        return "n/a"
    try:
        return f"{float(seconds) / 3600.0:.{digits}f}"
    except (TypeError, ValueError):
        return str(seconds)


def _yes_no(value: Any) -> str:
    if value is None:
        return "n/a"
    return "yes" if bool(value) else "no"
