"""Re-score a saved LLM run on a subset without provider requests."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from dataclasses import replace
from os.path import relpath
from pathlib import Path

from experiments.common.json import read_json
from experiments.common.materialize import Manifest, ManifestExample
from experiments.common.predictions import load_text_predictions
from experiments.common.report import write_report
from experiments.common.scoring import evaluate_predictions
from scribr.representation import Melody, melody_from_text

_DIR = Path(__file__).resolve().parent
_DEFAULT_MANIFEST = (
    _DIR.parent / "human_baseline" / "artifacts" / "manifest.json"
)


def _reference(manifest_dir: Path, example: ManifestExample) -> Melody:
    data = (manifest_dir / example.reference).read_bytes()

    if hashlib.sha256(data).hexdigest() != example.reference_sha256:
        raise ValueError(f"reference hash mismatch: {example.id}")

    return melody_from_text(data.decode("utf-8"))


def rescore_run(
    run_dir: Path,
    manifest: Manifest,
    manifest_dir: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Score saved predictions for the examples listed in `manifest`.

    The saved prediction files and response records are read-only. The
    output directory receives filtered predictions plus fresh reports.
    """
    source_report = read_json(run_dir / "report.json")
    records = read_json(run_dir / "responses.json")

    if records.get("schema_version") != 1:
        raise ValueError("unsupported responses.json schema_version")

    records_by_id = {entry["id"]: entry for entry in records["examples"]}
    selected_ids = [example.id for example in manifest.examples]
    missing_records = [
        example_id
        for example_id in selected_ids
        if example_id not in records_by_id
    ]

    if missing_records:
        raise ValueError(
            "saved run is missing response records for: "
            + ", ".join(missing_records)
        )

    predictions = load_text_predictions(manifest, run_dir / "predictions")

    if predictions.missing or predictions.errors:
        raise ValueError(
            "saved run predictions do not cover the manifest: "
            f"{len(predictions.missing)} missing, "
            f"{len(predictions.errors)} unparseable"
        )

    items = []
    for example in manifest.examples:
        items.append(
            (
                example.id,
                _reference(manifest_dir, example),
                predictions.melodies[example.id],
                example.instrument.value,
            )
        )

    evaluation = evaluate_predictions(
        items, tempo=manifest.config.synthesis.tempo
    )
    selected_records = [
        records_by_id[example_id] for example_id in selected_ids
    ]
    statuses = Counter(entry["status"] for entry in selected_records)
    invalid_ids = [
        entry["id"] for entry in selected_records if entry["status"] != "valid"
    ]
    report_manifest = replace(
        manifest, experiment=str(source_report["experiment"])
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir(exist_ok=True)

    for example in report_manifest.examples:
        source = run_dir / "predictions" / f"{example.id}.txt"
        (predictions_dir / source.name).write_bytes(source.read_bytes())

    setup = records["setup"]
    run_summary = source_report.get("llm", {})
    json_path, markdown_path = write_report(
        report_manifest,
        evaluation,
        predictions,
        output_dir,
        extra={
            "parameters": source_report.get("parameters", {}),
            "source": {
                "manifest": report_manifest.to_dict(),
                "artifacts_dir": relpath(
                    manifest_dir.resolve(), output_dir.resolve()
                ),
                "rescored_from": relpath(
                    run_dir.resolve(), output_dir.resolve()
                ),
            },
            "setup": source_report.get("setup"),
            "llm": {
                "provider": setup.get("provider"),
                "model": setup.get("model"),
                "prompt_version": setup.get("prompt_version"),
                "max_examples": len(selected_ids),
                "selected_ids": selected_ids,
                "status_counts": dict(sorted(statuses.items())),
                "valid_count": statuses["valid"],
                "invalid_count": len(invalid_ids),
                "invalid_ids": invalid_ids,
                "cache_hits": sum(
                    bool(entry.get("cache_hit"))
                    for entry in selected_records
                ),
                "rescored_from_run": relpath(
                    run_dir.resolve(), output_dir.resolve()
                ),
                "source_run": run_summary,
            },
        },
    )

    return json_path, markdown_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help=(
            "saved run directory with report.json, responses.json, "
            "and predictions"
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=_DEFAULT_MANIFEST,
        help="manifest for the subset to score",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="directory for the filtered predictions and reports",
    )
    args = parser.parse_args()

    manifest = Manifest.load(args.manifest)
    json_path, markdown_path = rescore_run(
        args.run, manifest, args.manifest.parent, args.output_dir
    )
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")


if __name__ == "__main__":
    main()
