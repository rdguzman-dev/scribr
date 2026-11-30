"""Evaluate an audio LLM on materialized WAVs, with a four-example cap."""

import argparse
import importlib.metadata
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from experiments.common.materialize import Manifest, materialize
from experiments.common.predictions import TextPredictions
from experiments.common.report import write_report
from experiments.common.spec import ExperimentSpec
from experiments.common.transcription import load_recordings
from scribr.llm import LLMConfig, LLMTranscriber
from scribr.llm.table import PROMPT_VERSION
from scribr.representation import melody_to_text

from .records import RunRecords, score_run

_DIR = Path(__file__).resolve().parent


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path)
    source.add_argument(
        "--manifest", type=Path, help="reuse exact baseline WAVs"
    )
    parser.add_argument("--soundfont", type=Path)
    parser.add_argument(
        "--artifacts-dir", type=Path, default=_DIR / "artifacts"
    )
    parser.add_argument("--max-examples", type=_positive_int, default=4)
    parser.add_argument(
        "--model", help="override LLM_MODEL or SCRIBR_LLM_MODEL"
    )
    parser.add_argument(
        "--provider", choices=("gemini", "qwen"), default="gemini"
    )
    parser.add_argument("--base-url", help="override QWEN_BASE_URL")
    parser.add_argument("--unquantized", action="store_true")
    parser.add_argument("--trim-leading-silence", action="store_true")
    parser.add_argument("--silence-threshold", type=float, default=2 / 32768)
    parser.add_argument("--max-attempts", type=_positive_int, default=3)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--min-interval-seconds", type=float, default=1.0)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    config = LLMConfig(
        model=args.model,
        provider=args.provider,
        qwen_base_url=args.base_url,
        trim_leading_silence=args.trim_leading_silence,
        silence_threshold=args.silence_threshold,
        quantize=not args.unquantized,
        max_attempts=args.max_attempts,
        timeout_seconds=args.timeout_seconds,
        min_interval_seconds=args.min_interval_seconds,
    )
    if not config.model:
        parser.error("set LLM_MODEL or SCRIBR_LLM_MODEL, or pass --model")

    if args.manifest:
        source_manifest = Manifest.load(args.manifest)
        source_dir = args.manifest.parent
    else:
        spec = ExperimentSpec.load(args.config or _DIR / "config.json")
        # Apply the spending cap before synthesis, even for full-split configs.
        size = spec.dataset.sample_size
        spec = replace(
            spec,
            dataset=replace(
                spec.dataset,
                sample_size=min(size, args.max_examples)
                if size
                else args.max_examples,
            ),
        )
        source_manifest = materialize(
            spec, args.artifacts_dir, soundfont_path=args.soundfont
        )
        source_dir = args.artifacts_dir

    manifest = replace(
        source_manifest,
        experiment=f"llm_{config.provider}",
        examples=source_manifest.examples[: args.max_examples],
    )
    if not manifest.examples:
        parser.error("manifest must contain at least one example")
    cache_dir = (
        None
        if args.no_cache
        else (args.cache_dir or args.artifacts_dir / "responses")
    )
    records = RunRecords(
        args.artifacts_dir / "responses.json",
        {
            "provider": config.provider,
            "model": config.model,
            "generation_options": {
                "max_output_tokens": config.max_output_tokens,
                "temperature": 0 if config.provider == "gemini" else None,
                "response_mime_type": "text/plain"
                if config.provider == "gemini"
                else None,
                "stream": config.provider == "qwen",
            },
            "parameters": asdict(config),
            "prompt_version": PROMPT_VERSION,
            "prediction_time_unit": "quarter_note_beats",
            "selected_ids": [item.id for item in manifest.examples],
            "dataset": asdict(manifest.config.dataset),
        },
    )
    transcriber = LLMTranscriber(
        config, cache_dir=cache_dir, on_prompt=records.on_prompt
    )
    try:
        evaluation, estimates, invalid = score_run(
            load_recordings(manifest, source_dir),
            transcriber,
            manifest.config.synthesis.tempo,
            records,
        )
    finally:
        transcriber.close()

    predictions_dir = args.artifacts_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    for example_id, melody in estimates.items():
        (predictions_dir / f"{example_id}.txt").write_text(
            melody_to_text(melody), encoding="utf-8"
        )
    json_path, markdown_path = write_report(
        manifest,
        evaluation,
        TextPredictions(melodies=estimates, missing=(), errors=invalid),
        args.artifacts_dir,
        soundfont_path=args.soundfont,
        extra={
            "parameters": asdict(config),
            "source": {"manifest": source_manifest.to_dict()},
            "llm": {
                "provider": config.provider,
                "prompt_version": PROMPT_VERSION,
                "max_examples": args.max_examples,
                "selected_ids": [item.id for item in manifest.examples],
                "api_calls": transcriber.api_calls,
                "cache_hits": transcriber.cache_hits,
                "cache_enabled": cache_dir is not None,
                "responses_file": records.path.name,
                **records.data["summary"],
            },
        },
        package_versions={
            "google-genai": importlib.metadata.version("google-genai"),
            "numpy": np.__version__,
            "httpx2": importlib.metadata.version("httpx2"),
        },
    )
    primary = evaluation.metrics["F-measure_no_offset"]
    print(f"Primary F-measure_no_offset: {primary:.4f}")
    print(f"Secondary F-measure: {evaluation.metrics['F-measure']:.4f}")
    summary = records.data["summary"]
    print(f"Invalid examples: {summary['invalid_count']}/{len(estimates)}")
    print(f"Total time: {summary['total_elapsed_seconds']:.3f} s")
    print(f"Time per example: {summary['seconds_per_example']:.3f} s")
    print(
        f"API request time: {summary['api_elapsed_seconds']:.3f} s "
        "(includes network; excludes cache reuse and retry waits)"
    )
    print(
        f"Cache hits: {summary['cache_hits']}; "
        f"local reuse time: {summary['cache_elapsed_seconds']:.3f} s"
    )
    print(f"Wrote {records.path}")
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")


if __name__ == "__main__":
    main()
