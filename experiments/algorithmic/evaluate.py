"""Evaluate the algorithmic transcriber on a split or a baseline manifest."""

import argparse
import importlib.metadata
from dataclasses import asdict

import numpy as np

from experiments.algorithmic.source import (
    add_source_arguments,
    resolve_source,
)
from experiments.common.json import read_json
from experiments.common.predictions import TextPredictions
from experiments.common.report import write_report
from experiments.common.transcription import (
    load_recordings,
    score_recordings,
)
from scribr.algorithmic import AlgorithmicConfig, AlgorithmicTranscriber


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(
        parser,
        manifest_help="score the exact materialized human-baseline audio",
        parameters_help="JSON mapping of AlgorithmicConfig parameters",
    )
    args = parser.parse_args()

    config = AlgorithmicConfig(
        **read_json(args.parameters) if args.parameters else {}
    )
    transcriber = AlgorithmicTranscriber(config)
    artifacts_dir = args.artifacts_dir
    manifest, spec, source_dir = resolve_source(
        manifest=args.manifest,
        config=args.config,
        artifacts_dir=artifacts_dir,
        soundfont=args.soundfont,
    )

    recordings = load_recordings(manifest, source_dir)
    evaluation, estimates = score_recordings(
        recordings, transcriber, spec.synthesis.tempo, verbose=True
    )
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    provenance = {"manifest": manifest.to_dict()}

    json_path, markdown_path = write_report(
        manifest,
        evaluation,
        TextPredictions(melodies=estimates, missing=(), errors={}),
        artifacts_dir,
        soundfont_path=args.soundfont,
        extra={
            "parameters": asdict(config),
            "source": provenance,
        },
        package_versions={
            "librosa": importlib.metadata.version("librosa"),
            "numpy": np.__version__,
        },
    )

    print(
        f"F-measure_no_offset: {evaluation.metrics['F-measure_no_offset']:.4f}"
    )
    print(f"F-measure: {evaluation.metrics['F-measure']:.4f}")
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")


if __name__ == "__main__":
    main()
