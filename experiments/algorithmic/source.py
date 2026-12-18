"""Shared source setup for algorithmic experiment scripts."""

import argparse
from pathlib import Path

from experiments.common.materialize import Manifest, materialize
from experiments.common.spec import ExperimentSpec

_DIR = Path(__file__).resolve().parent
_ARTIFACTS_DIR = _DIR / "artifacts"
_CONFIG_PATH = _DIR / "config.json"


def add_source_arguments(
    parser: argparse.ArgumentParser,
    *,
    manifest_help: str,
    parameters_help: str,
) -> None:
    """Add shared source and parameter arguments to `parser`."""
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path)
    source.add_argument("--manifest", type=Path, help=manifest_help)
    parser.add_argument("--soundfont", type=Path)
    parser.add_argument("--parameters", type=Path, help=parameters_help)
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=_ARTIFACTS_DIR,
        help="directory for materialized artifacts and reports",
    )


def resolve_source(
    *,
    manifest: Path | None,
    config: Path | None,
    artifacts_dir: Path,
    soundfont: Path | None,
) -> tuple[Manifest, ExperimentSpec, Path]:
    """Load a manifest or materialize the configured spec.

    Returns:
        The manifest, its specification, and the directory containing its
        artifacts.
    """
    if manifest is not None:
        loaded = Manifest.load(manifest)
        return loaded, loaded.config, manifest.parent

    spec = ExperimentSpec.load(config or _CONFIG_PATH)
    materialized = materialize(spec, artifacts_dir, soundfont_path=soundfont)
    return materialized, spec, artifacts_dir
