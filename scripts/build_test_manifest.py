"""Build and validate the official test-split metadata/reference manifest.

Streams the `test` split in its existing iteration order, assigns stable
IDs `00000` through `22059`, validates the dataset, and writes a
deterministic JSON manifest. When a SoundFont is supplied or configured
through `SCRIBR_SOUNDFONT`, each reference melody is also synthesized with
the default piano settings to reject completely silent output.

Usage:

```text
uv run python scripts/build_test_manifest.py \
  --output outputs/manifests/dataset.json \
  --soundfont GeneralUser-GS.sf2
```
"""

import argparse
import os
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

from scribr.data import MelodyDataset
from scribr.data.manifest import (
    EXPECTED_TEST_RECORD_COUNT,
    ManifestValidationError,
    build_test_split_manifest,
)
from scribr.representation import MelodyExample
from scribr.synthesis import SOUNDFONT_ENV_VAR, Synthesizer

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "manifests"
    / "dataset.json"
)


def _progress(
    examples: Iterable[MelodyExample],
    *,
    total: int,
) -> Iterator[MelodyExample]:
    for index, example in enumerate(examples, start=1):
        if index % 1000 == 0 or index == total:
            print(
                f"Validating test split: {index}/{total} records",
                file=sys.stderr,
            )

        yield example


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, build the manifest, and report validation errors."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"manifest output path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="dataset root (default: SCRIBR_DATA_ROOT or data/raw/...)",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=EXPECTED_TEST_RECORD_COUNT,
        help=(
            "required record count "
            f"(default: {EXPECTED_TEST_RECORD_COUNT})"
        ),
    )
    parser.add_argument(
        "--soundfont",
        type=Path,
        default=None,
        help=(
            "SoundFont for the silent-synthesis check "
            f"(default: ${SOUNDFONT_ENV_VAR})"
        ),
    )
    args = parser.parse_args(argv)

    dataset = MelodyDataset(split="test", root=args.root)
    soundfont = args.soundfont or os.environ.get(SOUNDFONT_ENV_VAR)
    synthesizer = (
        Synthesizer(soundfont).synthesize if soundfont is not None else None
    )

    if synthesizer is None:
        print(
            f"Note: no SoundFont configured; skipping reference-synthesis "
            f"silence check (pass --soundfont or set "
            f"{SOUNDFONT_ENV_VAR}).",
            file=sys.stderr,
        )

    try:
        manifest = build_test_split_manifest(
            _progress(dataset, total=args.expected_count),
            expected_count=args.expected_count,
            synthesizer=synthesizer,
        )

    except ManifestValidationError as error:
        print(error, file=sys.stderr)
        return 1

    manifest.save(args.output)
    print(
        f"Wrote validated manifest with {manifest.record_count} examples "
        f"to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
