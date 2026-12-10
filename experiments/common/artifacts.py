"""Read materialized artifacts and verify their manifest hashes."""

import hashlib
from pathlib import Path

from scribr.representation import Melody, melody_from_text

from .materialize import ManifestExample


def read_verified(path: Path, expected_sha256: str) -> bytes:
    """Read `path` after verifying its contents against `expected_sha256`.

    Raises:
        ValueError: If the file contents do not match the expected hash.
    """
    data = path.read_bytes()

    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"artifact hash mismatch: {path}")

    return data


def load_reference(manifest_dir: Path, example: ManifestExample) -> Melody:
    """Load and verify the reference note table for `example`.

    Raises:
        ValueError: If the reference file does not match the manifest hash.
    """
    try:
        data = read_verified(
            manifest_dir / example.reference, example.reference_sha256
        )
    except ValueError:
        raise ValueError(f"reference hash mismatch: {example.id}") from None

    return melody_from_text(data.decode("utf-8"))
