"""Default paths for the human-baseline scripts."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
MANIFEST = PACKAGE_DIR / "artifacts" / "manifest.json"
TRANSCRIPTIONS_DIR = PACKAGE_DIR / "transcriptions"
DEFAULT_OUTPUT_DIR = PACKAGE_DIR / "artifacts" / "error-overlays"
