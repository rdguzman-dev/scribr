"""Load verified manifest recordings and score any `Transcriber`."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scribr.representation import Melody
from scribr.transcription import Transcriber
from scribr.wav import decode_wav

from .artifacts import load_reference, read_verified
from .materialize import Manifest
from .scoring import ExperimentEvaluation, evaluate_predictions


@dataclass(frozen=True, slots=True, eq=False)
class Recording:
    """One materialized example, decoded and ready to transcribe.

    Attributes:
        example_id: Stable manifest ID, `<sample index>-<instrument>`.
        reference: Reference melody read from the note table.
        audio: Mono `float32` samples in `[-1, 1]`.
        sample_rate: Analysis sample rate from the WAV header.
        group: Group used for grouped metrics, currently the instrument.
    """

    example_id: str
    reference: Melody
    audio: np.ndarray
    sample_rate: int
    group: str


def load_recordings(
    manifest: Manifest, artifacts_dir: Path
) -> Iterator[Recording]:
    """Yield one decoded `Recording` per manifest example.

    WAV and reference files are verified against the manifest hashes
    before being decoded.
    """
    if not manifest.examples:
        raise ValueError("manifest must contain at least one example")

    for example in manifest.examples:
        wav_bytes = read_verified(
            artifacts_dir / example.wav, example.wav_sha256
        )
        audio, sample_rate = decode_wav(wav_bytes)

        if sample_rate != manifest.config.synthesis.sample_rate:
            raise ValueError("WAV sample rate does not match manifest")

        yield Recording(
            example_id=example.id,
            reference=load_reference(artifacts_dir, example),
            audio=audio,
            sample_rate=sample_rate,
            group=example.group or example.instrument.value,
        )


def load_recording(
    manifest: Manifest, artifacts_dir: Path, example_id: str
) -> Recording:
    """Return the recording for `example_id` from `manifest`.

    Raises:
        ValueError: If `example_id` is not in `manifest`.
    """
    for recording in load_recordings(manifest, artifacts_dir):
        if recording.example_id == example_id:
            return recording

    raise ValueError(f"{example_id!r} is not in {artifacts_dir.parent}")


def score_recordings(
    recordings: Iterable[Recording],
    transcriber: Transcriber,
    tempo: float,
    *,
    verbose: bool = False,
) -> tuple[ExperimentEvaluation, dict[str, Melody]]:
    """Transcribe and score recordings, returning scores and estimates.

    Args:
        recordings: Decoded recordings to score.
        transcriber: Approach to run on each recording.
        tempo: Tempo in BPM used to convert beats to seconds.
        verbose: Print one line per transcribed example.

    Returns:
        The batch evaluation and the estimate per example ID.
    """
    estimates: dict[str, Melody] = {}

    def items() -> Iterator[tuple[str, Melody, Melody, str]]:
        for recording in recordings:
            estimate = transcriber.transcribe(
                recording.audio, recording.sample_rate, tempo
            )
            estimates[recording.example_id] = estimate

            if verbose:
                print(
                    f"Transcribed {recording.example_id}: "
                    f"{len(estimate)} note(s)",
                    flush=True,
                )

            yield (
                recording.example_id,
                recording.reference,
                estimate,
                recording.group,
            )

    return evaluate_predictions(items(), tempo=tempo), estimates
