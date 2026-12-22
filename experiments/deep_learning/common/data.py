"""Dataset loading and synthesizer construction shared by experiments."""

import hashlib
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from pathlib import Path

from torch import Tensor
from torch.utils.data import Dataset

from experiments.common.synthesis import (
    SynthesizerFactory,
    resolve_soundfont_path,
)
from scribr.data import MelodyDataset
from scribr.data.sampling import reservoir_sample
from scribr.deep_learning.common import (
    FeatureExtractor,
    SynthesizedMelodyDataset,
)
from scribr.representation import MelodyExample
from scribr.synthesis import Instrument, Synthesizer

from .spec import DataSpec, TrainingConfig


def load_examples(
    spec: DataSpec,
    *,
    root: str | Path | None = None,
) -> list[MelodyExample]:
    """Draw `spec.max_examples` records from a split without replacement.

    By default, the draw covers the whole split. When `spec.max_shards`
    is set, `spec.seed` first selects a bounded random shard subset and
    the draw covers only those shards. The same split, size, shard bound,
    and seed select the same records. The stream is held in memory only
    up to `spec.max_examples` decoded examples.

    Raises:
        ValueError: If the split or selected shard subset contains fewer
            than `spec.max_examples` records.
    """
    dataset = MelodyDataset(
        split=spec.split,
        root=root,
        max_shards=spec.max_shards,
        seed=spec.seed,
        shuffle=False,
    )

    return reservoir_sample(dataset, spec.max_examples, seed=spec.seed)


class RoundRobinMelodyDataset(Dataset):
    """Synthesize each example with the next instrument in a cycle.

    Assignment uses the example index, so each run sees the configured
    instruments in the same order. Each instrument gets one
    `SynthesizedMelodyDataset`, whose synthesizer is built on first use
    in the `DataLoader` worker that needs it.

    Args:
        examples: Decoded melodies to synthesize.
        synthesizer_factory: Callable returning a `Synthesizer` for one
            `Instrument`.
        features: Feature extractor applied to the synthesized audio.
        instruments: Instruments assigned round-robin to the examples.
        cache: Reuse each example's synthesized features and target on
            later accesses. Persistent `DataLoader` workers retain their
            own caches across epochs.

    Raises:
        ValueError: If `instruments` is empty.
    """

    def __init__(
        self,
        examples: Sequence[MelodyExample],
        synthesizer_factory: Callable[[Instrument], Synthesizer],
        features: FeatureExtractor,
        instruments: Sequence[Instrument],
        cache: bool = False,
    ) -> None:
        if not instruments:
            raise ValueError("at least one training instrument is required")

        self.examples = tuple(examples)
        self.synthesizer_factory = synthesizer_factory
        self.features = features
        self.instruments = tuple(instruments)
        self.cache = cache
        self._datasets: dict[Instrument, SynthesizedMelodyDataset] = {}
        self._cache: dict[int, tuple[Tensor, Tensor]] = {}

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        if self.cache and index in self._cache:
            return self._cache[index]

        instrument = self.instruments[index % len(self.instruments)]
        item = self._dataset(instrument)[index]

        if self.cache:
            self._cache[index] = item

        return item

    def _dataset(self, instrument: Instrument) -> SynthesizedMelodyDataset:
        dataset = self._datasets.get(instrument)

        if dataset is None:
            dataset = SynthesizedMelodyDataset(
                self.examples,
                partial(self.synthesizer_factory, instrument),
                self.features,
            )
            self._datasets[instrument] = dataset

        return dataset


def subset_fingerprint(examples: Iterable[MelodyExample]) -> str:
    """Return a SHA-256 digest of the pitch sequences in a subset."""
    digest = hashlib.sha256()

    for example in examples:
        # Dataset tokens are 21-129, so each one fits in one byte.
        digest.update(bytes(example.pitch_sequence))

    return digest.hexdigest()


def default_synthesizer_factory(
    config: TrainingConfig,
    soundfont_path: str | Path | None,
) -> SynthesizerFactory:
    """Build the factory, resolving the SoundFont from the
    environment."""
    return SynthesizerFactory(
        soundfont_path=resolve_soundfont_path(soundfont_path),
        synthesis=config.synthesis,
    )
