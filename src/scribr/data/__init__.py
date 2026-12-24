"""TFRecord dataset access for Scribr."""

from .attributes import ATTRIBUTE_METADATA, AttributeMetadata
from .dataset import (
    DATA_ROOT_ENV_VAR,
    SPLITS,
    MelodyDataset,
    default_data_root,
)
from .example import (
    ATTRIBUTE_NAMES,
    CONTEXT_DESCRIPTION,
    PITCH_SEQUENCE_KEY,
    SEQUENCE_DESCRIPTION,
    melody_example_from_features,
)
from .manifest import (
    DATASET_NAME,
    EXPECTED_TEST_RECORD_COUNT,
    FOUR_BAR_BEATS,
    MANIFEST_SCHEMA_VERSION,
    SPLIT_NAME,
    DatasetManifest,
    DatasetManifestExample,
    ManifestValidationError,
    ManifestValidationIssue,
    build_test_split_manifest,
)

__all__ = [
    "ATTRIBUTE_METADATA",
    "ATTRIBUTE_NAMES",
    "CONTEXT_DESCRIPTION",
    "DATASET_NAME",
    "DATA_ROOT_ENV_VAR",
    "EXPECTED_TEST_RECORD_COUNT",
    "FOUR_BAR_BEATS",
    "MANIFEST_SCHEMA_VERSION",
    "PITCH_SEQUENCE_KEY",
    "SEQUENCE_DESCRIPTION",
    "SPLITS",
    "SPLIT_NAME",
    "AttributeMetadata",
    "DatasetManifest",
    "DatasetManifestExample",
    "ManifestValidationError",
    "ManifestValidationIssue",
    "MelodyDataset",
    "build_test_split_manifest",
    "default_data_root",
    "melody_example_from_features",
]
