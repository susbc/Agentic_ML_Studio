"""Shared access to datasets uploaded through the training API."""

from typing import Any

import pandas as pd

from backend.runtime_state import RuntimeStateStore


DATASET_NAMESPACE = "training_datasets"
DATASET_BLOB_NAMESPACE = "training_dataset_frames"


def load_training_dataset(
    store: RuntimeStateStore,
    dataset_id: str,
) -> tuple[dict[str, Any], pd.DataFrame] | None:
    """Load an uploaded dataset after its metadata has been published."""
    metadata = store.get(DATASET_NAMESPACE, dataset_id)
    if metadata is None:
        return None
    return metadata, store.load_blob(DATASET_BLOB_NAMESPACE, dataset_id)
