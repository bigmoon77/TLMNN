"""Load sequence datasets from compressed NPZ or memory-mappable NPY directories."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np


@contextmanager
def open_sequence_dataset(path: Path) -> Iterator[object]:
    """Open legacy NPZ data or a directory of standalone .npy arrays.

    NPY directory arrays are mapped copy-on-write so callers can slice batches
    without decompressing the entire dataset into resident NumPy buffers.
    """
    path = Path(path)
    if not path.is_dir():
        with np.load(path, allow_pickle=False) as dataset:
            yield dataset
        return

    arrays: dict[str, np.ndarray] = {}
    try:
        for array_path in sorted(path.glob("*.npy")):
            arrays[array_path.stem] = np.load(
                array_path,
                mmap_mode="c",
                allow_pickle=False,
            )
        if not arrays:
            raise ValueError(f"no .npy arrays found in dataset directory: {path}")
        yield arrays
    finally:
        for array in arrays.values():
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()
