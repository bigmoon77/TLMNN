"""Load sequence datasets into resident RAM from NPZ or legacy NPY directories."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np


@contextmanager
def open_sequence_dataset(path: Path) -> Iterator[object]:
    """Open NPZ data or legacy NPY directories, loading arrays into RAM.

    NPY directories remain readable for backward compatibility, but memory
    mapping is disabled to avoid ongoing disk-backed training I/O.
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
