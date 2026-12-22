from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .images import Gray, validate


@dataclass(frozen=True)
class Histogram:
    counts: NDArray[np.int64]
    mean: float
    median: float
    std: float
    iqr: float

    @property
    def frequencies(self) -> Gray:
        return self.counts / self.counts.sum()


def histogram(image: Gray, mask: NDArray[np.bool_] | None = None) -> Histogram:
    """Measure 8-bit display intensities, including background unless masked."""
    validate(image)
    if mask is not None and (
        mask.dtype != bool or mask.shape != image.shape or not mask.any()
    ):
        raise ValueError("Expected a matching nonempty boolean mask.")
    values = np.rint(255 * (image.ravel() if mask is None else image[mask])).astype(
        np.uint8
    )
    low, median, high = np.percentile(values, [25, 50, 75])
    return Histogram(
        np.bincount(values, minlength=256),
        float(values.mean()),
        float(median),
        float(values.std()),
        float(high - low),
    )
