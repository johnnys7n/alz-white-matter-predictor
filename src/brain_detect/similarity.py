from dataclasses import dataclass

import numpy as np
from skimage.metrics import structural_similarity

from .images import Gray, validate


@dataclass(frozen=True)
class SimilarityResult:
    score: float
    similarity_map: Gray
    absolute_difference: Gray

    @property
    def difference(self) -> Gray:
        """Scale signed SSIM for display only."""
        return np.clip((1 - self.similarity_map) / 2, 0, 1)


def compare_images(
    first: Gray, second: Gray, *, aligned: bool = False
) -> SimilarityResult:
    """Compare corresponding pixels on a caller-verified shared grid."""
    validate(first)
    validate(second)
    if first.shape != second.shape:
        raise ValueError("Dimensions differ. Align the images before scoring.")
    if not aligned:
        raise ValueError("Confirm alignment and slice correspondence before scoring.")
    if min(first.shape) < 11:
        raise ValueError("SSIM needs at least 11 pixels per axis.")
    score, local = structural_similarity(
        first,
        second,
        data_range=1.0,
        gaussian_weights=True,
        win_size=11,
        sigma=1.5,
        use_sample_covariance=False,
        full=True,
    )
    return SimilarityResult(float(score), local, np.abs(first - second))
