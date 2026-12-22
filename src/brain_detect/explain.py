"""Controlled changes in model input space."""

from collections.abc import Iterator

import numpy as np
from scipy.ndimage import rotate

from .images import Gray
from .model import LABELS, Input, Predictor


def occlusion(
    model: Predictor,
    image: Input,
    target: int | None = None,
    patch: int = 32,
    stride: int = 16,
    baseline: float = 0.0,
    batch_size: int = 16,
) -> Gray:
    """Average signed score drops across all patches covering each pixel."""
    if not 1 <= stride <= patch <= 224 or not 0 <= baseline <= 1 or batch_size < 1:
        raise ValueError("Invalid occlusion settings.")
    scores = model.scores(image[None])[0]
    if target is None:
        target = int(scores.argmax())
    if target not in range(len(LABELS)):
        raise ValueError("Unknown target.")
    last = 224 - patch
    starts = [*range(0, last, stride), last]
    windows = [
        (slice(i, i + patch), slice(j, j + patch)) for i in starts for j in starts
    ]
    total = np.zeros(image.shape[:2])
    counts = np.zeros_like(total)
    for offset in range(0, len(windows), batch_size):
        group = windows[offset : offset + batch_size]
        batch = np.repeat(image[None], len(group), axis=0)
        for sample, window in zip(batch, group):
            sample[window] = baseline
        for window, value in zip(group, model.scores(batch)[:, target]):
            total[window] += scores[target] - value
            counts[window] += 1
    return total / counts


def perturb(image: Input, seed: int) -> Iterator[tuple[str, Input]]:
    """Keep values on the original [0, 1] scale after each change."""
    yield "original", image
    yield "repeat", image
    for sign in (-1, 1):
        yield f"brightness {sign * 0.1:+.1f}", np.clip(image + sign * 0.1, 0, 1)
        factor = 1 + sign * 0.2
        yield f"contrast {factor:.1f}", np.clip(0.5 + (image - 0.5) * factor, 0, 1)
        yield (
            f"rotation {sign * 5} degrees",
            rotate(image, sign * 5, axes=(0, 1), reshape=False, order=1),
        )
    noise = np.random.default_rng(seed).normal(0, 0.03, image.shape[:2])
    yield "noise sd 0.03", np.clip(image + noise[:, :, None], 0, 1).astype(np.float32)


def gradients(model: Predictor, image: Input, target: int, method: str) -> Gray:
    """Return signed RGB derivatives or midpoint integrated gradients from black."""
    import tensorflow as tf

    if method not in ("gradient", "integrated") or target not in range(4):
        raise ValueError("Unsupported attribution method or target.")
    # Sample more densely near black, where the score changes rapidly.
    # With alpha = t**3 the integration weight is d(alpha)/dt = 3*t**2.
    steps = 256 if method == "integrated" else 1
    total = np.zeros(image.shape)
    for i in range(steps):
        t = (i + 0.5) / steps
        alpha = t**3 if steps > 1 else 1.0
        x = tf.constant(image[None] * alpha)
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x)
            value = model.run(x)[0, target]
        derivative = tape.gradient(value, x)
        if derivative is None or not np.isfinite(derivative.numpy()).all():
            raise ValueError("Input gradient unavailable.")
        total += derivative.numpy()[0] * (3 * t * t if steps > 1 else 1.0)
    return total * image / steps if steps > 1 else total
