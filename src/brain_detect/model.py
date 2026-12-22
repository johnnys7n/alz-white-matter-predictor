"""Only the explicit setup step resolves the original Hub dependency."""

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .images import Source, decode, read_bytes

Input = NDArray[np.float32]
MODEL = Path("Modeling/20230928-060331_full-model-efficientnetv2-adam.h5")
EXPORT = Path(".model/saved")
SHA = "61185336348a9598706513b4e7de25e7f76705f43ab0003e6bc51c8ba4f6ac5b"
LABELS = tuple(f"Level_{i}_Dementia" for i in range(4))
VERSION = "rgb-224-v1"


def prepare(source: Source) -> Input:
    """Match the notebook for JPEG. Extend it to opaque PNG."""
    data = read_bytes(source)
    rgb = decode(data)
    import tensorflow as tf

    pixels = (
        tf.io.decode_jpeg(data, channels=3)
        if data.startswith(b"\xff\xd8")
        else tf.constant(rgb)
    )
    return tf.image.resize(
        tf.image.convert_image_dtype(pixels, tf.float32), [224, 224]
    ).numpy()


class Predictor:
    def __init__(self, run: Any):
        self.run = run

    def scores(self, batch: Input) -> Input:
        if (
            batch.shape[1:] != (224, 224, 3)
            or batch.dtype != np.float32
            or not (0 <= batch.min() and batch.max() <= 1)
        ):
            raise ValueError("Expected a batch of normalized RGB inputs.")
        values = np.asarray(self.run(batch))
        if (
            values.shape != (len(batch), 4)
            or not np.allclose(values.sum(axis=1), 1, atol=1e-6)
            or values.min() < 0
            or values.max() > 1
        ):
            raise ValueError("Invalid classifier scores.")
        return values

    def predict(self, image: Input) -> dict[str, Any]:
        values = self.scores(image[None])[0]
        return {
            "scores": dict(zip(LABELS, values.tolist())),
            "top": LABELS[values.argmax()],
            "model": SHA,
            "preprocessing": VERSION,
        }


def setup() -> None:
    """Export only after verifying agreement on examples and synthetic inputs."""
    import tempfile

    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != SHA:
        raise ValueError("Original model checksum mismatch.")
    import tensorflow as tf
    import tensorflow_hub as hub

    original = tf.keras.models.load_model(
        MODEL, compile=False, custom_objects={"KerasLayer": hub.KerasLayer}
    )
    samples = np.stack(
        [
            np.zeros((224, 224, 3), np.float32),
            np.ones((224, 224, 3), np.float32),
            prepare("sample_data/aging.png"),
            prepare("sample_data/healthy_brain_2.png"),
        ]
    )
    expected = Predictor(lambda x: original(x, training=False)).scores(samples)
    EXPORT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=EXPORT.parent) as folder:
        target = Path(folder) / "saved"
        tf.saved_model.save(original, str(target))
        recovered = _load(target)
        for _ in range(2):
            np.testing.assert_allclose(
                recovered.scores(samples), expected, rtol=1e-5, atol=1e-6
            )
        target.rename(EXPORT)


def _load(folder: Path) -> Predictor:
    import tensorflow as tf

    saved = tf.saved_model.load(str(folder))
    return Predictor(lambda x: saved(tf.convert_to_tensor(x), training=False))


@lru_cache(maxsize=1)
def load_model() -> Predictor:
    if not EXPORT.is_dir():
        raise RuntimeError(
            "Classifier unavailable. Run brain_detect model setup from the repository root."
        )
    try:
        return _load(EXPORT)
    except Exception as error:
        raise RuntimeError(
            "Cannot load local export. Check the model environment."
        ) from error
