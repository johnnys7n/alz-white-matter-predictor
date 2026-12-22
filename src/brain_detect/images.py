"""Read 8-bit display images without changing the pixel grid."""

from io import BytesIO
from pathlib import Path
from typing import IO

import numpy as np
from numpy.typing import NDArray
from PIL import Image

Gray = NDArray[np.float64]
RGB = NDArray[np.uint8]
Source = str | Path | IO[bytes]
MAX_BYTES = 16 * 1024**2


def read_bytes(source: Source) -> bytes:
    if isinstance(source, (Path, str)):
        with open(source, "rb") as stream:
            return read_bytes(stream)
    data = source.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Image exceeds 16 MiB.")
    return data


def decode(data: bytes) -> RGB:
    """Reject silent bit-depth conversion, transparency and rotated grids."""
    try:
        with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
            if image.width * image.height > 4_000_000:
                raise ValueError("Image exceeds four million pixels.")
            if image.mode not in ("L", "RGB", "RGBA") or (
                image.format == "PNG" and data[24] != 8
            ):
                raise ValueError("Expected 8-bit grayscale or RGB.")
            if image.getexif().get(274, 1) != 1 or getattr(image, "is_animated", False):
                raise ValueError("Use a single frame in native orientation.")
            if "transparency" in image.info or (
                image.mode == "RGBA"
                and image.getchannel("A").getextrema() != (255, 255)
            ):
                raise ValueError("Remove transparency before analysis.")
            return np.asarray(image.convert("RGB"))
    except (OSError, SyntaxError, IndexError, Image.DecompressionBombError) as error:
        raise ValueError("Invalid PNG or JPEG.") from error


def load_image(source: Source) -> Gray:
    """Return display luminance scaled to [0, 1]."""
    rgb = decode(read_bytes(source))
    return np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float64) / 255


def validate(image: Gray) -> None:
    if image.ndim != 2 or not image.size or image.dtype != np.float64:
        raise ValueError("Expected a nonempty float64 grayscale image.")
    if not (0 <= image.min() and image.max() <= 1):
        raise ValueError("Expected finite intensities in [0, 1].")
