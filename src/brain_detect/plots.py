"""In-memory plots with fixed scales for comparable maps."""

from io import BytesIO
from threading import Lock

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from PIL import Image

from .histogram import Histogram
from .images import Gray

_lock = Lock()


def png(image: Gray, heat: bool = False) -> bytes:
    pixels = (
        colormaps["inferno"](image, bytes=True)
        if heat
        else np.rint(image * 255).astype(np.uint8)
    )
    out = BytesIO()
    Image.fromarray(pixels).save(out, format="PNG")
    return out.getvalue()


def plot(title: str, values: Gray | list[Histogram]) -> bytes:
    with _lock:
        figure = Figure(figsize=(7, 4), layout="constrained")
        ax = figure.subplots()
        ax.set_title(title)
        if isinstance(values, list):
            for label, hist in zip(("A", "B"), values):
                ax.plot(hist.frequencies, label=label)
            ax.set(xlabel="Display intensity", ylabel="Pixel fraction", xlim=(0, 255))
            ax.legend()
        else:
            signed = title.startswith(("SSIM", "Score"))
            image = ax.imshow(
                values,
                vmin=-1 if signed else 0,
                vmax=1,
                cmap="coolwarm" if signed else "inferno",
                interpolation="nearest",
            )
            figure.colorbar(image, ax=ax)
            ax.axis("off")
        out = BytesIO()
        figure.savefig(out, format="png")
        return out.getvalue()
