"""Shared results for the command line and local web app."""

from dataclasses import asdict, dataclass, field
from hashlib import sha256
from io import BytesIO
from typing import Any

import numpy as np

from .explain import gradients, occlusion, perturb
from .histogram import histogram
from .images import Gray, load_image
from .model import LABELS, load_model, prepare
from .plots import plot, png
from .similarity import compare_images


@dataclass
class Report:
    data: dict[str, Any] = field(default_factory=dict)
    plots: dict[str, bytes] = field(default_factory=dict)
    arrays: dict[str, Gray] = field(default_factory=dict)
    warning: str = ""

    def add_map(self, name: str, title: str, values: Gray) -> None:
        self.arrays[name] = values
        self.plots[name] = plot(title, values)

    def archive(self) -> bytes:
        buf = BytesIO()
        np.savez_compressed(buf, **self.arrays)
        return buf.getvalue()


def analyze(
    task: str,
    files: list[bytes],
    aligned: bool = False,
    seed: int = 42,
    preview: bool = False,
    method: str = "occlusion",
) -> Report:
    report = Report()
    if task in {"predict", "explain", "perturb", "experiment"}:
        model = load_model()
        image = prepare(BytesIO(files[0]))
        report.data = model.predict(image)
        if task == "explain" or (task == "experiment" and method != "none"):
            target = LABELS.index(report.data["top"])
            report.data["method"] = method
            if method == "occlusion":
                report.add_map(
                    "occlusion",
                    f"Score drop · {LABELS[target]}",
                    occlusion(model, image, target),
                )
            else:
                attribution = gradients(model, image, target, method)
                report.arrays[method] = attribution
                display = attribution.sum(axis=2)
                scale = float(np.abs(display).max())
                report.data["display_scale"] = scale
                report.plots[method] = plot(
                    f"Score attribution · {method} · relative", display / (scale or 1)
                )
                if method == "integrated":
                    change = (
                        report.data["scores"][LABELS[target]]
                        - model.scores(np.zeros_like(image[None]))[0, target]
                    )
                    report.data["completeness_residual"] = float(
                        change - attribution.sum()
                    )
                    if abs(report.data["completeness_residual"]) > 0.01:
                        raise ValueError(
                            "Integrated gradients failed the score-change check (absolute error > 0.01). Use occlusion."
                        )
        if task in {"perturb", "experiment"}:
            runs = {
                name: model.predict(sample)["scores"]
                for name, sample in perturb(image, seed)
            }
            report.data.update(
                seed=seed, input_sha256=sha256(files[0]).hexdigest(), runs=runs
            )
        report.plots["input"] = png(image.astype(np.float64))
        return report

    images = [load_image(BytesIO(data)) for data in files]
    for label, gray in zip(("A", "B"), images):
        report.data[label] = {"width": gray.shape[1], "height": gray.shape[0]}
        report.plots[label] = png(gray)
    if task == "histogram":
        stats = [histogram(gray) for gray in images]
        for label, hist in zip(("A", "B"), stats):
            report.data[label].update(asdict(hist), counts=hist.counts.tolist())
        report.plots["histogram"] = plot(
            "Intensity distribution · background included", stats
        )
    if task == "compare":
        try:
            result = compare_images(images[0], images[1], aligned=aligned)
        except ValueError as error:
            if not preview:
                raise
            report.warning = str(error)
            return report
        report.data["SSIM"] = result.score
        report.add_map("similarity", "SSIM · local index", result.similarity_map)
        report.add_map(
            "absolute", "Absolute intensity difference", result.absolute_difference
        )
        report.plots["overlay"] = png(result.difference, heat=True)
    return report
