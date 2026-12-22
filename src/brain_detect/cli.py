"""Run from the repository root for model commands."""

import argparse
import json
from pathlib import Path

import numpy as np

from .images import read_bytes
from .model import EXPORT, load_model, setup
from .report import analyze


def main() -> None:
    parser = argparse.ArgumentParser(prog="brain_detect")
    commands = parser.add_subparsers(dest="task", required=True)
    commands.add_parser("model").add_argument("action", choices=["check", "setup"])
    for task in ("inspect", "compare", "histogram", "predict", "explain", "perturb"):
        cmd = commands.add_parser(task)
        cmd.add_argument("image", type=Path)
        if task == "compare":
            cmd.add_argument("second", type=Path)
            cmd.add_argument("--aligned", action="store_true", required=True)
        if task == "histogram":
            cmd.add_argument("--second", type=Path)
        if task == "explain":
            cmd.add_argument(
                "--method",
                choices=["occlusion", "gradient", "integrated"],
                default="occlusion",
            )
        if task == "perturb":
            cmd.add_argument("--seed", type=int, default=42)
        cmd.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.task == "model":
            if args.action == "setup" and not EXPORT.exists():
                setup()
            load_model().predict(np.zeros((224, 224, 3), np.float32))
            print("Classifier available")
            return
        files = [read_bytes(args.image)]
        if getattr(args, "second", None):
            files.append(read_bytes(args.second))
        result = analyze(
            args.task,
            files,
            getattr(args, "aligned", False),
            getattr(args, "seed", 42),
            method=getattr(args, "method", "occlusion"),
        )
        data = json.dumps(result.data, indent=2, allow_nan=False)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "results.json").write_text(data + "\n")
            for name, content in result.plots.items():
                (args.output / f"{name}.png").write_bytes(content)
            if result.arrays:
                (args.output / "maps.npz").write_bytes(result.archive())
        print(data)
    except (
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        ImportError,
        AssertionError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
