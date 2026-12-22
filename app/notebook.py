"""Read only numeric outputs from the reviewed notebook, without executing cells."""

import ast
import json
import re
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from brain_detect.model import LABELS, MODEL

SOURCE = Path(__file__).resolve().parents[1] / "alz_mri_analysis.ipynb"
DIGEST = "d8fe00db7e4e2ce56aa54012e36101e77f805ee70c3e0bfd2fea1e3299d29b25"


@lru_cache(maxsize=1)
def snapshot():
    try:
        raw = SOURCE.read_bytes()
    except OSError:
        return None
    # Cell positions and output formats belong to this notebook revision.
    if sha256(raw).hexdigest() != DIGEST:
        return None
    cells = json.loads(raw)["cells"]

    def output(index):
        return "".join(
            "".join(item.get("text", item.get("data", {}).get("text/plain", [])))
            for item in cells[index]["outputs"]
        )

    def history(index):
        rows = []
        for epoch, line in re.findall(r"Epoch (\d+)/\d+\n([^\n]+)", output(index)):
            values = {
                key: float(value) for key, value in re.findall(r"(\w+): ([\d.]+)", line)
            }
            rows.append({"epoch": int(epoch), **values})
        return rows

    if MODEL.name not in output(112):
        return None
    train, _, validation, _ = ast.literal_eval(output(32))
    scores = [
        list(map(float, line.split()[1:])) for line in output(127).splitlines()[1:]
    ]
    _, labels = ast.literal_eval(output(116))
    return {
        "notebook": SOURCE.name,
        "sha256": DIGEST,
        "checkpoint": MODEL.name,
        "classes": LABELS,
        "full": history(111),
        "preliminary": history(68),
        "training_size": ast.literal_eval(output(99))[0],
        "preliminary_train": train,
        "preliminary_validation": validation,
        "evaluation": ast.literal_eval(output(96).splitlines()[-1])[1],
        "test_size": ast.literal_eval(output(124))[0],
        "test_accuracy": None,
        "preview": scores,
        "preview_labels": labels,
        "cells": {
            "full": 111,
            "preliminary": 68,
            "evaluation": 96,
            "preview": 127,
            "preview_labels": 116,
        },
    }
