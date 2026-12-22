"""Local research interface."""

import json
from base64 import b64encode
from pathlib import Path

from flask import Flask, Response, redirect, render_template, request

from brain_detect.images import MAX_BYTES, read_bytes
from brain_detect.report import analyze

from .notebook import snapshot

SAMPLES = Path(__file__).resolve().parents[1] / "sample_data"
TOOLS = {
    "compare": "Compare images",
    "histogram": "Intensity histogram",
    "predict": "Class scores",
    "explain": "Occlusion map",
}
FILES = {"aging": "aging.png", "brain": "healthy_brain_2.png"}


def create_app(mode: str = "production") -> Flask:
    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=MAX_BYTES,
        TESTING=mode == "testing",
        DEBUG=mode == "development",
    )
    app.jinja_env.filters["encode"] = lambda data: b64encode(data).decode()
    app.jinja_env.globals.update(tools=TOOLS, samples=FILES)

    @app.after_request
    def private(response: Response) -> Response:
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.errorhandler(413)
    def too_large(error: Exception) -> tuple[str, int]:
        return "Request exceeds 16 MiB.", 413

    @app.get("/samples/<key>")
    def sample(key: str) -> Response:
        if key not in FILES:
            return Response(status=404)
        from brain_detect.images import load_image
        from brain_detect.plots import png

        return Response(png(load_image(SAMPLES / FILES[key])), mimetype="image/png")

    @app.route("/", methods=["GET", "POST"])
    def home():
        history = snapshot()
        selected = request.form.get("sample", "aging")
        method = request.form.get("method", "none")

        def dashboard(**kwargs):
            return render_template(
                "dashboard.html",
                history=history,
                selected=selected,
                method=method,
                **kwargs,
            )

        if request.method == "GET":
            return dashboard()
        try:
            if method not in {"none", "occlusion", "gradient", "integrated"}:
                raise ValueError("Unknown attribution method.")
            upload = request.files.get("image")
            if upload:
                data = read_bytes(upload.stream)
                selected = "upload"
            elif selected in FILES:
                data = read_bytes(SAMPLES / FILES[selected])
            else:
                raise ValueError("Choose a sample or upload an image.")
            result = analyze("experiment", [data], method=method)
            payload = {"notebook": history, "inference": result.data}
            return dashboard(
                result=result,
                raw=json.dumps(payload, allow_nan=False, indent=2).encode(),
            )
        except ValueError as error:
            return dashboard(error=str(error)), 400
        except (RuntimeError, ImportError):
            return dashboard(
                error="Classifier unavailable. Run brain_detect model setup in the model environment."
            ), 503

    @app.get("/about")
    def about() -> str:
        return render_template("about.html")

    def run(task: str):
        if request.method == "GET":
            return render_template("tool.html", task=task)
        try:
            inputs = []
            for i in range(1, 3 if task in ("compare", "histogram") else 2):
                choice = request.form.get(f"sample{i}", "")
                upload = request.files.get(f"file_upload{i}")
                if i == 1 and not upload:
                    upload = request.files.get("file_upload")
                if choice in FILES and upload:
                    raise ValueError("Select a sample or upload a file for each image.")
                if choice in FILES:
                    inputs.append(read_bytes(SAMPLES / FILES[choice]))
                elif upload:
                    inputs.append(read_bytes(upload.stream))
                elif i == 1 or task == "compare":
                    raise ValueError("Select all required images.")
            report = analyze(
                task, inputs, request.form.get("aligned") == "yes", preview=True
            )
            return render_template(
                "tool.html",
                task=task,
                result=report,
                raw=json.dumps(report.data, indent=2).encode(),
            )
        except ValueError as error:
            return render_template("tool.html", task=task, error=str(error)), 400
        except (RuntimeError, ImportError):
            return render_template(
                "tool.html",
                task=task,
                error="Classifier unavailable. Run brain_detect model setup in the model environment.",
            ), 503

    for task in TOOLS:
        app.add_url_rule(
            "/" + task, task, run, defaults={"task": task}, methods=["GET", "POST"]
        )

    @app.route("/contours", methods=["GET", "POST"])
    def legacy():
        return redirect("/compare") if request.method == "GET" else run("compare")

    return app
