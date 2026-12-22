import base64
import json
import re

import pytest

from app import create_app, notebook
from brain_detect.model import EXPORT


def test_history():
    client = create_app("testing").test_client()
    page = client.get("/").text
    assert "Training history" in page
    data = json.loads(page.split('id="history">')[1].split("</script>")[0])
    assert len(data["full"]) == 37 and data["full"][-1]["accuracy"] == 0.8441
    assert data["preliminary"][-1]["val_accuracy"] == 0.4
    assert data["evaluation"] == pytest.approx(0.6)
    assert len(data["preview"]) == 10 and data["test_size"] == 311
    assert all(sum(row) == pytest.approx(1, abs=0.000003) for row in data["preview"])
    assert data["test_accuracy"] is None
    assert client.get("/samples/aging").mimetype == "image/png"
    assert client.get("/samples/missing").status_code == 404
    assert client.post("/", data={"method": "bad"}).status_code == 400


def test_unreviewed_notebook(tmp_path, monkeypatch):
    path = tmp_path / "new.ipynb"
    path.write_text("{}")
    monkeypatch.setattr(notebook, "SOURCE", path)
    notebook.snapshot.cache_clear()
    try:
        assert (
            b"History unavailable" in create_app("testing").test_client().get("/").data
        )
    finally:
        notebook.snapshot.cache_clear()


def test_combined_report():
    pytest.importorskip("tensorflow")
    if not EXPORT.exists():
        pytest.skip("Requires recovered model")
    page = (
        create_app("testing")
        .test_client()
        .post("/", data={"sample": "aging", "method": "gradient"})
    )
    assert page.status_code == 200
    match = re.search(
        r'download="experiment.json" href="data:application/json;base64,([^"]+)',
        page.text,
    )
    report = json.loads(base64.b64decode(match[1]))
    assert report["notebook"]["classes"] == list(report["inference"]["scores"])
    assert len(report["inference"]["runs"]) == 9
    assert "Live input" in page.text and "maps.npz" in page.text
