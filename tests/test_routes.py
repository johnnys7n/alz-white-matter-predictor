import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from test_analysis import encode

from app import create_app
from brain_detect import model
from brain_detect.cli import main


def test_pages(monkeypatch, tmp_path):
    client = create_app("testing").test_client()
    for url in ("/", "/compare", "/histogram", "/predict", "/explain", "/about"):
        assert client.get(url).status_code == 200
    assert client.get("/contours").status_code == 302
    assert client.get("/contours_show_image").status_code == 404
    assert client.post("/compare").status_code == 400
    assert (
        client.post(
            "/histogram", data={"file_upload": (encode("RGBA"), "a.png")}
        ).status_code
        == 400
    )
    samples = {"sample1": "aging", "sample2": "brain", "aligned": "yes"}
    assert b"Preview only" in client.post("/compare", data=samples).data
    samples["sample2"] = "aging"
    response = client.post("/contours", data=samples)
    assert b"SSIM 1.00000" in response.data and b"maps.npz" in response.data
    assert response.headers["Cache-Control"] == "no-store"
    monkeypatch.setattr(model, "EXPORT", tmp_path / "absent")
    model.load_model.cache_clear()
    assert client.post("/predict", data=samples).status_code == 503
    assert (
        client.post(
            "/histogram",
            data=bytes(17 * 1024**2),
            content_type="application/x-www-form-urlencoded",
        ).status_code
        == 413
    )


def test_isolation():
    app = create_app("testing")

    def send(value):
        with app.test_client() as client:
            response = client.post(
                "/histogram", data={"file_upload": (encode(value=value), "private.png")}
            )
            assert b"private.png" not in response.data
            assert f"MEAN {value}.00".encode() in response.data

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(send, [30, 120]))


def test_cli(tmp_path, monkeypatch):
    image = "sample_data/aging.png"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "brain_detect",
            "compare",
            image,
            image,
            "--aligned",
            "--output",
            str(tmp_path),
        ],
    )
    main()
    assert (tmp_path / "maps.npz").exists()
    monkeypatch.setattr(sys, "argv", ["brain_detect", "compare", image, image])
    with pytest.raises(SystemExit):
        main()


def test_cli_failure(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["brain_detect", "inspect", "missing.png"])
    with pytest.raises(SystemExit):
        main()


def test_cli_histogram(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "brain_detect",
            "histogram",
            "sample_data/aging.png",
            "--second",
            "sample_data/healthy_brain_2.png",
        ],
    )
    main()
    assert '"B"' in capsys.readouterr().out


def test_compatibility():
    from brain_detect.report import analyze

    data = encode().getvalue()
    with pytest.raises(ValueError, match="alignment"):
        analyze("compare", [data, data])
