import numpy as np
import pytest

from brain_detect import model
from brain_detect.explain import gradients, occlusion, perturb


def test_scores():
    x = np.ones((224, 224, 3), np.float32)
    for bad in ([[0, 0, 0, 0]], [[np.nan] * 4], [[1]], [[2, -1, 0, 0]]):
        with pytest.raises(ValueError):
            model.Predictor(lambda batch, value=bad: value).predict(x)
    with pytest.raises(ValueError):
        model.Predictor(None).predict(x * 2)


def test_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(model, "EXPORT", tmp_path / "missing")
    model.load_model.cache_clear()
    with pytest.raises(RuntimeError):
        model.load_model()


def test_occlusion():
    def score(batch):
        means = batch.mean(axis=(1, 2, 3))
        return np.stack([means, 1 - means, means * 0, means * 0], axis=1)

    predictor = model.Predictor(score)
    x = np.ones((224, 224, 3), np.float32)
    assert predictor.predict(x)["top"] == model.LABELS[0]
    for target, sign in [(0, 1), (1, -1)]:
        np.testing.assert_allclose(
            occlusion(predictor, x, target, 40, 31), sign * (40 / 224) ** 2, atol=1e-7
        )
    with pytest.raises(ValueError):
        occlusion(predictor, x, stride=33)
    with pytest.raises(ValueError):
        occlusion(predictor, x, target=-1)
    assert np.all(x == 1)
    for (_, a), (_, b) in zip(perturb(x, 5), perturb(x, 5)):
        assert a.min() >= 0 and a.max() <= 1
        np.testing.assert_array_equal(a, b)


def test_gradients():
    tf = pytest.importorskip("tensorflow")
    x = np.ones((224, 224, 3), np.float32)
    predictor = model.Predictor(lambda x: tf.reduce_mean(x * x, axis=(1, 2)))
    assert gradients(predictor, x, 0, "integrated").sum() == pytest.approx(1, abs=3e-5)
    assert gradients(predictor, x, 0, "gradient").sum() == pytest.approx(2)


def test_offline():
    tf = pytest.importorskip("tensorflow")
    if not model.EXPORT.exists():
        pytest.skip("Run model setup first")
    classifier = model.load_model()
    for name in ["aging", "healthy_brain_2"]:
        image = model.prepare(f"sample_data/{name}.png")
        assert image.shape == (224, 224, 3) and image.dtype == np.float32
        assert classifier.predict(image) == classifier.predict(image)
        assert np.any(gradients(classifier, image, 0, "gradient"))
    from io import BytesIO

    data = tf.io.encode_jpeg(
        tf.constant(np.arange(30 * 40 * 3).reshape(30, 40, 3), dtype=tf.uint8)
    ).numpy()
    decoded = tf.io.decode_jpeg(data, channels=3)
    expected = tf.image.resize(
        tf.image.convert_image_dtype(decoded, tf.float32), [224, 224]
    )
    np.testing.assert_array_equal(model.prepare(BytesIO(data)), expected.numpy())


def test_model_reports():
    pytest.importorskip("tensorflow")
    if not model.EXPORT.exists():
        pytest.skip("Run model setup first")
    from pathlib import Path

    from app import create_app
    from brain_detect.report import analyze

    files = [Path("sample_data/aging.png").read_bytes()]
    result = analyze("perturb", files)
    assert result.data["runs"]["original"] == result.data["runs"]["repeat"]
    assert analyze("explain", files, method="gradient").arrays["gradient"].shape == (
        224,
        224,
        3,
    )
    client = create_app("testing").test_client()
    assert b"Softmax scores" in client.post("/predict", data={"sample1": "brain"}).data
    assert b"occlusion.png" in client.post("/explain", data={"sample1": "aging"}).data


def test_recovery(tmp_path, monkeypatch):
    import os

    if os.environ.get("MRI_TEST_SETUP") != "1":
        pytest.skip("Opt in to resolving the original Hub model")
    monkeypatch.setattr(model, "EXPORT", tmp_path / "saved")
    model.setup()
    assert model.EXPORT.is_dir()


def test_checksum(tmp_path, monkeypatch):
    file = tmp_path / "bad.h5"
    file.write_bytes(b"invalid")
    monkeypatch.setattr(model, "MODEL", file)
    with pytest.raises(ValueError, match="checksum"):
        model.setup()


def test_broken_export(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "EXPORT", tmp_path)
    model.load_model.cache_clear()
    with pytest.raises(RuntimeError, match="local export"):
        model.load_model()
