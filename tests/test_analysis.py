from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from brain_detect.histogram import histogram
from brain_detect.images import load_image, read_bytes, validate
from brain_detect.similarity import compare_images


def encode(mode="L", value=0, size=(16, 16), fmt="PNG"):
    data = BytesIO()
    Image.new(mode, size, value).save(data, fmt)
    data.seek(0)
    return data


def test_images():
    for mode in ("RGB", "L"):
        assert load_image(encode(mode, fmt="JPEG")).shape == (16, 16)
    assert load_image("sample_data/aging.png").shape == (242, 201)
    for data in (
        BytesIO(b"bad"),
        encode("RGBA"),
        encode("I;16"),
        encode(size=(2001, 2000)),
    ):
        with pytest.raises(ValueError):
            load_image(data)
    with pytest.raises(ValueError):
        read_bytes(BytesIO(bytes(17 * 1024**2)))
    for image in (
        np.ones((0, 2)),
        np.ones((2, 2, 2)),
        np.array([[np.nan]]),
        np.array([[-0.1]]),
    ):
        with pytest.raises(ValueError):
            validate(image)


def test_histogram():
    image = np.array([[0.0, 0.0], [1.0, 1.0]])
    stats = histogram(image)
    assert stats.mean == stats.median == stats.std == 127.5 and stats.iqr == 255
    assert stats.frequencies.sum() == 1
    assert histogram(image, image == 1).counts[-1] == 2
    for mask in (image, np.ones(1, bool), image < 0):
        with pytest.raises(ValueError):
            histogram(image, mask)


def test_similarity():
    x = np.indices((32, 32)).sum(axis=0) % 2.0
    assert compare_images(x, x, aligned=True).score == pytest.approx(1)
    result = compare_images(x, 1 - x, aligned=True)
    assert result.score < -0.99 and result.difference.min() > 0.98
    assert compare_images(1 - x, x, aligned=True).score == pytest.approx(result.score)
    with pytest.raises(ValueError):
        compare_images(x, x)
    for a, b in ((x, x[:-1]), (x[:10], x[:10])):
        with pytest.raises(ValueError):
            compare_images(a, b, aligned=True)


def test_gaussian_window():
    a, b = np.random.default_rng(7).random((2, 11, 11))
    x, y = np.mgrid[-5:6, -5:6]
    w = np.exp(-(x * x + y * y) / (2 * 1.5**2))
    w /= w.sum()
    ma, mb = (a * w).sum(), (b * w).sum()
    va, vb = ((a - ma) ** 2 * w).sum(), ((b - mb) ** 2 * w).sum()
    cov = ((a - ma) * (b - mb) * w).sum()
    expected = (
        (2 * ma * mb + 0.01**2)
        * (2 * cov + 0.03**2)
        / ((ma**2 + mb**2 + 0.01**2) * (va + vb + 0.03**2))
    )
    assert compare_images(a, b, aligned=True).score == pytest.approx(expected)
