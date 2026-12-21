"""Tes cepat. Jalankan: MODEL_DIR=model pytest -q  (butuh model di folder model/)."""
import io
import os

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app import create_app, engine

MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(__file__), "..", "model"))
HAS_MODEL = os.path.exists(os.path.join(MODEL_DIR, "manifest.json"))


def receipt(width=1080, height=2400, fmt="JPEG"):
    image = Image.new("RGB", (width, height), (246, 248, 251))
    draw = ImageDraw.Draw(image)
    for row in range(20):
        draw.text((40, row * height // 20 + 10), f"Rp {row * 12345:,}", fill=(15, 15, 25))
    buffer = io.BytesIO()
    image.save(buffer, fmt, **({"quality": 90} if fmt == "JPEG" else {}))
    return buffer.getvalue()


def test_peak_resize_matches_notebook():
    ndimage = pytest.importorskip("scipy.ndimage")
    ela = engine.error_level_analysis(engine.load_rgb(receipt(1170, 2532)))
    kernel = int(round(max(ela.shape[1] / 256, ela.shape[0] / 512))) | 1
    expected = np.asarray(Image.fromarray(ndimage.maximum_filter(ela, size=(kernel, kernel, 1)))
                          .resize((256, 512), Image.NEAREST))
    assert np.array_equal(engine.resize_preserving_peaks(ela), expected)


@pytest.fixture()
def client():
    os.environ["MODEL_DIR"] = MODEL_DIR
    return create_app().test_client()


def test_pages(client):
    assert client.get("/").status_code == 200
    assert client.get("/cara-kerja").status_code == 200


def test_rejects_non_image(client):
    res = client.post("/api/predict", data={"file": (io.BytesIO(b"bukan gambar"), "x.jpg")})
    assert res.status_code in (400, 503)


@pytest.mark.skipif(not HAS_MODEL, reason="model belum dipasang")
@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_predict(client, fmt):
    res = client.post("/api/predict", data={"file": (io.BytesIO(receipt(fmt=fmt)), f"struk.{fmt.lower()}")})
    assert res.status_code == 200, res.json
    body = res.json
    assert body["label"] in {"ASLI", "PALSU"}
    assert 0 <= body["confidence"] <= 1
    assert body["views"]["gradcam"].startswith("data:image/jpeg;base64,")
