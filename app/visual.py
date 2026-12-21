"""Gambar untuk ditampilkan di web: pratinjau, ELA yang diperterang, dan overlay Grad-CAM."""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

PREVIEW_HEIGHT = 960      # tinggi gambar yang dikirim ke browser (cukup tajam, ringan)
DISPLAY_GAIN = 4          # penguat ELA khusus tampilan (model tetap memakai ELA asli)


def _turbo(values: np.ndarray) -> np.ndarray:
    """Colormap Turbo (pendekatan polinomial Google), input 0..1 -> RGB uint8."""
    x = np.clip(values, 0, 1)[..., None]
    coeffs = np.array([
        [0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943],
        [0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604],
        [0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973],
    ])
    powers = np.concatenate([x ** i for i in range(6)], axis=-1)
    return (np.clip(powers @ coeffs.T, 0, 1) * 255).astype(np.uint8)


def to_data_url(image: Image.Image, quality: int = 85) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def preview(image: Image.Image) -> Image.Image:
    scale = min(1.0, PREVIEW_HEIGHT / image.height)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.LANCZOS) if scale < 1 else image.copy()


def ela_view(ela_input: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """ELA yang benar-benar dilihat model (512 x 256), diperterang dan diperbesar tanpa blur."""
    bright = np.clip(ela_input.astype(np.int16) * DISPLAY_GAIN, 0, 255).astype(np.uint8)
    return Image.fromarray(bright).resize(size, Image.NEAREST)


def gradcam_overlay(base: Image.Image, cam: np.ndarray, strength: float = 0.8) -> tuple[Image.Image, bool]:
    """Tumpuk heatmap di atas pratinjau. Kembalikan (gambar, ada_aktivasi).

    Peta dinormalkan ke maksimumnya seperti di notebook, lalu diberi gamma 0,5 khusus tampilan
    supaya area yang aktivasinya sedang tetap kelihatan (urutan panas-dingin tidak berubah).
    """
    peak = float(cam.max()) if cam is not None else 0.0
    if peak <= 0:
        return base.copy(), False
    heat = Image.fromarray((cam / peak * 255).astype(np.uint8)).resize(base.size, Image.BILINEAR)
    heat = np.sqrt(np.asarray(heat, np.float32) / 255.0)
    colours = _turbo(heat).astype(np.float32)
    alpha = (strength * heat)[..., None]
    mixed = np.asarray(base, np.float32) * (1 - alpha) + colours * alpha
    return Image.fromarray(mixed.astype(np.uint8)), True


def thumbnail(image: Image.Image, height: int = 120) -> str:
    scale = height / image.height
    small = image.resize((max(1, round(image.width * scale)), height), Image.LANCZOS)
    return to_data_url(small, quality=70)
