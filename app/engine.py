"""Inti sistem: ELA peak-preserving, CNN (numpy murni), dan Grad-CAM.

Preprocessing di sini sama persis dengan notebook penelitian (blok 5.1):
  - error_level_analysis : simpan ulang JPEG q=75 di memori, |I - J(I)| x 3, clip 0..255
  - resize_preserving_peaks : max filter k x k (k ganjil) lalu nearest-neighbour ke 256 x 512
CNN dijalankan dengan numpy dari bobot yang diekspor notebook `ekspor_model_web.ipynb`
(BatchNorm sudah dilebur ke konvolusi), jadi server tidak butuh TensorFlow.
"""
from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

INPUT_WIDTH, INPUT_HEIGHT = 256, 512

# Batas aman ukuran gambar (anti decompression bomb); screenshot HP jauh di bawah ini.
Image.MAX_IMAGE_PIXELS = 40_000_000


# ---------------------------------------------------------------- preprocessing
def load_rgb(data: bytes) -> Image.Image:
    """Buka gambar dari bytes upload. Sama dengan notebook: Image.open(...).convert('RGB')."""
    image = Image.open(io.BytesIO(data))
    image.load()
    return image.convert("RGB")


def error_level_analysis(image: Image.Image, quality: int = 75, gain: float = 3) -> np.ndarray:
    """ELA identik notebook: residual |I - JPEG_q(I)| dikali gain, dipotong ke 0..255 (uint8)."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    resaved = Image.open(buffer).convert("RGB")
    residual = np.abs(np.asarray(image, np.int16) - np.asarray(resaved, np.int16))
    return np.clip(residual * gain, 0, 255).astype(np.uint8)


def _max_filter_axis(array: np.ndarray, kernel: int, axis: int) -> np.ndarray:
    """Max filter 1D di satu sumbu. Setara scipy.ndimage.maximum_filter (mode reflect) untuk filter max."""
    radius = kernel // 2
    pad = [(0, 0)] * array.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(array, pad, mode="edge")
    out = array.copy()
    length = array.shape[axis]
    for offset in range(kernel):
        window = np.take(padded, np.arange(offset, offset + length), axis=axis)
        np.maximum(out, window, out=out)
    return out


def resize_preserving_peaks(array: np.ndarray) -> np.ndarray:
    """Peak-preserving downsampling identik notebook: kernel = round(max(W/256, H/512)) | 1."""
    kernel = int(round(max(array.shape[1] / INPUT_WIDTH, array.shape[0] / INPUT_HEIGHT))) | 1
    if kernel > 1:  # max filter 2D = dua max filter 1D berurutan (separable)
        array = _max_filter_axis(_max_filter_axis(array, kernel, 0), kernel, 1)
    return np.asarray(Image.fromarray(array).resize((INPUT_WIDTH, INPUT_HEIGHT), Image.NEAREST))


# ---------------------------------------------------------------- CNN (numpy)
_ACTIVATIONS = {
    "linear": lambda x: x,
    "relu": lambda x: np.maximum(x, 0, out=x),
    "tanh": np.tanh,
    "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
}


def _conv3x3_same(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Konvolusi 'same' stride 1 sebagai jumlah matmul dari tiap posisi kernel (hemat RAM)."""
    kh, kw, cin, cout = kernel.shape
    h, w, _ = x.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(x, ((ph, kh - 1 - ph), (pw, kw - 1 - pw), (0, 0)))
    out = np.zeros((h * w, cout), np.float32)
    for dy in range(kh):
        for dx in range(kw):
            patch = padded[dy:dy + h, dx:dx + w].reshape(h * w, cin)
            out += patch @ kernel[dy, dx]
    return out.reshape(h, w, cout)


def _maxpool(x: np.ndarray, size: int) -> np.ndarray:
    h, w, c = x.shape
    h2, w2 = h // size, w // size
    return x[:h2 * size, :w2 * size].reshape(h2, size, w2, size, c).max(axis=(1, 3))


@dataclass
class CNN:
    """Satu model hasil ekspor: daftar operasi + bobot (BN sudah dilebur)."""
    name: str
    threshold: float
    ops: list
    weights: dict
    head_parts: list          # urutan Concatenate, mis. ["gap", "gmp"]
    head_activation: str      # "softmax" (2 unit) atau "sigmoid" (1 unit)
    tampered_index: int = 1

    @classmethod
    def load(cls, folder: str, entry: dict, tampered_index: int) -> "CNN":
        spec = json.load(open(os.path.join(folder, entry["spec"]), encoding="utf8"))
        with np.load(os.path.join(folder, entry["weights"])) as data:
            weights = {key: data[key].astype(np.float32) for key in data.files}
        return cls(entry["name"], float(entry["threshold"]), spec["ops"], weights,
                   spec["head_parts"], spec["head_activation"], tampered_index)

    def features(self, ela: np.ndarray, keep_last_conv: bool = False):
        """Jalankan backbone sampai feature map terakhir (input ke GAP/GMP).

        keep_last_conv=True juga mengembalikan aktivasi konvolusi terakhir (sebelum max pooling
        terakhir), yaitu layer yang dipakai Grad-CAM di notebook penelitian.
        """
        x = ela.astype(np.float32)
        last_pool = max(i for i, op in enumerate(self.ops) if op["op"] == "maxpool")
        last_conv = None
        for index, op in enumerate(self.ops):
            if index == last_pool:
                last_conv = x
            kind = op["op"]
            if kind == "rescale":
                x = x * np.float32(op["scale"]) + np.float32(op["offset"])
            elif kind == "conv":
                x = _conv3x3_same(x, self.weights[op["kernel"]])
                x *= self.weights[op["scale"]]
                x += self.weights[op["shift"]]
                x = _ACTIVATIONS[op["activation"]](x)
            elif kind == "affine":  # BatchNorm yang tidak bisa dilebur (mis. setelah aktivasi)
                x = x * self.weights[op["scale"]] + self.weights[op["shift"]]
            elif kind == "activation":
                x = _ACTIVATIONS[op["activation"]](x)
            elif kind == "maxpool":
                x = _maxpool(x, int(op["size"]))
            else:
                raise ValueError(f"Operasi tidak dikenal: {kind}")
        return (x, last_conv) if keep_last_conv else x

    def _pooled(self, fmap: np.ndarray) -> np.ndarray:
        parts = {"gap": fmap.mean(axis=(0, 1)), "gmp": fmap.max(axis=(0, 1))}
        return np.concatenate([parts[p] for p in self.head_parts])

    def evidence_weights(self) -> np.ndarray:
        """Bobot dense untuk e: z_T - z_A (softmax 2 unit) atau z (sigmoid 1 unit)."""
        w = self.weights["head_kernel"]
        if self.head_activation == "softmax":
            return w[:, self.tampered_index] - w[:, 1 - self.tampered_index]
        return w[:, 0]

    def head(self, fmap: np.ndarray) -> tuple[float, float]:
        """Kembalikan (evidence e, P(tampered))."""
        z = self._pooled(fmap) @ self.weights["head_kernel"] + self.weights["head_bias"]
        if self.head_activation == "softmax":
            z = z - z.max()
            p = np.exp(z) / np.exp(z).sum()
            evidence = float(z[self.tampered_index] - z[1 - self.tampered_index])
            return evidence, float(p[self.tampered_index])
        return float(z[0]), float(1.0 / (1.0 + np.exp(-z[0])))

    def gradcam(self, fmap: np.ndarray) -> np.ndarray:
        """Grad-CAM eksak tanpa autodiff, pada aktivasi konvolusi terakhir (sama dengan notebook).

        Kepala model = maxpool -> [GAP || GMP] -> dense. Gradien e = z_T - z_A hanya mengalir ke
        posisi maksimum tiap jendela pooling, dan totalnya per kanal = bobot dense kanal itu.
        Jadi rata-rata gradien per kanal = bobot dense / (u*v), tanpa perlu GradientTape.
        Hasilnya identik dengan GradientTape (diuji di notebook ekspor).
        """
        u, v, k = fmap.shape
        delta = self.evidence_weights()
        alpha = np.zeros(k, np.float32)
        for i, _ in enumerate(self.head_parts):
            alpha += delta[i * k:(i + 1) * k] / (u * v)
        return np.maximum(fmap @ alpha, 0)


@dataclass
class Detector:
    """Memuat semua model di folder `model/` dan menggabungkan keputusannya."""
    folder: str
    models: list = field(default_factory=list)
    config: dict = field(default_factory=dict)

    @classmethod
    def load(cls, folder: str) -> "Detector":
        manifest = json.load(open(os.path.join(folder, "manifest.json"), encoding="utf8"))
        tampered = int(manifest.get("tampered_index", 1))
        models = [CNN.load(folder, entry, tampered) for entry in manifest["models"]]
        if not models:
            raise RuntimeError("manifest.json tidak berisi model")
        return cls(folder, models, manifest)

    @property
    def quality(self) -> int:
        return int(self.config.get("ela_quality", 75))

    @property
    def gain(self) -> float:
        return float(self.config.get("ela_gain", 3))

    def preprocess(self, image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        ela_full = error_level_analysis(image, self.quality, self.gain)
        return ela_full, resize_preserving_peaks(ela_full)

    def predict(self, ela_input: np.ndarray) -> dict:
        votes, runs, cam = [], [], None
        for index, model in enumerate(self.models):
            fmap, last_conv = model.features(ela_input, keep_last_conv=True)
            evidence, p_tampered = model.head(fmap)
            is_fake = p_tampered >= model.threshold
            margin = ((p_tampered - model.threshold) / max(1 - model.threshold, 1e-6) if is_fake
                      else (model.threshold - p_tampered) / max(model.threshold, 1e-6))
            votes.append(is_fake)
            runs.append({"name": model.name, "p_tampered": round(p_tampered, 4),
                         "threshold": model.threshold, "is_fake": bool(is_fake),
                         "confidence": round(float(np.clip(margin, 0, 1)), 4),
                         "evidence": round(evidence, 4)})
            if index == 0:
                cam = model.gradcam(last_conv)
        is_fake = sum(votes) * 2 > len(votes) if len(votes) > 1 else votes[0]
        agreeing = [r["confidence"] for r in runs if r["is_fake"] == is_fake]
        return {"label": "PALSU" if is_fake else "ASLI",
                "confidence": round(float(np.mean(agreeing)), 4),
                "agreement": f"{len(agreeing)}/{len(runs)}",
                "models": runs, "cam": cam}
