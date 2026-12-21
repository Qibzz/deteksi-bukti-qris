# ELA peak-preserving, disalin apa adanya dari app/engine.py (identik notebook penelitian).
import io
import numpy as np
from PIL import Image

INPUT_WIDTH, INPUT_HEIGHT = 256, 512
Image.MAX_IMAGE_PIXELS = 40_000_000


def load_rgb(data):
    image = Image.open(io.BytesIO(data))
    image.load()
    return image.convert("RGB")


def error_level_analysis(image, quality=75, gain=3):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    resaved = Image.open(buffer).convert("RGB")
    residual = np.abs(np.asarray(image, np.int16) - np.asarray(resaved, np.int16))
    return np.clip(residual * gain, 0, 255).astype(np.uint8)


def _max_filter_axis(array, kernel, axis):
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


def resize_preserving_peaks(array):
    kernel = int(round(max(array.shape[1] / INPUT_WIDTH, array.shape[0] / INPUT_HEIGHT))) | 1
    if kernel > 1:
        array = _max_filter_axis(_max_filter_axis(array, kernel, 0), kernel, 1)
    return np.asarray(Image.fromarray(array).resize((INPUT_WIDTH, INPUT_HEIGHT), Image.NEAREST)), kernel


def preprocess(data, quality=75, gain=3):
    """bytes -> (ela uint8 512x256x3 sebagai bytes, lebar, tinggi, format, kernel)."""
    fmt = Image.open(io.BytesIO(data)).format
    image = load_rgb(data)
    ela_input, kernel = resize_preserving_peaks(error_level_analysis(image, quality, gain))
    return ela_input.tobytes(), image.width, image.height, fmt, kernel
