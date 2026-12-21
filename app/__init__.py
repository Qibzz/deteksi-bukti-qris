"""Aplikasi Flask: Sistem Deteksi Keaslian Bukti Bayar QRIS berbasis CNN dan ELA."""
from __future__ import annotations

import io
import logging
import os
import time

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from . import engine, visual

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_MB", "10")) * 1024 * 1024
    model_dir = os.environ.get("MODEL_DIR", os.path.join(BASE_DIR, "model"))
    log = logging.getLogger("deteksi-qris")

    state = {"detector": None, "error": None}

    def detector() -> engine.Detector:
        """Model dimuat sekali saat request pertama, lalu dipakai ulang."""
        if state["detector"] is None and state["error"] is None:
            try:
                state["detector"] = engine.Detector.load(model_dir)
                log.info("Model dimuat: %s", [m.name for m in state["detector"].models])
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                state["error"] = f"Model belum terpasang di folder model/ ({exc})"
                log.error(state["error"])
        if state["detector"] is None:
            raise RuntimeError(state["error"])
        return state["detector"]

    def model_info() -> dict:
        try:
            det = detector()
        except RuntimeError as exc:
            return {"ready": False, "error": str(exc)}
        return {"ready": True, "quality": det.quality, "gain": det.gain,
                "models": [{"name": m.name, "threshold": m.threshold} for m in det.models]}

    @app.get("/")
    def index():
        return render_template("index.html", info=model_info(), page="cek")

    @app.get("/cara-kerja")
    def how_it_works():
        return render_template("cara_kerja.html", info=model_info(), page="cara-kerja")

    @app.get("/healthz")
    def health():
        info = model_info()
        return jsonify(info), (200 if info["ready"] else 503)

    @app.post("/api/predict")
    def predict():
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            return jsonify(error="Pilih gambar bukti bayar terlebih dahulu."), 400
        data = upload.read()
        try:
            det = detector()
        except RuntimeError as exc:
            return jsonify(error=str(exc)), 503
        started = time.perf_counter()
        try:
            fmt = Image.open(io.BytesIO(data)).format
            image = engine.load_rgb(data)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            return jsonify(error="File bukan gambar yang valid atau terlalu besar."), 400
        if fmt not in ALLOWED_FORMATS:
            return jsonify(error=f"Format {fmt} belum didukung. Gunakan JPG, PNG, atau WEBP."), 400

        ela_full, ela_input = det.preprocess(image)
        result = det.predict(ela_input)
        elapsed = time.perf_counter() - started

        shown = visual.preview(image)
        overlay, has_cam = visual.gradcam_overlay(shown, result.pop("cam"))
        result.update({
            "image": {"width": image.width, "height": image.height, "format": fmt,
                      "kernel": int(round(max(image.width / engine.INPUT_WIDTH,
                                              image.height / engine.INPUT_HEIGHT))) | 1},
            "seconds": round(elapsed, 2),
            "has_cam": has_cam,
            "views": {"original": visual.to_data_url(shown),
                      "ela": visual.to_data_url(visual.ela_view(ela_input, shown.size)),
                      "gradcam": visual.to_data_url(overlay)},
            "thumb": visual.thumbnail(shown),
        })
        del ela_full  # gambar & ELA hanya ada di memori selama request ini
        return jsonify(result)

    @app.errorhandler(413)
    def too_large(_):
        limit = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
        return jsonify(error=f"Ukuran file melebihi {limit} MB."), 413

    return app
