"""Entry point untuk gunicorn (Render) dan `flask run` lokal."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # numpy: 1 thread per worker, hemat RAM/CPU
os.environ.setdefault("OMP_NUM_THREADS", "1")

from app import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    app.run(debug=True, port=int(os.environ.get("PORT", 5000)))
