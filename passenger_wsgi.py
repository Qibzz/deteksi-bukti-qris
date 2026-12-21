"""Entry point untuk cPanel "Setup Python App" (Phusion Passenger) di qween.my.id."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # shared hosting membatasi proses/thread
os.environ.setdefault("OMP_NUM_THREADS", "1")

from app import create_app  # noqa: E402

application = create_app()
