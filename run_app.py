"""Runner script for ViTPoultry Web Studio."""

import os
import sys

# Ensure UTF-8 output handling
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Add parent directory to sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from web_app.app import app

if __name__ == "__main__":
    port = 5000
    print("=" * 65)
    print(" [ViTPoultry Studio] AI Deteksi Kesehatan Unggas & FL")
    print("=" * 65)
    print(f" * Berjalan di: http://127.0.0.1:{port}")
    print(f" * Flower App Source: https://flower.ai/apps/dianyo/vitpoultry")
    print(f" * Tekan CTRL+C untuk menghentikan server.")
    print("=" * 65)
    app.run(host="127.0.0.1", port=port, debug=False)
