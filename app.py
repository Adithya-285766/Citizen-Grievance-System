"""Run the web application:  python app.py   (then open http://127.0.0.1:5000)

Demo SLA mode (one SLA hour = one real minute):
    set SLA_TIME_SCALE=60   (Windows cmd)   |   $env:SLA_TIME_SCALE=60   (PowerShell)
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from app import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
