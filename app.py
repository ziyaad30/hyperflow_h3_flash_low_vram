"""Compatibility entry point for HyperFlow Studio.

Run with: python app.py
The implementation and live block-progress UI live in demo_app.py.
"""
from demo_app import app


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=True)
