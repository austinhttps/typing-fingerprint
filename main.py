"""Entry point for running the Typing Fingerprint application."""

import os
import sys

import uvicorn

# Ensure src root is in python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    print("=" * 60)
    print("  Typing Fingerprint: Real-time Keystroke Biometrics")
    print("  Access Web UI at: http://127.0.0.1:8000")
    print("=" * 60)
    uvicorn.run("src.server.app:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    main()
