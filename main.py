"""Entry point for running the Typing Fingerprint application."""

import os
import sys

import uvicorn

# Ensure src root is in python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    env = os.environ.get("ENV", "production").lower()
    reload = env == "development"

    print("=" * 60)
    print("  Typing Fingerprint: Real-time Keystroke Biometrics")
    print(f"  Environment: {env}")
    print(f"  Access Web UI at: http://{host}:{port}")
    print("=" * 60)

    uvicorn.run("src.server.app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    main()
