"""Run the pyhorn API server.

Usage:
    python -m pyhorn_api [--port PORT]
    pyhorn-api   (after pip install -e pyhorn_api)
"""
import argparse
import sys
from pathlib import Path

import uvicorn


def run() -> None:
    parser = argparse.ArgumentParser(description="pyhorn_api server")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(sys.argv[1:])

    uvicorn.run(
        "pyhorn_api.app:app",
        host="127.0.0.1",
        port=args.port,
        reload=True,
    )


if __name__ == "__main__":
    run()
