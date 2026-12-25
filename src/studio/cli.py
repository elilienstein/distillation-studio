"""`distillation-studio`: start the app and open it in a browser."""

import argparse
import os
import secrets
import socket
import sys
import threading
import webbrowser

import uvicorn

from . import __version__, paths
from .server import create_app


def session_token() -> str:
    """Kept between starts, so an open browser tab stays signed in."""
    path = paths.home() / "session-token"
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        token = secrets.token_urlsafe(32)
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            f.write(token)
        return token


def main():
    parser = argparse.ArgumentParser(prog="distillation-studio", description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="print the link instead of opening it")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args()

    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", args.port))
        except OSError:
            sys.exit(f"Port {args.port} is in use. The studio may already be running; otherwise try --port 8766.")

    token = session_token()
    url = f"http://127.0.0.1:{args.port}/?token={token}"
    print(
        f"\n  Distillation Studio {__version__}\n  {url}\n\n  Data folder: {paths.home()}\n  Press Ctrl+C to stop.\n",
        flush=True,
    )
    if not args.no_browser:
        threading.Timer(1, webbrowser.open, [url]).start()
    # Access logs would write the sign-in link's token to the terminal on every start.
    uvicorn.run(create_app(token), host="127.0.0.1", port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
