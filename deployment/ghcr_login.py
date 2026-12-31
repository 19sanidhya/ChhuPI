"""Collect temporary GitHub credentials locally without shell history or echo."""

import json
import os
import sys
from getpass import getpass
from pathlib import Path

if __name__ == "__main__":
    if not sys.stdin.isatty():
        sys.exit("Run this in Terminal.")
    folder = Path(__file__).resolve().parent / ".private"
    folder.mkdir(mode=0o700, exist_ok=True)
    path = folder / "ghcr.json"
    upload = getpass("GitHub classic token with write:packages (hidden): ").strip()
    pull = getpass(
        "Separate GitHub classic token with read:packages only (hidden): "
    ).strip()
    if not upload or not pull or upload == pull:
        sys.exit("Two distinct tokens are required.")
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
    ) as f:
        json.dump({"upload": upload, "pull": pull}, f)
    print("Credentials saved privately. Return to Codex and say ready.")
