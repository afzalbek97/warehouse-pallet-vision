"""
Camera endpoints, kept out of the source code.

Each camera is referred to by a logical name; its full stream URL
(host, port, credentials) lives in an environment variable or in a `.env`
file at the repository root. `.env` is git-ignored; `.env.example`
documents every name the code uses.

    CAMERA_INOUT_URL=rtsp://user:password@host:port/path

Usage:
    from camera_config import camera_url
    url = camera_url("OCR")          # reads CAMERA_OCR_URL
"""

import os

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ENV_FILES = [
    os.path.join(_REPO_ROOT, ".env"),
    os.path.join(os.getcwd(), ".env"),
]


def _load_env_file(path):
    """Minimal .env loader: KEY=VALUE lines, '#' comments. Never overrides
    variables already set in the real environment."""
    if not os.path.exists(path):
        return

    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


for _path in _ENV_FILES:
    _load_env_file(_path)


def camera_url(name):
    """
    Stream URL for a logical camera name, e.g. "INOUT" or "OCR".

    A missing entry is reported loudly but does not raise, so scripts that
    replay recorded files still start without any camera configured.
    """
    key = f"CAMERA_{name.upper()}_URL"
    url = os.environ.get(key)

    if not url:
        # CAMERA_WARN=0 silences this for replays/demos that never open the camera
        if os.environ.get("CAMERA_WARN", "1") != "0":
            print(f"[WARN] {key} is not set (.env or environment); "
                  "live capture from this camera will fail.")
        return ""

    return url
