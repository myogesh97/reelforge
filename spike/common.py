"""Shared helpers for the ReelForge engine spike (throwaway research code, not product code)."""
from __future__ import annotations

import json
import platform
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv"}
PHOTO_EXT = {".jpg", ".jpeg", ".png"}
UNSUPPORTED_PHOTO_EXT = {".heic", ".heif"}  # reported, not processed in the spike
AUDIO_EXT = {".mp3", ".m4a", ".wav", ".aac", ".flac"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def classify(p: Path):
    e = p.suffix.lower()
    if e in VIDEO_EXT:
        return "video"
    if e in PHOTO_EXT:
        return "photo"
    if e in UNSUPPORTED_PHOTO_EXT:
        return "unsupported_photo"
    if e in AUDIO_EXT:
        return "audio"
    return None


def run(cmd, check=True):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, check=check)


def ffprobe(path):
    r = run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", path])
    return json.loads(r.stdout)


_FN = re.compile(r"(20\d{2})(\d{2})(\d{2})[_-](\d{2})(\d{2})(\d{2})")


def capture_time(path: Path, info=None):
    """Best-effort capture time. Never trusted blindly: the source is reported alongside."""
    m = _FN.search(path.name)
    if m:
        try:
            return datetime(*map(int, m.groups())).timestamp(), "filename"
        except ValueError:
            pass
    if info:
        tag = (info.get("format", {}).get("tags", {}) or {}).get("creation_time")
        if tag:
            try:
                return datetime.fromisoformat(tag.replace("Z", "+00:00")).timestamp(), "metadata"
            except ValueError:
                pass
    return path.stat().st_mtime, "mtime"


def is_mac():
    return platform.system() == "Darwin"


def has_encoder(name):
    return name in run(["ffmpeg", "-hide_banner", "-encoders"], check=False).stdout


def pick_encoder():
    if is_mac() and has_encoder("h264_videotoolbox"):
        return "videotoolbox"
    return "x264"


def hwaccel_args():
    return ["-hwaccel", "videotoolbox"] if is_mac() else []


def file_sig(path: Path):
    st = path.stat()
    return f"{st.st_size}-{int(st.st_mtime)}"


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)  # atomic write


def load_json(path: Path):
    return json.loads(path.read_text())
