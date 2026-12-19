from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

MAX_YT_DURATION_SEC = float(os.environ.get("MAX_DURATION_SEC", "900"))  # 15 min default

_YT_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}
_VID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def extract_youtube_id(url: str) -> str | None:
    raw = (url or "").strip()
    if not raw:
        return None
    if not raw.startswith(("http://", "https://")):
        raw = "https://" + raw

    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    if host not in _YT_HOSTS:
        return None

    vid = None
    if host.endswith("youtu.be"):
        parts = [p for p in parsed.path.split("/") if p]
        vid = parts[0] if parts else None
    elif parsed.path == "/watch":
        vid = (parse_qs(parsed.query).get("v") or [None])[0]
    elif parsed.path.startswith(("/shorts/", "/embed/", "/live/")):
        parts = [p for p in parsed.path.split("/") if p]
        vid = parts[1] if len(parts) > 1 else None

    if vid and _VID_RE.match(vid):
        return vid
    return None


def _yt_dlp_cmd() -> list[str]:
    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    binary = shutil.which("yt-dlp")
    if binary:
        return [binary]
    raise RuntimeError("yt-dlp is not installed. Run: python -m pip install yt-dlp")


def download_youtube_audio(url: str, output_dir: Path, recipe_id: str) -> tuple[Path, str, str]:
    """
    Validates a YouTube link, checks duration, downloads audio as m4a,
    and returns (audio_path, video_title, canonical_url).
    """
    vid = extract_youtube_id(url)
    if not vid:
        raise ValueError("Invalid YouTube link. Paste a valid youtube.com or youtu.be recipe URL.")

    canonical_url = f"https://youtu.be/{vid}"
    base_cmd = _yt_dlp_cmd()

    # 1. Inspect metadata before downloading
    meta_proc = subprocess.run(
        [*base_cmd, "--no-playlist", "--dump-single-json", "--no-warnings", canonical_url],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if meta_proc.returncode != 0:
        err = (meta_proc.stderr or meta_proc.stdout or "Failed to read YouTube video.").strip()
        raise RuntimeError(f"Could not fetch YouTube video info: {err.splitlines()[-1]}")

    info = json.loads(meta_proc.stdout)
    title = (info.get("title") or "").strip()
    duration = info.get("duration")
    if isinstance(duration, (int, float)) and duration > MAX_YT_DURATION_SEC:
        raise ValueError(
            f"Video is {int(duration // 60)}m {int(duration % 60)}s long. "
            f"Please use a recipe video under {int(MAX_YT_DURATION_SEC // 60)} minutes."
        )

    # 2. Download audio-only track as m4a
    out_template = str(output_dir / f"{recipe_id}.%(ext)s")
    dl_proc = subprocess.run(
        [
            *base_cmd,
            "--no-playlist",
            "--no-warnings",
            "-f",
            "bestaudio/best",
            "--extract-audio",
            "--audio-format",
            "m4a",
            "--audio-quality",
            "5",
            "-o",
            out_template,
            canonical_url,
        ],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if dl_proc.returncode != 0:
        err = (dl_proc.stderr or dl_proc.stdout or "Download failed.").strip()
        raise RuntimeError(f"YouTube audio download failed: {err.splitlines()[-1]}")

    audio_path = output_dir / f"{recipe_id}.m4a"
    if not audio_path.is_file():
        matches = list(output_dir.glob(f"{recipe_id}.*"))
        if not matches:
            raise RuntimeError("Audio download completed, but output file was not found.")
        audio_path = matches[0]

    return audio_path, title, canonical_url