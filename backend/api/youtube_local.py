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

MAX_YT_DURATION_SEC = float(os.environ.get("MAX_DURATION_SEC", "360"))  # 6 min default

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


def _common_yt_dlp_args() -> list[str]:
    args = ["--no-playlist", "--no-warnings", "--force-ipv4"]
    for runtime in ("deno", "node", "bun"):
        runtime_path = shutil.which(runtime)
        if runtime_path:
            args.extend(["--js-runtimes", f"{runtime}:{runtime_path}"])
            args.extend(["--remote-components", "ejs:github"])
            break
    cookies_browser = os.environ.get("YT_COOKIES_FROM_BROWSER", "").strip()
    if cookies_browser:
        args.extend(["--cookies-from-browser", cookies_browser])
    return args


def download_youtube_audio(url: str, output_dir: Path, recipe_id: str) -> tuple[Path, str, str]:
    """
    Validates a YouTube link, checks duration, downloads compact video+audio (<=480p mp4)
    for both transcription and visual/gesture analysis, falling back to audio-only m4a.
    Returns (media_path, video_title, canonical_url).
    """
    vid = extract_youtube_id(url)
    if not vid:
        raise ValueError("Invalid YouTube link. Paste a valid youtube.com or youtu.be recipe URL.")

    canonical_url = f"https://youtu.be/{vid}"
    base_cmd = _yt_dlp_cmd()
    common_args = _common_yt_dlp_args()

    # 1. Inspect metadata before downloading
    meta_proc = subprocess.run(
        [*base_cmd, *common_args, "--dump-single-json", canonical_url],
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

    # 2. Download compact video+audio (<=480p mp4) for frame/gesture analysis.
    #    If YouTube returns 403 on the DASH pair, fall back to HLS (m3u8) video+audio,
    #    and finally audio-only m4a so the recipe still processes cleanly.
    out_template = str(output_dir / f"{recipe_id}.%(ext)s")
    format_attempts = (
        (
            "bestvideo[height<=480][vcodec^=avc1]+bestaudio[ext=m4a]"
            "/bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]"
            "/best[height<=480]",
            True,
        ),
        (
            "bestvideo[height<=480][protocol^=m3u8]+bestaudio[protocol^=m3u8]"
            "/best[height<=480][protocol^=m3u8]",
            True,
        ),
        ("bestaudio[ext=m4a]/bestaudio/best", False),
    )

    last_err = "Download failed."
    succeeded = False
    for fmt, merge_mp4 in format_attempts:
        for leftover in output_dir.glob(f"{recipe_id}.*"):
            leftover.unlink(missing_ok=True)
        cmd = [
            *base_cmd,
            *common_args,
            "--retries",
            "3",
            "--fragment-retries",
            "3",
            "-f",
            fmt,
        ]
        if merge_mp4:
            cmd.extend(["--merge-output-format", "mp4"])
        else:
            cmd.extend(["--extract-audio", "--audio-format", "m4a", "--audio-quality", "5"])
        cmd.extend(["-o", out_template, canonical_url])

        dl_proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if dl_proc.returncode == 0:
            succeeded = True
            break
        raw_err = (dl_proc.stderr or dl_proc.stdout or "").strip()
        if raw_err:
            last_err = raw_err.splitlines()[-1]
        if "403" not in raw_err and "Forbidden" not in raw_err and "format is not available" not in raw_err:
            break

    if not succeeded:
        for leftover in output_dir.glob(f"{recipe_id}.*"):
            leftover.unlink(missing_ok=True)
        raise RuntimeError(f"YouTube download failed: {last_err}")

    matches = sorted(output_dir.glob(f"{recipe_id}.*"))
    if not matches:
        raise RuntimeError("YouTube download completed, but output file was not found.")
    media_path = output_dir / f"{recipe_id}.mp4"
    if not media_path.is_file():
        media_path = matches[0]

    return media_path, title, canonical_url