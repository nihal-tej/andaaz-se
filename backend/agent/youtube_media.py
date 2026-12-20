from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

MAX_YT_DURATION_SEC = float(os.environ.get("MAX_DURATION_SEC", "360"))

_YT_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}
_VID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def extract_youtube_id(url: str) -> Optional[str]:
    """Extracts the 11-char YouTube video ID from watch, youtu.be, shorts, embed, or live URLs."""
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


_FALLBACK_PLAYER_CLIENTS: tuple[Optional[str], ...] = (
    None,
    "android_vr",
    "ios",
    "tv_embedded",
    "mweb",
)


def _base_ydl_opts(player_client: Optional[str] = None) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "source_address": "0.0.0.0",
        "retries": 3,
        "fragment_retries": 3,
    }
    if player_client:
        opts["extractor_args"] = {"youtube": {"player_client": [player_client]}}
    cookies_file = os.environ.get("YT_COOKIES_FILE", "").strip()
    if cookies_file and Path(cookies_file).is_file():
        opts["cookiefile"] = cookies_file
    cookies_browser = os.environ.get("YT_COOKIES_FROM_BROWSER", "").strip()
    if cookies_browser:
        opts["cookiesfrombrowser"] = (cookies_browser,)
    return opts


def _extract_youtube_info(yt_dlp: Any, canonical_url: str) -> tuple[dict[str, Any], Optional[str]]:
    """Fetches YouTube metadata, retrying with alternate player clients on bot/access blocks."""
    last_raw_err = ""
    for client in _FALLBACK_PLAYER_CLIENTS:
        try:
            with yt_dlp.YoutubeDL(_base_ydl_opts(client)) as ydl:
                info = ydl.extract_info(canonical_url, download=False) or {}
            return info, client
        except Exception as exc:
            last_raw_err = str(exc)
            if _is_bot_or_access_block(last_raw_err):
                continue
            raise RuntimeError(
                f"Could not fetch YouTube video info: {last_raw_err.splitlines()[-1][:180]}"
            ) from exc

    raise RuntimeError(
        "YouTube blocked automated access for this video from this server. "
        "Please upload the audio/video file directly or process this link in Local Mode."
    )


def _is_bot_or_access_block(err_msg: str) -> bool:
    low = (err_msg or "").lower()
    return any(
        marker in low
        for marker in (
            "not a bot",
            "sign in to confirm",
            "confirm your age",
            "http error 403",
            "403: forbidden",
            "private video",
            "members-only",
        )
    )


def _format_attempts(has_ffmpeg: bool, max_bytes: Optional[int], prefer_single_stream: bool) -> list[tuple[str, bool, Optional[str]]]:
    """Returns candidate (format_spec, merge_mp4, post_audio_ext) tuples ordered by preference."""
    attempts: list[tuple[str, bool, Optional[str]]] = []
    size_cap = f"[filesize<={int(max_bytes)}]" if max_bytes else ""

    if has_ffmpeg and not prefer_single_stream:
        attempts.append(
            (
                f"bestvideo[height<=480][vcodec^=avc1]{size_cap}+bestaudio[ext=m4a]"
                f"/bestvideo[height<=480][ext=mp4]{size_cap}+bestaudio[ext=m4a]"
                f"/best[height<=480]{size_cap}",
                True,
                None,
            )
        )
        attempts.append(
            (
                "bestvideo[height<=480][protocol^=m3u8]+bestaudio[protocol^=m3u8]"
                "/best[height<=480][protocol^=m3u8]",
                True,
                None,
            )
        )

    # Single-stream formats work without ffmpeg (safe inside AWS Lambda)
    if max_bytes:
        attempts.append(
            (
                f"best[height<=480][ext=mp4][acodec!=none][vcodec!=none][filesize<={int(max_bytes)}]"
                f"/best[height<=360][ext=mp4][acodec!=none][vcodec!=none][filesize<={int(max_bytes)}]",
                False,
                None,
            )
        )

    attempts.append(
        (
            "best[height<=360][ext=mp4][acodec!=none][vcodec!=none]"
            "/best[ext=mp4][acodec!=none][vcodec!=none]",
            False,
            None,
        )
    )
    attempts.append(
        (
            "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio/best",
            False,
            "m4a" if has_ffmpeg else None,
        )
    )
    return attempts


def download_youtube_media(
    url: str,
    output_dir: Path,
    recipe_id: str,
    *,
    max_duration_sec: float = MAX_YT_DURATION_SEC,
    max_bytes: Optional[int] = None,
    prefer_single_stream: bool = False,
) -> tuple[Path, str, str]:
    """
    Validates a YouTube link, checks duration and optional file size limit, and downloads
    video+audio or audio-only media into output_dir.
    Returns (media_path, video_title, canonical_url).
    """
    vid = extract_youtube_id(url)
    if not vid:
        raise ValueError("Invalid YouTube link. Paste a valid youtube.com or youtu.be recipe URL.")

    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp is not installed. Run: python -m pip install yt-dlp") from exc

    canonical_url = f"https://youtu.be/{vid}"
    output_dir.mkdir(parents=True, exist_ok=True)
    has_ffmpeg = bool(shutil.which("ffmpeg"))

    # 1. Inspect metadata before downloading
    info, working_client = _extract_youtube_info(yt_dlp, canonical_url)

    title = str(info.get("title") or "").strip()
    duration = info.get("duration")
    if isinstance(duration, (int, float)) and duration > max_duration_sec:
        raise ValueError(
            f"Video is {int(duration // 60)}m {int(duration % 60)}s long. "
            f"Please use a recipe video under {int(max_duration_sec // 60)} minutes."
        )

    out_template = str(output_dir / f"{recipe_id}.%(ext)s")
    last_err = "Download failed."
    downloaded_path: Optional[Path] = None

    for fmt, merge_mp4, audio_ext in _format_attempts(has_ffmpeg, max_bytes, prefer_single_stream):
        for leftover in output_dir.glob(f"{recipe_id}.*"):
            leftover.unlink(missing_ok=True)

        dl_opts = _base_ydl_opts(working_client)
        dl_opts["format"] = fmt
        dl_opts["outtmpl"] = out_template
        if merge_mp4:
            dl_opts["merge_output_format"] = "mp4"
        elif audio_ext:
            dl_opts["postprocessors"] = [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": audio_ext,
                    "preferredquality": "5",
                }
            ]

        try:
            with yt_dlp.YoutubeDL(dl_opts) as ydl:
                ydl.download([canonical_url])
        except Exception as exc:
            last_err = str(exc).splitlines()[-1] if str(exc) else type(exc).__name__
            if _is_bot_or_access_block(str(exc)):
                for leftover in output_dir.glob(f"{recipe_id}.*"):
                    leftover.unlink(missing_ok=True)
                raise RuntimeError(
                    "YouTube blocked automated download for this video from this server. "
                    "Please upload the clip file directly or run in Local Mode."
                ) from exc
            continue

        matches = sorted(output_dir.glob(f"{recipe_id}.*"))
        if not matches:
            continue
        candidate = output_dir / f"{recipe_id}.mp4"
        if not candidate.is_file():
            candidate = matches[0]
        if max_bytes and candidate.stat().st_size > max_bytes:
            size_mb = round(candidate.stat().st_size / (1024 * 1024), 1)
            limit_mb = int(max_bytes // (1024 * 1024))
            candidate.unlink(missing_ok=True)
            last_err = f"YouTube media ({size_mb} MB) exceeds {limit_mb} MB limit."
            continue
        downloaded_path = candidate
        break

    if downloaded_path is None:
        for leftover in output_dir.glob(f"{recipe_id}.*"):
            leftover.unlink(missing_ok=True)
        if _is_bot_or_access_block(last_err):
            raise RuntimeError(
                "YouTube blocked automated download for this video from this server. "
                "Please upload the clip file directly or run in Local Mode."
            )
        raise RuntimeError(f"YouTube download failed: {last_err[:180]}")

    return downloaded_path, title, canonical_url
