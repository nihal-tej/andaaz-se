from __future__ import annotations

from pathlib import Path

from agent.youtube_media import (
    MAX_YT_DURATION_SEC,
    download_youtube_media,
    extract_youtube_id,
)


def download_youtube_audio(url: str, output_dir: Path, recipe_id: str) -> tuple[Path, str, str]:
    """
    Validates a YouTube link, checks duration, downloads compact video+audio (<=480p mp4)
    for both transcription and visual/gesture analysis, falling back to audio-only m4a.
    Returns (media_path, video_title, canonical_url).
    """
    return download_youtube_media(
        url,
        output_dir,
        recipe_id,
        max_duration_sec=MAX_YT_DURATION_SEC,
        prefer_single_stream=False,
    )


__all__ = ["MAX_YT_DURATION_SEC", "download_youtube_audio", "extract_youtube_id"]
