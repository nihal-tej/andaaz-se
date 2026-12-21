from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional

from agent.extract import extract_json_object
from agent.schema import VisualEvidence
from agent.video_bedrock import (
    attach_visual_evidence,
    clean_vision_field,
    parse_optional_bool,
    pick_evenly,
    safe_nonneg_float,
)

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_VISION_MODEL = os.environ.get("OLLAMA_VISION_MODEL", "qwen2.5vl:7b")
MAX_VIDEO_FRAMES = int(os.environ.get("MAX_VIDEO_FRAMES", "8"))

_VISION_PROMPT = """You are observing a single frame from a cooking video.
Describe ONLY what is visibly happening in this image related to the spoken context below.
Focus on hand gestures, utensils, pouring/pinching/stirring actions, visible ingredients, on-screen text/captions, and food appearance (colour/texture).
Do NOT guess exact weights or volumes (e.g. grams, ml, tsp) unless a measuring label or on-screen text clearly shows it.

Return ONLY valid JSON:
{"isCookingVideo": boolean, "gesture": string|null, "observation": string|null, "onScreenText": string|null}
- `isCookingVideo`: true if the frame shows cooking, food preparation, ingredients, kitchen utensils, stove/pan, or a recipe title/text; false otherwise.
- `gesture`: short phrase describing the cook's hand gesture or utensil action (e.g. "two-finger pinch", "cutting with knife", "stirring with spatula"), or null if unclear/not visible.
- `observation`: short visual cue about the ingredients or pan state (e.g. "sliced bitter gourd pieces in kadhai", "onions turned light golden"), or null if nothing notable.
- `onScreenText`: any recipe title, ingredient name, or quantity written on screen, or null if none."""


def has_video_stream(media_path: Path) -> bool:
    """Returns True when `ffprobe` detects a video stream inside `media_path`."""
    if not shutil.which("ffprobe") or not media_path.is_file():
        return False
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return proc.returncode == 0 and "video" in (proc.stdout or "").lower()


def extract_frame_at(media_path: Path, timestamp_sec: float, dest_path: Path) -> bool:
    """Extracts a single scaled JPEG keyframe at `timestamp_sec` using `ffmpeg`."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False
    ts = max(0.0, timestamp_sec)
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{ts:.2f}",
            "-i",
            str(media_path),
            "-frames:v",
            "1",
            "-vf",
            "scale=640:-2",
            "-q:v",
            "5",
            str(dest_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return proc.returncode == 0 and dest_path.is_file() and dest_path.stat().st_size > 200


def _analyze_frame_with_ollama(
    frame_path: Path,
    context_label: str,
    model_id: str,
    host: str,
) -> tuple[Optional[bool], Optional[str], Optional[str], Optional[str]]:
    """Sends one JPEG keyframe and its spoken context to the local Ollama vision model."""
    import httpx
    import ollama

    timeout = httpx.Timeout(connect=10.0, read=90.0, write=30.0, pool=10.0)
    client = ollama.Client(host=host, timeout=timeout)

    prompt = f"{_VISION_PROMPT}\n\nSpoken context: {context_label}"
    response = client.chat(
        model=model_id,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [str(frame_path)],
            }
        ],
        format="json",
        options={"temperature": 0.0, "num_predict": 240},
        keep_alive="10m",
    )
    msg = response.get("message") if isinstance(response, dict) else getattr(response, "message", None)
    content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
    if not content:
        return None, None, None, None

    try:
        parsed: dict[str, Any] = json.loads(extract_json_object(content))
    except Exception:
        return None, None, None, None

    return (
        parse_optional_bool(parsed.get("isCookingVideo")),
        clean_vision_field(parsed.get("gesture")),
        clean_vision_field(parsed.get("observation")),
        clean_vision_field(parsed.get("onScreenText")),
    )


def analyze_video_segments(
    transcribe_data: dict[str, Any],
    media_path: Path,
    frames_root: Path,
    recipe_id: str,
    max_frames: int = MAX_VIDEO_FRAMES,
) -> tuple[dict[int, VisualEvidence], Optional[bool]]:
    """
    Samples keyframes across the video's transcript segments BEFORE LLM recipe extraction,
    runs the local Ollama vision model for isCookingVideo, gestures, visible ingredients,
    and on-screen text, writes `visual_note` directly onto each segment so recipe creation
    uses BOTH audio + video, and returns (visual_by_seg, video_is_cooking).
    """
    if max_frames <= 0 or not has_video_stream(media_path):
        return {}, None

    results = transcribe_data.get("results") or {}
    audio_segments = results.get("audio_segments") or []
    if not isinstance(audio_segments, list) or not audio_segments:
        return {}, None

    recipe_frames_dir = frames_root / recipe_id
    recipe_frames_dir.mkdir(parents=True, exist_ok=True)

    host = os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
    model_id = os.environ.get("OLLAMA_VISION_MODEL", DEFAULT_VISION_MODEL)
    chosen = pick_evenly(audio_segments, max_frames)
    visual_by_seg: dict[int, VisualEvidence] = {}
    extracted_cache: dict[int, tuple[str, Path]] = {}
    cooking_votes: list[bool] = []

    for seg in chosen:
        if not isinstance(seg, dict):
            continue
        try:
            seg_id = int(seg.get("id", -1))
        except (TypeError, ValueError):
            continue
        if seg_id < 0:
            continue

        sample_sec = safe_nonneg_float(str(seg.get("start_time", "0.0"))) + 0.5
        bucket_ms = int(round(sample_sec * 1000))
        if bucket_ms in extracted_cache:
            frame_name, frame_path = extracted_cache[bucket_ms]
        else:
            frame_name = f"frame_{bucket_ms}.jpg"
            frame_path = recipe_frames_dir / frame_name
            if not extract_frame_at(media_path, sample_sec, frame_path):
                continue
            extracted_cache[bucket_ms] = (frame_name, frame_path)

        context_label = str(seg.get("transcript") or "").strip()[:300]
        is_cooking_frame: Optional[bool] = None
        gesture: Optional[str] = None
        observation: Optional[str] = None
        on_screen_text: Optional[str] = None
        try:
            is_cooking_frame, gesture, observation, on_screen_text = _analyze_frame_with_ollama(
                frame_path, context_label, model_id=model_id, host=host
            )
            if is_cooking_frame is not None:
                cooking_votes.append(is_cooking_frame)
        except Exception as exc:
            logger.warning(
                "Vision frame analysis failed for %s seg %s at %.2fs (%s)",
                recipe_id,
                seg_id,
                sample_sec,
                type(exc).__name__,
            )

        note_parts = []
        if gesture:
            note_parts.append(f"gesture: {gesture}")
        if observation:
            note_parts.append(f"seen: {observation}")
        if on_screen_text:
            note_parts.append(f"on-screen text: {on_screen_text}")
        if note_parts:
            seg["visual_note"] = "; ".join(note_parts)

        obs_combined = "; ".join(
            p for p in (observation, f"Text: {on_screen_text}" if on_screen_text else None) if p
        ) or None
        visual_by_seg[seg_id] = VisualEvidence(
            frameTime=f"{sample_sec:.2f}",
            gesture=gesture,
            observation=obs_combined,
            frameUrl=f"/api/frames/{recipe_id}/{frame_name}",
        )

    video_is_cooking: Optional[bool] = None
    if cooking_votes:
        yes_count = sum(1 for v in cooking_votes if v)
        video_is_cooking = (yes_count * 2) >= len(cooking_votes)

    return visual_by_seg, video_is_cooking


__all__ = [
    "DEFAULT_VISION_MODEL",
    "MAX_VIDEO_FRAMES",
    "analyze_video_segments",
    "attach_visual_evidence",
    "extract_frame_at",
    "has_video_stream",
]
