from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Optional

from agent.extract import DEFAULT_MODEL_ID, DEFAULT_REGION, extract_json_object
from agent.schema import Recipe, VisualEvidence

logger = logging.getLogger(__name__)

MAX_VIDEO_FRAMES = int(os.environ.get("MAX_VIDEO_FRAMES", "8"))
MAX_INLINE_VIDEO_BYTES = 24 * 1024 * 1024  # Bedrock Converse inline video byte limit (<25 MB)

VIDEO_EXT_TO_BEDROCK_FORMAT: dict[str, str] = {
    ".mp4": "mp4",
    ".m4v": "mp4",
    ".mov": "mov",
    ".mkv": "mkv",
    ".webm": "webm",
}

_FRAME_MS_RE = re.compile(r"frame_(\d+)\.jpg$", flags=re.IGNORECASE)
_NULL_VALUES = {"null", "none", "n/a", "na", "unknown"}

_BEDROCK_VISION_CLIENTS: dict[str, Any] = {}

_BEDROCK_VIDEO_PROMPT = """You are analyzing a cooking clip for Andaaz Se.
Examine the video visually across the listed transcript segment time windows.
Focus ONLY on what is visibly happening: hand gestures, utensils, pouring/pinching/stirring actions, visible ingredients, on-screen text/captions, and food appearance (colour/texture).
Do NOT guess exact weights or volumes unless a measuring label or on-screen text clearly shows them.

Return ONLY valid JSON matching this exact structure (no markdown fences, no prose):
{
  "isCookingVideo": boolean,
  "segments": [
    {
      "segmentId": integer,
      "isCooking": boolean,
      "gesture": string|null,
      "observation": string|null,
      "onScreenText": string|null
    }
  ]
}
Rules:
- `isCookingVideo`: true if the video shows cooking, food preparation, ingredients, kitchen utensils, stove/pan, or a recipe title/text; false otherwise.
- Include one entry per provided segmentId whenever visual details or cooking actions are visible during that time window.
- `gesture`: short phrase describing the cook's hand gesture or utensil action (e.g. "two-finger pinch", "cutting with knife", "stirring with spatula"), or null if unclear/not visible.
- `observation`: short visual cue about the ingredients or pan state (e.g. "sliced bitter gourd pieces in kadhai", "onions turned light golden"), or null if nothing notable.
- `onScreenText`: any recipe title, ingredient name, or quantity written on screen, or null if none."""


def _get_bedrock_vision_client(region_name: str) -> Any:
    """Returns a cached bedrock-runtime client configured with a longer timeout for video input."""
    client = _BEDROCK_VISION_CLIENTS.get(region_name)
    if client is None:
        import boto3
        from botocore.config import Config

        client = boto3.client(
            "bedrock-runtime",
            region_name=region_name,
            config=Config(
                connect_timeout=5,
                read_timeout=60,
                retries={"max_attempts": 1, "mode": "standard"},
            ),
        )
        _BEDROCK_VISION_CLIENTS[region_name] = client
    return client


def clean_vision_field(val: Any) -> Optional[str]:
    """Normalizes optional VLM text fields and strips null-like placeholder strings."""
    if not val:
        return None
    text = " ".join(str(val).split()).strip()
    if not text or text.lower() in _NULL_VALUES:
        return None
    return text[:220]


def parse_optional_bool(val: Any) -> Optional[bool]:
    """Coerces booleans or boolean strings from VLM JSON into True/False/None."""
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"true", "yes", "1"}:
            return True
        if low in {"false", "no", "0"}:
            return False
    return None


def safe_nonneg_float(val: Any, default: float = 0.0) -> float:
    """Parses a numeric timestamp into a non-negative float."""
    try:
        return max(0.0, float(val))
    except (TypeError, ValueError):
        return default


def pick_evenly(items: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Selects up to `limit` evenly spaced items across a list of segments."""
    if len(items) <= limit:
        return items
    if limit <= 1:
        return [items[0]]
    step = (len(items) - 1) / (limit - 1)
    indices = sorted({round(i * step) for i in range(limit)})
    return [items[i] for i in indices]


def has_video_track_bytes(
    media_bytes: bytes,
    ext: str,
    explicit_has_video: Optional[bool] = None,
) -> bool:
    """
    Determines whether uploaded media actually contains a video track so
    audio-only .webm / .mp4 recordings are never fed to the video model.
    """
    if explicit_has_video is False:
        return False
    clean_ext = ext.lower()
    if clean_ext not in VIDEO_EXT_TO_BEDROCK_FORMAT:
        return False
    if explicit_has_video is True:
        return True
    if not media_bytes:
        return False
    head = media_bytes[:262144]
    tail = media_bytes[-262144:] if len(media_bytes) > 262144 else b""
    if clean_ext in {".mp4", ".m4v", ".mov"}:
        return b"vide" in head or b"vide" in tail
    if clean_ext in {".webm", ".mkv"}:
        return any(codec in head for codec in (b"V_VP8", b"V_VP9", b"V_AV1", b"V_MPEG"))
    return False


def _parse_frame_ms(frame_key: str) -> Optional[int]:
    """Extracts the millisecond timestamp from a `frame_<ms>.jpg` S3 key."""
    m = _FRAME_MS_RE.search(frame_key or "")
    return int(m.group(1)) if m else None


def _closest_frame_key(sample_sec: float, frame_keys: list[str]) -> Optional[str]:
    """Matches a segment sample timestamp to the nearest uploaded JPEG frame key."""
    if not frame_keys:
        return None
    target_ms = int(round(max(0.0, sample_sec) * 1000))
    best_key: Optional[str] = None
    best_dist: Optional[int] = None
    for fk in frame_keys:
        ms = _parse_frame_ms(fk)
        if ms is None:
            if best_key is None:
                best_key = fk
            continue
        dist = abs(ms - target_ms)
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_key = fk
    return best_key or frame_keys[0]


def _build_segment_prompt_text(chosen_segments: list[dict[str, Any]]) -> str:
    """Formats sampled transcript segment time windows into the VLM analysis prompt."""
    lines = ["Transcript time windows to describe visually:"]
    for seg in chosen_segments:
        seg_id = int(seg.get("id", 0))
        start_s = safe_nonneg_float(seg.get("start_time"))
        end_s = max(start_s, safe_nonneg_float(seg.get("end_time"), start_s))
        txt = " ".join(str(seg.get("transcript") or "").split()).strip()[:240]
        lines.append(f"[segmentId={seg_id}, time={start_s:.1f}s-{end_s:.1f}s] {txt}")
    return f"{_BEDROCK_VIDEO_PROMPT}\n\n" + "\n".join(lines)


def _parse_bedrock_video_response(
    raw_json_text: str,
    chosen_segments: list[dict[str, Any]],
    frame_keys: list[str],
) -> tuple[dict[int, VisualEvidence], Optional[bool]]:
    """Attaches parsed VLM visual notes onto transcript segments and builds VisualEvidence objects."""
    parsed: dict[str, Any] = json.loads(extract_json_object(raw_json_text or "{}"))
    top_is_cooking = parse_optional_bool(parsed.get("isCookingVideo"))

    raw_seg_items = parsed.get("segments") or []
    by_id: dict[int, dict[str, Any]] = {}
    cooking_votes: list[bool] = []
    if isinstance(raw_seg_items, list):
        for entry in raw_seg_items:
            if not isinstance(entry, dict):
                continue
            try:
                sid = int(entry.get("segmentId"))
            except (TypeError, ValueError):
                continue
            by_id[sid] = entry
            vote = parse_optional_bool(entry.get("isCooking"))
            if vote is not None:
                cooking_votes.append(vote)

    visual_by_seg: dict[int, VisualEvidence] = {}
    for seg in chosen_segments:
        try:
            seg_id = int(seg.get("id", -1))
        except (TypeError, ValueError):
            continue
        if seg_id < 0:
            continue

        sample_sec = safe_nonneg_float(seg.get("start_time")) + 0.5
        entry = by_id.get(seg_id) or {}
        gesture = clean_vision_field(entry.get("gesture"))
        observation = clean_vision_field(entry.get("observation"))
        on_screen_text = clean_vision_field(entry.get("onScreenText"))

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
            p
            for p in (
                observation,
                f"Text: {on_screen_text}" if on_screen_text else None,
            )
            if p
        ) or None
        matched_frame = _closest_frame_key(sample_sec, frame_keys)

        if gesture or obs_combined or matched_frame:
            visual_by_seg[seg_id] = VisualEvidence(
                frameTime=f"{sample_sec:.2f}",
                gesture=gesture,
                observation=obs_combined,
                frameUrl=matched_frame,
            )

    video_is_cooking = top_is_cooking
    if video_is_cooking is None and cooking_votes:
        yes_count = sum(1 for v in cooking_votes if v)
        video_is_cooking = (yes_count * 2) >= len(cooking_votes)

    return visual_by_seg, video_is_cooking


def analyze_video_bedrock(
    transcribe_data: dict[str, Any],
    *,
    video_bytes: Optional[bytes],
    video_ext: str,
    frame_keys: Optional[list[str]] = None,
    frame_images: Optional[list[tuple[str, bytes]]] = None,
    model_id: Optional[str] = None,
    region_name: str = DEFAULT_REGION,
    max_frames: int = MAX_VIDEO_FRAMES,
    explicit_has_video: Optional[bool] = None,
    s3_video_uri: Optional[str] = None,
) -> tuple[dict[int, VisualEvidence], Optional[bool]]:
    """
    Analyzes uploaded cooking video in AWS Mode using Amazon Bedrock multimodal Converse
    (Amazon Nova 2 Lite native video understanding, with JPEG image fallback if needed).

    Writes `visual_note` directly onto sampled `audio_segments` BEFORE LLM recipe extraction,
    links extracted `frame_keys` to matching segments, and returns `(visual_by_seg, video_is_cooking)`.
    """
    results = transcribe_data.get("results") or {}
    audio_segments = results.get("audio_segments") or []
    if max_frames <= 0 or not isinstance(audio_segments, list) or not audio_segments:
        return {}, None

    clean_ext = (video_ext or "").lower()
    bedrock_fmt = VIDEO_EXT_TO_BEDROCK_FORMAT.get(clean_ext)
    clean_frame_keys = [k for k in (frame_keys or []) if isinstance(k, str) and k]
    clean_images = [(k, b) for k, b in (frame_images or []) if k and b][:max_frames]

    has_track = False
    if video_bytes:
        has_track = has_video_track_bytes(video_bytes, clean_ext, explicit_has_video)
    elif explicit_has_video is True and (clean_images or s3_video_uri):
        has_track = True

    if not has_track and not clean_images:
        return {}, None

    chosen = pick_evenly(
        [s for s in audio_segments if isinstance(s, dict)],
        max_frames,
    )
    if not chosen:
        return {}, None

    prompt_text = _build_segment_prompt_text(chosen)
    resolved_model = (
        (model_id or "").strip()
        or os.environ.get("VISION_MODEL_ID", "").strip()
        or os.environ.get("MODEL_ID", "").strip()
        or DEFAULT_MODEL_ID
    )
    client = _get_bedrock_vision_client(region_name)

    def _call_converse(content_blocks: list[dict[str, Any]]) -> str:
        resp = client.converse(
            modelId=resolved_model,
            messages=[{"role": "user", "content": content_blocks}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 1000},
        )
        blocks = resp.get("output", {}).get("message", {}).get("content", [])
        return "\n".join(
            b["text"] for b in blocks if isinstance(b, dict) and isinstance(b.get("text"), str)
        )

    raw_response = ""
    if bedrock_fmt and video_bytes and len(video_bytes) <= MAX_INLINE_VIDEO_BYTES:
        try:
            raw_response = _call_converse(
                [
                    {"video": {"format": bedrock_fmt, "source": {"bytes": video_bytes}}},
                    {"text": prompt_text},
                ]
            )
        except Exception as exc:
            logger.warning(
                "Bedrock inline video analysis failed (%s); trying fallback",
                type(exc).__name__,
            )
            raw_response = ""
    elif bedrock_fmt and s3_video_uri and not clean_images:
        try:
            raw_response = _call_converse(
                [
                    {"video": {"format": bedrock_fmt, "source": {"s3Location": {"uri": s3_video_uri}}}},
                    {"text": prompt_text},
                ]
            )
        except Exception as exc:
            logger.warning(
                "Bedrock S3 video analysis failed (%s); trying fallback",
                type(exc).__name__,
            )
            raw_response = ""

    if not raw_response and clean_images:
        img_blocks: list[dict[str, Any]] = []
        for f_key, img_bytes in clean_images:
            ms = _parse_frame_ms(f_key)
            if ms is not None:
                img_blocks.append({"text": f"Keyframe at {ms / 1000.0:.1f}s:"})
            img_blocks.append({"image": {"format": "jpeg", "source": {"bytes": img_bytes}}})
        img_blocks.append({"text": prompt_text})
        try:
            raw_response = _call_converse(img_blocks)
        except Exception as exc:
            logger.warning("Bedrock keyframe image analysis failed (%s)", type(exc).__name__)
            return {}, None

    if not raw_response:
        return {}, None

    try:
        return _parse_bedrock_video_response(raw_response, chosen, clean_frame_keys)
    except Exception as exc:
        logger.warning("Could not parse Bedrock video JSON (%s)", type(exc).__name__)
        return {}, None


def attach_visual_evidence(
    recipe: Recipe,
    visual_by_seg: dict[int, VisualEvidence],
) -> Recipe:
    """Attaches pre-computed segment VisualEvidence onto verified ingredients and steps."""
    if not visual_by_seg:
        return recipe
    for ing in recipe.ingredients:
        ev = visual_by_seg.get(ing.segmentId)
        if ev is not None:
            ing.visualEvidence = ev
    for step in recipe.steps:
        ev = visual_by_seg.get(step.segmentId)
        if ev is not None:
            step.visualEvidence = ev
    return recipe
