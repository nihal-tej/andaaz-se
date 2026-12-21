from __future__ import annotations

import mimetypes
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

MAX_DURATION_SEC = float(os.environ.get("MAX_DURATION_SEC", "360"))  # 6 minutes
SARVAM_CHUNK_SEC = 25  # Sarvam REST STT handles short clips (<30s) per request

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
}

ALLOWED_LANGUAGE_CHOICES = {"auto", *SUPPORTED_LANGUAGES.keys()}

_SARVAM_LANG_CODES = {
    "en": "en-IN",
    "hi": "hi-IN",
    "te": "te-IN",
}


def get_audio_duration(media_path: Path) -> float | None:
    """Returns media duration in seconds via `ffprobe`, or None if unavailable."""
    if not shutil.which("ffprobe"):
        return None
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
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
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return None


def _get_sarvam_api_key() -> str:
    """Reads `SARVAM_API_KEY` from the environment or raises a clear setup error."""
    key = os.environ.get("SARVAM_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "SARVAM_API_KEY is missing. Add it to .env in the project root."
        )
    return key


def _split_audio_chunks(media_path: Path, out_dir: Path, chunk_sec: int = SARVAM_CHUNK_SEC) -> list[tuple[Path, float]]:
    """Extracts 16kHz mono WAV chunks of `chunk_sec` seconds using ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg is required to extract audio for Sarvam AI transcription.")

    pattern = str(out_dir / "chunk_%03d.wav")
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(media_path),
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            "-f",
            "segment",
            "-segment_time",
            str(chunk_sec),
            pattern,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        err_tail = (proc.stderr or "").strip().splitlines()
        detail = err_tail[-1] if err_tail else "No audio track found in the uploaded file."
        raise RuntimeError(f"Could not extract audio from media file: {detail}")

    files = sorted(out_dir.glob("chunk_*.wav"))
    chunks: list[tuple[Path, float]] = []
    offset = 0.0
    for f in files:
        if f.stat().st_size < 100:
            continue
        chunks.append((f, offset))
        dur = get_audio_duration(f)
        offset += dur if dur and dur > 0 else float(chunk_sec)
    return chunks


def _call_sarvam_stt(
    audio_path: Path,
    language: str,
    api_key: str,
    mode: str = "transcribe",
) -> dict[str, Any]:
    """Uploads one <=25s WAV chunk to Sarvam REST STT with retries on transient network errors."""
    lang_code = _SARVAM_LANG_CODES.get(language, "unknown")
    mime = mimetypes.guess_type(str(audio_path))[0] or "audio/wav"
    model = os.environ.get("SARVAM_STT_MODEL", "saaras:v4")
    safe_mode = mode if mode in {"transcribe", "translate", "verbatim", "translit", "codemix"} else "transcribe"

    timeout = httpx.Timeout(connect=30.0, read=90.0, write=60.0, pool=30.0)
    transport = httpx.HTTPTransport(local_address="0.0.0.0", retries=2)
    last_exc: Exception | None = None

    for attempt in range(3):
        try:
            with audio_path.open("rb") as fh, httpx.Client(timeout=timeout, transport=transport) as client:
                resp = client.post(
                    "https://api.sarvam.ai/speech-to-text",
                    headers={"api-subscription-key": api_key},
                    data={
                        "model": model,
                        "language_code": lang_code,
                        "mode": safe_mode,
                        "with_timestamps": "true",
                    },
                    files={"file": (audio_path.name, fh, mime)},
                )
                resp.raise_for_status()
                return resp.json()
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    if last_exc:
        raise last_exc
    raise RuntimeError("Sarvam AI transcription failed unexpectedly.")


def _resolve_lang(detected_raw: str, requested: str) -> str:
    """Normalizes Sarvam detected/requested language codes to `en`, `hi`, or `te`."""
    if requested in SUPPORTED_LANGUAGES:
        return requested
    base = (detected_raw or "").strip().lower().split("-")[0]
    if base in SUPPORTED_LANGUAGES:
        return base
    # Default Hindi for Urdu confusion; reject other unsupported languages clearly
    if base == "ur":
        return "hi"
    return "en"


def transcribe_voice_clip_sarvam(
    audio_path: Path,
    language: str = "auto",
    mode: str = "transcribe",
) -> tuple[str, str]:
    """Transcribes (or translates) a short voice clip (<30s) via Sarvam AI."""
    lang = (language or "auto").strip().lower()
    if lang not in ALLOWED_LANGUAGE_CHOICES:
        raise ValueError("Unsupported language. Only English (en), Hindi (hi), and Telugu (te) are supported.")

    api_key = _get_sarvam_api_key()
    with tempfile.TemporaryDirectory() as tmp:
        chunks = _split_audio_chunks(audio_path, Path(tmp), chunk_sec=SARVAM_CHUNK_SEC)
        if not chunks:
            return "", (lang if lang in SUPPORTED_LANGUAGES else "en")
        parts: list[str] = []
        detected_raw = ""
        for chunk_path, _offset in chunks:
            data = _call_sarvam_stt(chunk_path, lang, api_key, mode=mode)
            txt = str(data.get("transcript") or "").strip()
            if txt:
                parts.append(txt)
            if not detected_raw and data.get("language_code"):
                detected_raw = str(data["language_code"])
    return " ".join(parts).strip(), _resolve_lang(detected_raw, lang)


def transcribe_audio_to_aws_json(
    media_path: Path,
    job_name: str,
    language: str = "auto",
) -> tuple[dict[str, Any], str]:
    """
    Extracts audio chunks via ffmpeg, transcribes them with Sarvam AI (saaras:v4)
    for English, Hindi, and Telugu, and returns (transcribe_json, resolved_lang_code).
    """
    lang = (language or "auto").strip().lower()
    if lang not in ALLOWED_LANGUAGE_CHOICES:
        raise ValueError("Unsupported language. Only English (en), Hindi (hi), and Telugu (te) are supported.")

    duration = get_audio_duration(media_path)
    if duration is not None and duration > MAX_DURATION_SEC:
        raise ValueError(
            f"Clip is {duration:.0f}s long. Please keep audio/video under {int(MAX_DURATION_SEC // 60)} minutes."
        )

    api_key = _get_sarvam_api_key()
    items: list[dict[str, Any]] = []
    audio_segments: list[dict[str, Any]] = []
    full_parts: list[str] = []
    detected_raw = ""

    with tempfile.TemporaryDirectory() as tmp:
        chunks = _split_audio_chunks(media_path, Path(tmp), chunk_sec=SARVAM_CHUNK_SEC)
        if not chunks:
            raise RuntimeError("No audio track found in the uploaded file.")

        for seg_idx, (chunk_path, offset) in enumerate(chunks):
            data = _call_sarvam_stt(chunk_path, lang, api_key, mode="transcribe")
            chunk_text = str(data.get("transcript") or "").strip()
            if not detected_raw and data.get("language_code"):
                detected_raw = str(data["language_code"])
            if not chunk_text:
                continue

            chunk_dur = get_audio_duration(chunk_path) or float(SARVAM_CHUNK_SEC)
            seg_start = offset
            seg_end = offset + chunk_dur
            seg_item_indices: list[int] = []

            ts = data.get("timestamps") or {}
            words = ts.get("words") if isinstance(ts, dict) else None
            starts = ts.get("start_time_seconds") if isinstance(ts, dict) else None
            ends = ts.get("end_time_seconds") if isinstance(ts, dict) else None

            if isinstance(words, list) and words:
                for i, w in enumerate(words):
                    w_str = str(w).strip()
                    if not w_str:
                        continue
                    w_start = offset + float(starts[i]) if isinstance(starts, list) and i < len(starts) else seg_start
                    w_end = offset + float(ends[i]) if isinstance(ends, list) and i < len(ends) else w_start
                    idx = len(items)
                    items.append(
                        {
                            "start_time": f"{w_start:.2f}",
                            "end_time": f"{max(w_end, w_start):.2f}",
                            "alternatives": [{"confidence": "0.95", "content": w_str}],
                            "type": "pronunciation",
                        }
                    )
                    seg_item_indices.append(idx)
            else:
                split_words = chunk_text.split()
                step = max(chunk_dur / max(len(split_words), 1), 0.05)
                for i, w_str in enumerate(split_words):
                    w_start = seg_start + i * step
                    w_end = seg_start + (i + 1) * step
                    idx = len(items)
                    items.append(
                        {
                            "start_time": f"{w_start:.2f}",
                            "end_time": f"{w_end:.2f}",
                            "alternatives": [{"confidence": "0.90", "content": w_str}],
                            "type": "pronunciation",
                        }
                    )
                    seg_item_indices.append(idx)

            full_parts.append(chunk_text)
            audio_segments.append(
                {
                    "id": len(audio_segments),
                    "start_time": f"{seg_start:.2f}",
                    "end_time": f"{seg_end:.2f}",
                    "transcript": chunk_text,
                    "items": seg_item_indices,
                }
            )

    resolved_lang = _resolve_lang(detected_raw, lang)
    return (
        {
            "jobName": job_name,
            "status": "COMPLETED",
            "results": {
                "transcripts": [{"transcript": " ".join(full_parts)}],
                "items": items,
                "audio_segments": audio_segments,
            },
        },
        resolved_lang,
    )
