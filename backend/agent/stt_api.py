from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional

SARVAM_BASE_URL = "https://api.sarvam.ai"
DEFAULT_SARVAM_STT_MODEL = os.environ.get("SARVAM_STT_MODEL", "saaras:v4")
DEFAULT_SARVAM_TRANSLATE_MODEL = os.environ.get("SARVAM_TRANSLATE_MODEL", "mayura:v1")

GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
DEFAULT_WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "whisper-large-v3-turbo")

_LANG_SHORT_MAP = {
    "en-in": "en",
    "en-us": "en",
    "en-gb": "en",
    "en": "en",
    "english": "en",
    "hi-in": "hi",
    "hi": "hi",
    "hindi": "hi",
    "te-in": "te",
    "te": "te",
    "telugu": "te",
    "ur": "ur",
    "urdu": "ur",
}

_SARVAM_LANG_CODES = {
    "en": "en-IN",
    "hi": "hi-IN",
    "te": "te-IN",
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
_VIDEO_TAG_RE = re.compile(r"\[VIDEO:[^\]]*\]", flags=re.IGNORECASE)

_WHISPER_COOKING_PROMPT = (
    "Indian cooking recipe: ghee, oil, salt, turmeric, cumin, mustard seeds, curry leaves, "
    "coriander, ginger garlic paste, garam masala, teaspoon, tablespoon, cup, grams, minutes, "
    "thoda sa, swaad anusar, andaaz se."
)

_MIME_BY_EXT = {
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".aac": "audio/aac",
    ".amr": "audio/amr",
    ".webm": "audio/webm",
    ".mp4": "audio/mp4",
}


def short_lang_code(raw_code: Optional[str]) -> Optional[str]:
    """Maps full language tags (e.g. `'en-IN'`, `'Telugu'`) to `'en'`, `'hi'`, `'te'`, or `'ur'`."""
    if not raw_code:
        return None
    return _LANG_SHORT_MAP.get(str(raw_code).strip().lower())


def resolve_stt_provider() -> str:
    """Chooses 'sarvam' or 'groq' based on STT_PROVIDER env var and available API keys."""
    explicit = os.environ.get("STT_PROVIDER", "auto").strip().lower()
    has_sarvam = bool(os.environ.get("SARVAM_API_KEY", "").strip())
    has_groq = bool(os.environ.get("GROQ_API_KEY", "").strip())

    if explicit == "sarvam":
        if not has_sarvam:
            raise RuntimeError("STT_PROVIDER=sarvam but SARVAM_API_KEY is not configured.")
        return "sarvam"
    if explicit == "groq":
        if not has_groq:
            raise RuntimeError("STT_PROVIDER=groq but GROQ_API_KEY is not configured.")
        return "groq"
    if has_sarvam:
        return "sarvam"
    if has_groq:
        return "groq"
    raise RuntimeError("No STT API key configured. Provide SARVAM_API_KEY or GROQ_API_KEY.")


def extract_transcript_text(transcribe_data: dict[str, Any]) -> str:
    """Joins full transcript text from Amazon Transcribe `transcripts` or `audio_segments`."""
    results = transcribe_data.get("results") or {}
    parts: list[str] = []
    for t in results.get("transcripts") or []:
        if isinstance(t, dict) and t.get("transcript"):
            parts.append(str(t["transcript"]))
    if not parts:
        for seg in results.get("audio_segments") or []:
            if isinstance(seg, dict) and seg.get("transcript"):
                parts.append(str(seg["transcript"]))
    return " ".join(parts).strip()


def _build_multipart_body(
    fields: list[tuple[str, str]],
    file_field: str,
    filename: str,
    content_type: str,
    file_bytes: bytes,
) -> tuple[bytes, str]:
    """Encodes form fields and a binary file into a `multipart/form-data` request body."""
    boundary = f"----AndaazSe{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8")
        )
        chunks.append(str(value).encode("utf-8"))
        chunks.append(b"\r\n")

    chunks.append(f"--{boundary}\r\n".encode("utf-8"))
    chunks.append(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'.encode(
            "utf-8"
        )
    )
    chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
    chunks.append(file_bytes)
    chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _http_json(
    url: str,
    *,
    method: str = "GET",
    headers: Optional[dict[str, str]] = None,
    payload: Optional[dict[str, Any]] = None,
    timeout_sec: int = 30,
) -> dict[str, Any]:
    """Performs an HTTP JSON request using stdlib `urllib` (keeps Lambda zip tiny)."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"User-Agent": "AndaazSe/1.0", "Accept": "application/json", **(headers or {})}
    if data is not None and "Content-Type" not in req_headers:
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


# ---------------------------------------------------------------------------
# Sarvam AI (Batch STT for long clips, REST STT for voice clips, Mayura translate)
# ---------------------------------------------------------------------------

def _sarvam_headers(api_key: str) -> dict[str, str]:
    """Returns authentication headers for Sarvam AI REST endpoints."""
    return {"api-subscription-key": api_key}


def _format_sarvam_http_error(exc: urllib.error.HTTPError, api_label: str) -> str:
    """Formats a user-friendly error message from a Sarvam AI HTTP failure response."""
    if exc.code in {401, 403}:
        return "Sarvam AI authentication failed (check SARVAM_API_KEY)."
    if exc.code == 429:
        return "Sarvam AI rate limit reached. Try again shortly."
    detail = ""
    try:
        err_raw = exc.read().decode("utf-8", "replace")
        err_obj = json.loads(err_raw) if err_raw.strip().startswith("{") else {}
        err_inner = err_obj.get("error") if isinstance(err_obj, dict) else None
        msg = err_inner.get("message") if isinstance(err_inner, dict) else err_obj.get("detail")
        if msg:
            detail = f": {str(msg).strip()[:160]}"
    except Exception:
        detail = ""
    return f"{api_label} returned HTTP {exc.code}{detail}"


def _resolve_sarvam_lang(detected_raw: Optional[str], requested: str) -> str:
    """Resolves final language code (`en`/`hi`/`te`), mapping Urdu confusion to Hindi."""
    if requested in {"en", "hi", "te"}:
        return requested
    short = short_lang_code(detected_raw)
    if short in {"en", "hi", "te"}:
        return short
    if short == "ur":
        return "hi"
    return "en"


def call_sarvam_rest_stt(
    audio_bytes: bytes,
    filename: str,
    language: str = "auto",
    mode: str = "transcribe",
) -> dict[str, Any]:
    """Submits a short (<30s) audio clip to Sarvam REST STT."""
    api_key = os.environ.get("SARVAM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY is not configured.")

    ext = Path(filename).suffix.lower() or ".webm"
    mime = _MIME_BY_EXT.get(ext, "application/octet-stream")
    lang_code = _SARVAM_LANG_CODES.get(language, "unknown")
    model = os.environ.get("SARVAM_STT_MODEL", DEFAULT_SARVAM_STT_MODEL)
    safe_mode = mode if mode in {"transcribe", "translate", "verbatim", "translit", "codemix"} else "transcribe"

    body, multipart_ct = _build_multipart_body(
        fields=[
            ("model", model),
            ("language_code", lang_code),
            ("mode", safe_mode),
            ("with_timestamps", "true"),
        ],
        file_field="file",
        filename=Path(filename).name or f"voice{ext}",
        content_type=mime,
        file_bytes=audio_bytes,
    )
    req = urllib.request.Request(
        f"{SARVAM_BASE_URL}/speech-to-text",
        data=body,
        method="POST",
        headers={
            "api-subscription-key": api_key,
            "Content-Type": multipart_ct,
            "User-Agent": "AndaazSe/1.0",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(_format_sarvam_http_error(exc, "Sarvam AI STT")) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError("Could not reach Sarvam AI API.") from exc


def transcribe_short_sarvam(
    audio_bytes: bytes,
    filename: str,
    language: str = "auto",
    mode: str = "transcribe",
) -> tuple[str, str]:
    """Transcribes or translates a short voice clip via Sarvam AI and returns `(text, lang)`."""
    data = call_sarvam_rest_stt(audio_bytes, filename, language=language, mode=mode)
    text = str(data.get("transcript") or "").strip()
    resolved = _resolve_sarvam_lang(data.get("language_code"), language)
    return text, resolved


def sarvam_batch_to_transcribe_json(
    sarvam_data: dict[str, Any],
    job_name: str,
    requested_lang: str = "auto",
) -> tuple[dict[str, Any], str, float]:
    """Converts Sarvam Batch STT JSON (entries + words) into Amazon Transcribe JSON shape."""
    resolved_lang = _resolve_sarvam_lang(sarvam_data.get("language_code"), requested_lang)
    raw_words = sarvam_data.get("words") or []
    entries = (sarvam_data.get("diarized_transcript") or {}).get("entries") or []

    items: list[dict[str, Any]] = []
    audio_segments: list[dict[str, Any]] = []
    full_parts: list[str] = []
    max_end = 0.0

    parsed_words: list[tuple[float, float, str]] = []
    for w in raw_words:
        if not isinstance(w, dict):
            continue
        txt = str(w.get("text") or w.get("word") or "").strip()
        if not txt:
            continue
        try:
            ws = max(0.0, float(w.get("start", 0.0)))
            we = max(ws, float(w.get("end", ws)))
        except (TypeError, ValueError):
            continue
        max_end = max(max_end, we)
        parsed_words.append((ws, we, txt))

    if isinstance(entries, list) and entries:
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            seg_text = str(entry.get("text") or entry.get("transcript") or "").strip()
            if not seg_text:
                continue
            try:
                seg_start = max(0.0, float(entry.get("start", 0.0)))
                seg_end = max(seg_start, float(entry.get("end", seg_start)))
            except (TypeError, ValueError):
                seg_start, seg_end = 0.0, 0.0
            max_end = max(max_end, seg_end)

            seg_words = [
                (ws, we, wt)
                for ws, we, wt in parsed_words
                if ws >= (seg_start - 0.15) and ws <= (seg_end + 0.15)
            ]
            if not seg_words:
                toks = seg_text.split()
                step = max((seg_end - seg_start) / max(len(toks), 1), 0.05)
                seg_words = [
                    (seg_start + i * step, seg_start + (i + 1) * step, tok)
                    for i, tok in enumerate(toks)
                ]

            seg_indices = _append_words_to_items(items, seg_words, confidence="0.93")
            full_parts.append(seg_text)
            audio_segments.append(
                {
                    "id": len(audio_segments),
                    "start_time": f"{seg_start:.2f}",
                    "end_time": f"{seg_end:.2f}",
                    "transcript": seg_text,
                    "items": seg_indices,
                }
            )
    elif parsed_words:
        # Synthesize ~18-word / 1.5s-pause segments when diarized entries are omitted
        buf: list[tuple[float, float, str]] = []
        for w_tuple in parsed_words:
            if buf and ((w_tuple[0] - buf[-1][1]) > 1.5 or len(buf) >= 18):
                _flush_sarvam_word_buf(buf, items, audio_segments, full_parts)
                buf = []
            buf.append(w_tuple)
        if buf:
            _flush_sarvam_word_buf(buf, items, audio_segments, full_parts)
    else:
        plain = str(sarvam_data.get("transcript") or "").strip()
        if plain:
            full_parts.append(plain)
            audio_segments.append(
                {
                    "id": 0,
                    "start_time": "0.00",
                    "end_time": f"{max_end:.2f}",
                    "transcript": plain,
                    "items": [],
                }
            )

    return (
        {
            "jobName": job_name,
            "status": "COMPLETED",
            "results": {
                "language_code": resolved_lang,
                "transcripts": [{"transcript": " ".join(full_parts)}],
                "items": items,
                "audio_segments": audio_segments,
            },
        },
        resolved_lang,
        max_end,
    )


def _append_words_to_items(
    items: list[dict[str, Any]],
    words: list[tuple[float, float, str]],
    *,
    confidence: str,
) -> list[int]:
    """Appends timed words and trailing punctuation in Amazon Transcribe `items` format."""
    indices: list[int] = []
    for ws, we, wt in words:
        trailing = ""
        m = re.search(r"([.,!?;:।]+)$", wt)
        core = wt
        if m and len(core) > len(m.group(1)):
            trailing = m.group(1)
            core = core[: -len(trailing)]

        idx = len(items)
        items.append(
            {
                "start_time": f"{ws:.2f}",
                "end_time": f"{max(we, ws):.2f}",
                "alternatives": [{"confidence": confidence, "content": core}],
                "type": "pronunciation",
            }
        )
        indices.append(idx)

        if trailing:
            p_idx = len(items)
            items.append(
                {
                    "alternatives": [{"confidence": "0.0", "content": trailing}],
                    "type": "punctuation",
                }
            )
            indices.append(p_idx)
    return indices


def _flush_sarvam_word_buf(
    buf: list[tuple[float, float, str]],
    items: list[dict[str, Any]],
    audio_segments: list[dict[str, Any]],
    full_parts: list[str],
) -> None:
    """Converts a buffered group of timed Sarvam words into one `audio_segment`."""
    seg_text = " ".join(wt for _, _, wt in buf).strip()
    if not seg_text:
        return
    seg_start = buf[0][0]
    seg_end = max(seg_start, buf[-1][1])
    seg_indices = _append_words_to_items(items, buf, confidence="0.93")
    full_parts.append(seg_text)
    audio_segments.append(
        {
            "id": len(audio_segments),
            "start_time": f"{seg_start:.2f}",
            "end_time": f"{seg_end:.2f}",
            "transcript": seg_text,
            "items": seg_indices,
        }
    )


def transcribe_long_sarvam(
    audio_bytes: bytes,
    filename: str,
    job_name: str,
    language: str = "auto",
    *,
    poll_timeout_sec: float = 55.0,
) -> tuple[dict[str, Any], str, float]:
    """Runs Sarvam Batch STT REST API (no ffmpeg required) and returns Transcribe JSON."""
    api_key = os.environ.get("SARVAM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY is not configured.")

    headers = _sarvam_headers(api_key)
    safe_name = Path(filename).name or "audio.m4a"
    ext = Path(safe_name).suffix.lower() or ".m4a"
    mime = _MIME_BY_EXT.get(ext, "application/octet-stream")
    model = os.environ.get("SARVAM_STT_MODEL", DEFAULT_SARVAM_STT_MODEL)

    job_params: dict[str, Any] = {
        "model": model,
        "mode": "transcribe",
        "with_diarization": True,
        "timestamp_granularity": "word",
    }
    if language in _SARVAM_LANG_CODES:
        job_params["language_code"] = _SARVAM_LANG_CODES[language]

    try:
        created = _http_json(
            f"{SARVAM_BASE_URL}/speech-to-text/job/v1",
            method="POST",
            headers=headers,
            payload={"job_parameters": job_params},
        )
        job_id = str(created.get("job_id") or "")
        container_type = str(created.get("storage_container_type") or "").strip().lower()
        if not job_id:
            raise RuntimeError("Sarvam Batch STT did not return a job_id.")

        upload_resp = _http_json(
            f"{SARVAM_BASE_URL}/speech-to-text/job/v1/upload-files",
            method="POST",
            headers=headers,
            payload={"job_id": job_id, "files": [safe_name]},
        )
        upload_info = (upload_resp.get("upload_urls") or {}).get(safe_name) or {}
        upload_url = upload_info.get("file_url")
        if not upload_url:
            raise RuntimeError("Sarvam Batch STT did not return an upload file_url.")

        put_headers = {
            "Content-Type": mime,
            "User-Agent": "AndaazSe/1.0",
        }
        if "azure" in container_type or "blob.core.windows.net" in upload_url.lower():
            put_headers["x-ms-blob-type"] = "BlockBlob"

        put_req = urllib.request.Request(
            upload_url,
            data=audio_bytes,
            method="PUT",
            headers=put_headers,
        )
        with urllib.request.urlopen(put_req, timeout=60) as put_resp:
            if put_resp.status >= 400:
                raise RuntimeError(f"Sarvam storage upload failed ({put_resp.status}).")

        _http_json(
            f"{SARVAM_BASE_URL}/speech-to-text/job/v1/{urllib.parse.quote(job_id)}/start",
            method="POST",
            headers=headers,
            payload={},
        )

        deadline = time.monotonic() + poll_timeout_sec
        status_resp: dict[str, Any] = {}
        while time.monotonic() < deadline:
            status_resp = _http_json(
                f"{SARVAM_BASE_URL}/speech-to-text/job/v1/{urllib.parse.quote(job_id)}/status",
                method="GET",
                headers=headers,
            )
            state = str(status_resp.get("job_state") or "").strip().lower()
            if state in {"completed", "partiallycompleted"}:
                break
            if state == "failed":
                raise RuntimeError("Sarvam Batch STT job failed.")
            time.sleep(2.0)
        else:
            raise RuntimeError("Sarvam Batch STT timed out waiting for completion.")

        out_files: list[str] = []
        for detail in status_resp.get("job_details") or []:
            if isinstance(detail, dict):
                for out in detail.get("outputs") or []:
                    if isinstance(out, dict) and out.get("file_name"):
                        out_files.append(str(out["file_name"]))
        target_out = out_files[0] if out_files else "0.json"

        dl_resp = _http_json(
            f"{SARVAM_BASE_URL}/speech-to-text/job/v1/download-files",
            method="POST",
            headers=headers,
            payload={"job_id": job_id, "files": [target_out]},
        )
        dl_info = (dl_resp.get("download_urls") or {}).get(target_out) or {}
        dl_url = dl_info.get("file_url")
        if not dl_url:
            raise RuntimeError("Sarvam Batch STT did not return a download URL.")

        dl_req = urllib.request.Request(dl_url, method="GET", headers={"User-Agent": "AndaazSe/1.0"})
        with urllib.request.urlopen(dl_req, timeout=30) as dl_http:
            sarvam_result = json.loads(dl_http.read().decode("utf-8"))

        return sarvam_batch_to_transcribe_json(sarvam_result, job_name, requested_lang=language)

    except urllib.error.HTTPError as exc:
        raise RuntimeError(_format_sarvam_http_error(exc, "Sarvam AI Batch STT")) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError("Could not reach Sarvam AI Batch API.") from exc


def _detect_sarvam_source_lang(text: str) -> str:
    """Infers Sarvam source language code from Devanagari or Telugu Unicode script presence."""
    has_dev = bool(_DEVANAGARI_RE.search(text))
    has_tel = bool(_TELUGU_RE.search(text))
    if has_dev and not has_tel:
        return "hi-IN"
    if has_tel and not has_dev:
        return "te-IN"
    return "auto"


def translate_with_sarvam(text: str, target_lang: str) -> Optional[str]:
    """Translates cooking text to `en`, `hi`, or `te` using Sarvam Mayura API."""
    api_key = os.environ.get("SARVAM_API_KEY", "").strip()
    target_code = _SARVAM_LANG_CODES.get(target_lang)
    if not api_key or not target_code:
        return None
    cleaned = _VIDEO_TAG_RE.sub("", text or "").strip()
    if not cleaned:
        return None
    source_code = _detect_sarvam_source_lang(cleaned)
    if source_code == target_code:
        return cleaned

    data = _http_json(
        f"{SARVAM_BASE_URL}/translate",
        method="POST",
        headers=_sarvam_headers(api_key),
        payload={
            "input": cleaned[:1000],
            "source_language_code": source_code,
            "target_language_code": target_code,
            "model": os.environ.get("SARVAM_TRANSLATE_MODEL", DEFAULT_SARVAM_TRANSLATE_MODEL),
            "mode": os.environ.get("SARVAM_TRANSLATE_MODE", "modern-colloquial"),
            "enable_preprocessing": True,
        },
        timeout_sec=25,
    )
    translated = str(data.get("translated_text") or "").strip()
    return translated or None


# ---------------------------------------------------------------------------
# Groq Whisper fallback (optional when GROQ_API_KEY is configured)
# ---------------------------------------------------------------------------

def call_groq_whisper_api(
    audio_bytes: bytes,
    filename: str,
    language: Optional[str] = None,
    *,
    include_word_timestamps: bool = True,
    timeout_sec: int = 45,
) -> dict[str, Any]:
    """Calls Groq Whisper `verbose_json` transcription endpoint as an optional STT fallback."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured in Lambda environment.")

    ext = Path(filename).suffix.lower()
    content_type = _MIME_BY_EXT.get(ext, "application/octet-stream")
    whisper_model = os.environ.get("WHISPER_MODEL", DEFAULT_WHISPER_MODEL)

    fields: list[tuple[str, str]] = [
        ("model", whisper_model),
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "segment"),
        ("temperature", "0"),
        ("prompt", _WHISPER_COOKING_PROMPT),
    ]
    if include_word_timestamps:
        fields.append(("timestamp_granularities[]", "word"))
    if language in {"en", "hi", "te"}:
        fields.append(("language", language))

    body, multipart_ct = _build_multipart_body(
        fields=fields,
        file_field="file",
        filename=Path(filename).name or "audio.m4a",
        content_type=content_type,
        file_bytes=audio_bytes,
    )
    req = urllib.request.Request(
        GROQ_TRANSCRIPTION_URL,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": multipart_ct,
            "User-Agent": "AndaazSe/1.0",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise RuntimeError("Groq Whisper authentication failed (check GROQ_API_KEY).") from exc
        if exc.code == 429:
            raise RuntimeError("Groq Whisper free-tier rate limit reached. Try again shortly.") from exc
        if exc.code == 413:
            raise RuntimeError("Audio file exceeds Whisper API size limit.") from exc
        raise RuntimeError(f"Groq Whisper API returned HTTP {exc.code}.") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError("Could not reach Groq Whisper API.") from exc


def transcribe_bytes_with_groq(
    audio_bytes: bytes,
    filename: str,
    lang_choice: str = "auto",
    *,
    include_word_timestamps: bool = True,
) -> tuple[dict[str, Any], Optional[str]]:
    """Transcribes audio bytes with Groq Whisper, re-running in Hindi if Urdu is auto-detected."""
    hint_lang = lang_choice if lang_choice in {"en", "hi", "te"} else None
    groq_data = call_groq_whisper_api(
        audio_bytes,
        filename,
        language=hint_lang,
        include_word_timestamps=include_word_timestamps,
    )
    detected = short_lang_code(groq_data.get("language"))
    if hint_lang is None and detected == "ur":
        groq_data = call_groq_whisper_api(
            audio_bytes,
            filename,
            language="hi",
            include_word_timestamps=include_word_timestamps,
        )
        detected = "hi"
    resolved_lang = hint_lang or (detected if detected in {"en", "hi", "te"} else None)
    return groq_data, resolved_lang


def _logprob_to_confidence(avg_logprob: Any) -> float:
    """Converts Whisper segment `avg_logprob` into an approximate `[0.15, 0.99]` confidence."""
    if avg_logprob is None:
        return 0.88
    try:
        val = float(avg_logprob)
        prob = math.exp(max(-4.0, min(0.0, val)))
        return round(max(0.15, min(0.99, prob)), 4)
    except (TypeError, ValueError):
        return 0.85


def groq_verbose_to_transcribe_json(
    groq_data: dict[str, Any],
    job_name: str,
    resolved_lang: Optional[str] = None,
) -> dict[str, Any]:
    """Normalizes Groq Whisper `verbose_json` output into Amazon Transcribe JSON format."""
    raw_segments = groq_data.get("segments") or []
    raw_words = groq_data.get("words") or []

    active_segments = [
        seg
        for seg in raw_segments
        if isinstance(seg, dict)
        and (seg.get("text") or "").strip()
        and float(seg.get("no_speech_prob") or 0.0) < 0.90
    ]

    items: list[dict[str, Any]] = []
    audio_segments: list[dict[str, Any]] = []
    full_parts: list[str] = []

    parsed_words: list[tuple[float, float, str]] = []
    for w in raw_words:
        if not isinstance(w, dict):
            continue
        w_txt = str(w.get("word") or "").strip()
        if not w_txt:
            continue
        try:
            ws = max(0.0, float(w.get("start", 0.0)))
            we = max(ws, float(w.get("end", ws)))
        except (TypeError, ValueError):
            continue
        parsed_words.append((ws, we, w_txt))

    for seg in active_segments:
        seg_text = str(seg.get("text") or "").strip()
        if not seg_text:
            continue
        try:
            seg_start = max(0.0, float(seg.get("start", 0.0)))
            seg_end = max(seg_start, float(seg.get("end", seg_start)))
        except (TypeError, ValueError):
            seg_start, seg_end = 0.0, 0.0

        seg_conf = _logprob_to_confidence(seg.get("avg_logprob"))
        seg_words = [
            (ws, we, wt)
            for ws, we, wt in parsed_words
            if ws >= (seg_start - 0.15) and ws <= (seg_end + 0.15)
        ]
        if not seg_words:
            split_tokens = seg_text.split()
            step = max((seg_end - seg_start) / max(len(split_tokens), 1), 0.05)
            seg_words = [
                (seg_start + i * step, seg_start + (i + 1) * step, tok)
                for i, tok in enumerate(split_tokens)
            ]

        seg_item_indices = _append_words_to_items(items, seg_words, confidence=f"{seg_conf:.4f}")
        full_parts.append(seg_text)
        audio_segments.append(
            {
                "id": len(audio_segments),
                "start_time": f"{seg_start:.2f}",
                "end_time": f"{seg_end:.2f}",
                "transcript": seg_text,
                "items": seg_item_indices,
            }
        )

    if not full_parts and groq_data.get("text") and not raw_segments:
        fallback_text = str(groq_data["text"]).strip()
        if fallback_text:
            full_parts.append(fallback_text)
            dur = float(groq_data.get("duration") or 0.0)
            audio_segments.append(
                {
                    "id": 0,
                    "start_time": "0.00",
                    "end_time": f"{max(0.0, dur):.2f}",
                    "transcript": fallback_text,
                    "items": [],
                }
            )

    results_obj: dict[str, Any] = {
        "transcripts": [{"transcript": " ".join(full_parts)}],
        "items": items,
        "audio_segments": audio_segments,
    }
    if resolved_lang:
        results_obj["language_code"] = resolved_lang

    return {
        "jobName": job_name,
        "status": "COMPLETED",
        "results": results_obj,
    }
