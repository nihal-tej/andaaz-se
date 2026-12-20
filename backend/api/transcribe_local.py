from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

MAX_DURATION_SEC = float(os.environ.get("MAX_DURATION_SEC", "360"))  # 6 minutes

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
}

ALLOWED_LANGUAGE_CHOICES = {"auto", *SUPPORTED_LANGUAGES.keys()}

LANGUAGE_PROMPTS: dict[str, str] = {
    "en": (
        "Indian cooking recipe: ghee, oil, salt, turmeric, red chilli powder, cumin, "
        "mustard seeds, curry leaves, coriander, ginger garlic paste, garam masala, "
        "teaspoon, tablespoon, cup, grams, minutes."
    ),
    "hi": (
        "भारतीय खाना पकाने की रेसिपी: घी, तेल, नमक, हल्दी, लाल मिर्च, धनिया, जीरा, "
        "अदरक लहसुन, प्याज, टमाटर, कड़ाही, चम्मच, कप, किलो, ग्राम, थोड़ा सा, स्वाद अनुसार, मिनट।"
    ),
    "te": (
        "తెలుగు వంట రెసిపీ: నూనె, నెయ్యి, ఉప్పు, పసుపు, కారం, ధనియాల పొడి, జీలకర్ర, ఆవాలు, "
        "కరివేపాకు, కొత్తిమీర, అల్లం వెల్లుల్లి, ఉల్లిపాయ, టమాటా, కొంచెం, స్పూన్, కప్పు, నిమిషాలు."
    ),
}


def _find_whisper_model() -> Path | None:
    env_path = os.environ.get("WHISPER_MODEL_PATH")
    cache = Path.home() / ".cache" / "whisper"
    local_dir = Path(__file__).resolve().parents[2] / "local_data"
    candidates = [
        Path(env_path) if env_path else None,
        cache / "ggml-large-v3-turbo-q5_0.bin",
        cache / "ggml-medium.bin",
        cache / "ggml-small.bin",
        cache / "ggml-base.bin",
        local_dir / "ggml-large-v3-turbo-q5_0.bin",
        local_dir / "ggml-base.bin",
    ]
    for p in candidates:
        if p and p.is_file():
            return p
    return None


def get_audio_duration(media_path: Path) -> float | None:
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


def _run_whisper_cli(
    whisper_bin: str,
    model_path: Path,
    wav_path: Path,
    out_prefix: Path,
    lang: str,
) -> dict[str, Any]:
    cmd = [
        whisper_bin,
        "-m",
        str(model_path),
        "-f",
        str(wav_path),
        "-l",
        lang,
        "-mc",
        "0",
        "-ojf",
        "-of",
        str(out_prefix),
    ]
    if lang in LANGUAGE_PROMPTS:
        cmd.extend(["--prompt", LANGUAGE_PROMPTS[lang]])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "Whisper failed.").strip()
        raise RuntimeError(f"Whisper transcription failed: {err.splitlines()[-1]}")

    out_file = out_prefix.with_suffix(".json")
    # Decode raw bytes with errors="replace" so split multi-byte Hindi/Telugu BPE tokens never crash
    raw_text = out_file.read_bytes().decode("utf-8", errors="replace")
    return json.loads(raw_text, strict=False)


def transcribe_audio_to_aws_json(
    media_path: Path,
    job_name: str,
    language: str = "auto",
) -> tuple[dict[str, Any], str]:
    """
    Extracts audio from any audio or video file, runs local whisper-cli restricted
    to English, Hindi, and Telugu, and returns (transcribe_json, resolved_lang_code).
    """
    lang = (language or "auto").strip().lower()
    if lang not in ALLOWED_LANGUAGE_CHOICES:
        raise ValueError(
            "Unsupported language. Only English (en), Hindi (hi), and Telugu (te) are supported."
        )

    duration = get_audio_duration(media_path)
    if duration is not None and duration > MAX_DURATION_SEC:
        raise ValueError(
            f"Clip is {duration:.0f}s long. Please keep audio/video under {int(MAX_DURATION_SEC // 60)} minutes."
        )

    whisper_bin = shutil.which("whisper-cli") or shutil.which("whisper-cpp")
    ffmpeg_bin = shutil.which("ffmpeg")
    model_path = _find_whisper_model()

    if not whisper_bin or not ffmpeg_bin or not model_path:
        raise RuntimeError(
            "Local transcription needs whisper-cpp, ffmpeg, and a GGML model in ~/.cache/whisper/."
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        wav_path = tmp_dir / "audio.wav"

        # -vn skips video decoding so both audio and video files convert quickly to 16kHz mono WAV
        ff = subprocess.run(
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
                str(wav_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if ff.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size < 100:
            err_tail = (ff.stderr or "").strip().splitlines()
            detail = err_tail[-1] if err_tail else "No audio track found in the uploaded file."
            raise RuntimeError(f"Could not extract audio from media file: {detail}")

        raw = _run_whisper_cli(whisper_bin, model_path, wav_path, tmp_dir / "out", lang)
        detected = (raw.get("result", {}).get("language") or lang).strip().lower()

        if lang == "auto":
            if detected == "ur":
                raw = _run_whisper_cli(whisper_bin, model_path, wav_path, tmp_dir / "out_hi", "hi")
                detected = "hi"
            elif detected not in SUPPORTED_LANGUAGES:
                raise ValueError(
                    f"Detected language '{detected}', but Andaaz Se only supports English, Hindi, and Telugu. "
                    "Select English, Hindi, or Telugu manually and retry."
                )
            resolved_lang = detected
        else:
            resolved_lang = lang

    return _whisper_cpp_to_transcribe(raw, job_name), resolved_lang


def _whisper_cpp_to_transcribe(raw: dict[str, Any], job_name: str) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    audio_segments: list[dict[str, Any]] = []
    full_parts: list[str] = []

    for seg in raw.get("transcription", []):
        seg_text = (seg.get("text") or "").replace("\ufffd", "").strip()
        if not seg_text:
            continue

        seg_start = seg.get("offsets", {}).get("from", 0) / 1000.0
        seg_end = seg.get("offsets", {}).get("to", 0) / 1000.0
        seg_item_indices: list[int] = []

        words: list[dict[str, Any]] = []
        token_confs: list[float] = []
        for tok in seg.get("tokens", []):
            txt = tok.get("text", "")
            if not txt or txt.startswith("[_"):
                continue
            t_start = tok.get("offsets", {}).get("from", int(seg_start * 1000)) / 1000.0
            t_end = tok.get("offsets", {}).get("to", int(seg_end * 1000)) / 1000.0
            conf = float(tok.get("p", 0.9))
            token_confs.append(conf)

            if txt[0].isspace() or not words:
                cleaned = txt.strip()
                if cleaned:
                    words.append({"text": cleaned, "start": t_start, "end": t_end, "confs": [conf]})
            else:
                cleaned = txt.strip()
                if cleaned:
                    words[-1]["text"] += cleaned
                words[-1]["end"] = max(words[-1]["end"], t_end)
                words[-1]["confs"].append(conf)

        # If Indic BPE tokens split multi-byte UTF-8 chars (producing '\ufffd'), use clean seg_text words
        if not words or any("\ufffd" in w["text"] for w in words):
            split_words = seg_text.split()
            avg_seg_conf = (sum(token_confs) / len(token_confs)) if token_confs else 0.85
            step = max((seg_end - seg_start) / max(len(split_words), 1), 0.05)
            words = [
                {
                    "text": w_txt,
                    "start": seg_start + i * step,
                    "end": seg_start + (i + 1) * step,
                    "confs": [avg_seg_conf],
                }
                for i, w_txt in enumerate(split_words)
            ]

        for w in words:
            trailing = ""
            m = re.search(r"([.,!?;:।]+)$", w["text"])
            core = w["text"]
            if m and len(core) > len(m.group(1)):
                trailing = m.group(1)
                core = core[: -len(trailing)]

            avg_conf = sum(w["confs"]) / len(w["confs"])
            idx = len(items)
            items.append(
                {
                    "start_time": f"{w['start']:.2f}",
                    "end_time": f"{max(w['end'], w['start']):.2f}",
                    "alternatives": [{"confidence": f"{avg_conf:.4f}", "content": core}],
                    "type": "pronunciation",
                }
            )
            seg_item_indices.append(idx)

            if trailing:
                p_idx = len(items)
                items.append(
                    {
                        "alternatives": [{"confidence": "0.0", "content": trailing}],
                        "type": "punctuation",
                    }
                )
                seg_item_indices.append(p_idx)

        seg_id = len(audio_segments)
        full_parts.append(seg_text)
        audio_segments.append(
            {
                "id": seg_id,
                "start_time": f"{seg_start:.2f}",
                "end_time": f"{seg_end:.2f}",
                "transcript": seg_text,
                "items": seg_item_indices,
            }
        )

    return {
        "jobName": job_name,
        "status": "COMPLETED",
        "results": {
            "transcripts": [{"transcript": " ".join(full_parts)}],
            "items": items,
            "audio_segments": audio_segments,
        },
    }