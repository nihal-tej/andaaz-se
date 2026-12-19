from __future__ import annotations

import json
import mimetypes
import os
import re
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agent.extract import extract_and_verify
from agent.schema import AnswerSubmission, Recipe
from agent.verify import apply_family_answer
from api.transcribe_local import (
    ALLOWED_LANGUAGE_CHOICES,
    SUPPORTED_LANGUAGES,
    transcribe_audio_to_aws_json,
)
from api.youtube_local import download_youtube_audio, extract_youtube_id

BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent
DATA_DIR = ROOT_DIR / "local_data"
AUDIO_DIR = DATA_DIR / "audio"
RECIPES_DIR = DATA_DIR / "recipes"
FRONTEND_DIR = ROOT_DIR / "frontend"

AUDIO_DIR.mkdir(parents=True, exist_ok=True)
RECIPES_DIR.mkdir(parents=True, exist_ok=True)

MAX_MEDIA_MB = int(os.environ.get("MAX_UPLOAD_MB", "200"))
MAX_MEDIA_BYTES = MAX_MEDIA_MB * 1024 * 1024

NOT_RECIPE_MESSAGE = (
    "This does not appear to be a recipe video or audio. Please upload a recipe video."
)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".3gp"}
MEDIA_MIME_OVERRIDES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".aac": "audio/aac",
}

# Broad cooking/kitchen terms across English, Hindi (Latin + Devanagari), and Telugu (Latin + Telugu)
_COOKING_TERMS_ASCII = {
    # English
    "recipe", "cook", "cooking", "ingredient", "ingredients", "kitchen", "dish",
    "oil", "ghee", "butter", "salt", "sugar", "water", "milk", "cream", "curd", "yogurt",
    "pan", "pot", "kadhai", "kadai", "tawa", "stove", "oven", "flame", "heat", "cooker",
    "boil", "fry", "roast", "bake", "simmer", "stir", "mix", "chop", "slice", "grate",
    "grind", "paste", "blend", "marinate", "saute", "garnish", "serve", "soak", "peel",
    "masala", "spice", "spices", "turmeric", "chilli", "chili", "pepper", "cumin",
    "mustard", "coriander", "cardamom", "cinnamon", "clove", "garlic", "ginger",
    "onion", "tomato", "potato", "carrot", "rice", "flour", "wheat", "dal", "lentil",
    "chicken", "mutton", "fish", "egg", "paneer", "tofu", "curry", "chutney", "halwa",
    "biryani", "pulao", "dosa", "idli", "sambar", "rasam", "roti", "chapati", "paratha",
    "soup", "salad", "sauce", "gravy", "batter", "dough", "tadka", "temper",
    "spoon", "teaspoon", "tablespoon", "tsp", "tbsp", "cup", "cups", "gram", "grams",
    "kilo", "kg", "litre", "liter", "pinch", "taste", "minutes",
    # Hindi / Hinglish
    "tel", "namak", "cheeni", "chini", "paani", "pani", "doodh", "dudh", "haldi",
    "mirch", "mirchi", "dhaniya", "jeera", "adrak", "lahsun", "lehsun", "pyaaz", "pyaz",
    "tamatar", "chawal", "atta", "aata", "maida", "besan", "dahi", "gajar", "aloo",
    "gobhi", "matar", "palak", "elaichi", "chammach", "chamach", "katori", "swad",
    "pakao", "paka", "bhoono", "bhuno", "dalo", "daalo", "milao", "ubalo", "garam",
    "aanch", "sabzi", "sabji", "kheer", "pakoda", "khana", "banate", "banayenge",
    # Telugu / Tenglish
    "nune", "noone", "neyyi", "uppu", "pasupu", "karam", "kaaram", "dhaniyala",
    "jeelakarra", "aavalu", "karivepaku", "kothimeera", "allam", "vellulli",
    "ullipaya", "tamata", "biyyam", "pindi", "perugu", "paalu", "neellu",
    "koora", "kura", "pulusu", "pappu", "charu", "pachadi", "podi", "koncham",
    "konchem", "ruchiki", "veyandi", "vesukondi", "kalapandi", "udikinchandi",
    "vepandi", "mariginchandi", "manta", "vanta", "chesukondi",
}

_COOKING_TERMS_INDIC = (
    # Hindi (Devanagari)
    "तेल", "घी", "नमक", "चीनी", "पानी", "दूध", "हल्दी", "मिर्च", "धनिया", "जीरा",
    "अदरक", "लहसुन", "प्याज", "टमाटर", "चावल", "आटा", "मैदा", "बेसन", "दही",
    "पनीर", "आलू", "गाजर", "मसाला", "चम्मच", "कटोरी", "कप", "किलो", "ग्राम",
    "स्वाद", "पका", "भून", "डाल", "मिला", "उबाल", "गरम", "आंच", "कड़ाही", "तवा",
    "तड़का", "सब्जी", "रोटी", "हलवा", "रेसिपी", "खाना", "इलायची",
    # Telugu (Telugu script)
    "నూనె", "నెయ్యి", "ఉప్పు", "పసుపు", "కారం", "ధనియ", "జీలకర్ర", "ఆవాలు",
    "కరివేపాకు", "కొత్తిమీర", "అల్లం", "వెల్లుల్లి", "ఉల్లిపాయ", "టమాటా", "బియ్యం",
    "పిండి", "పెరుగు", "పాలు", "నీళ్ళు", "నీళ్లు", "కూర", "పులుసు", "పప్పు", "చారు",
    "పచ్చడి", "పొడి", "మసాలా", "కొంచెం", "రుచికి", "వేయండి", "వేసుకోండి", "కలపండి",
    "ఉడికించండి", "వేపండి", "మంట", "వంట", "రెసిపీ", "స్పూన్", "కప్పు", "నిమిషా",
)

_ASCII_WORD_RE = re.compile(r"[a-zA-Z]+")

PROVIDER = os.environ.get("MODEL_PROVIDER", "ollama").lower()
MODEL_ID = (
    os.environ.get("OLLAMA_MODEL", "llama3.2")
    if PROVIDER == "ollama"
    else os.environ.get("MODEL_ID", "")
)

app = FastAPI(title="Andaaz Se Local API")

DEMO_TRANSCRIBE_JSON: dict[str, Any] = {
    "jobName": "demo-gajar-halwa",
    "status": "COMPLETED",
    "results": {
        "transcripts": [
            {
                "transcript": (
                    "Aaj hum gajar ka halwa bana rahe hain. "
                    "Kadhai mein thoda sa ghee dalo aur garam karo. "
                    "Ab ek kilo grated carrots dalkar achhe se bhoono jab tak color change ho jaye. "
                    "Phir aadha litre doodh dalo aur slow flame par pakao jab tak doodh sookh jaye. "
                    "Last mein koncham elaichi powder aur cheeni swad anusaar milao."
                )
            }
        ],
        "items": [
            {"start_time": "0.40", "end_time": "1.20", "alternatives": [{"confidence": "0.97", "content": "Aaj"}], "type": "pronunciation"},
            {"start_time": "1.20", "end_time": "2.10", "alternatives": [{"confidence": "0.96", "content": "hum"}], "type": "pronunciation"},
            {"start_time": "2.10", "end_time": "3.00", "alternatives": [{"confidence": "0.98", "content": "gajar"}], "type": "pronunciation"},
            {"start_time": "3.00", "end_time": "3.40", "alternatives": [{"confidence": "0.99", "content": "ka"}], "type": "pronunciation"},
            {"start_time": "3.40", "end_time": "4.20", "alternatives": [{"confidence": "0.98", "content": "halwa"}], "type": "pronunciation"},
            {"start_time": "4.80", "end_time": "5.40", "alternatives": [{"confidence": "0.95", "content": "Kadhai"}], "type": "pronunciation"},
            {"start_time": "5.40", "end_time": "6.00", "alternatives": [{"confidence": "0.96", "content": "mein"}], "type": "pronunciation"},
            {"start_time": "6.00", "end_time": "6.80", "alternatives": [{"confidence": "0.95", "content": "thoda"}], "type": "pronunciation"},
            {"start_time": "6.80", "end_time": "7.10", "alternatives": [{"confidence": "0.94", "content": "sa"}], "type": "pronunciation"},
            {"start_time": "7.10", "end_time": "8.00", "alternatives": [{"confidence": "0.98", "content": "ghee"}], "type": "pronunciation"},
            {"start_time": "9.10", "end_time": "9.50", "alternatives": [{"confidence": "0.99", "content": "ek"}], "type": "pronunciation"},
            {"start_time": "9.50", "end_time": "10.10", "alternatives": [{"confidence": "0.99", "content": "kilo"}], "type": "pronunciation"},
            {"start_time": "10.10", "end_time": "10.80", "alternatives": [{"confidence": "0.97", "content": "grated"}], "type": "pronunciation"},
            {"start_time": "10.80", "end_time": "11.60", "alternatives": [{"confidence": "0.98", "content": "carrots"}], "type": "pronunciation"},
            {"start_time": "16.20", "end_time": "16.80", "alternatives": [{"confidence": "0.96", "content": "aadha"}], "type": "pronunciation"},
            {"start_time": "16.80", "end_time": "17.40", "alternatives": [{"confidence": "0.97", "content": "litre"}], "type": "pronunciation"},
            {"start_time": "17.40", "end_time": "18.10", "alternatives": [{"confidence": "0.98", "content": "doodh"}], "type": "pronunciation"},
            {"start_time": "25.00", "end_time": "25.70", "alternatives": [{"confidence": "0.62", "content": "koncham"}], "type": "pronunciation"},
            {"start_time": "25.70", "end_time": "26.50", "alternatives": [{"confidence": "0.65", "content": "elaichi"}], "type": "pronunciation"},
            {"start_time": "26.50", "end_time": "27.20", "alternatives": [{"confidence": "0.95", "content": "powder"}], "type": "pronunciation"},
            {"start_time": "27.50", "end_time": "28.30", "alternatives": [{"confidence": "0.96", "content": "cheeni"}], "type": "pronunciation"},
        ],
        "audio_segments": [
            {"id": 0, "start_time": "0.40", "end_time": "4.50", "transcript": "Aaj hum gajar ka halwa bana rahe hain.", "items": [0, 1, 2, 3, 4]},
            {"id": 1, "start_time": "4.80", "end_time": "8.60", "transcript": "Kadhai mein thoda sa ghee dalo aur garam karo.", "items": [5, 6, 7, 8, 9]},
            {"id": 2, "start_time": "9.10", "end_time": "15.50", "transcript": "Ab ek kilo grated carrots dalkar achhe se bhoono jab tak color change ho jaye.", "items": [10, 11, 12, 13]},
            {"id": 3, "start_time": "16.20", "end_time": "24.20", "transcript": "Phir aadha litre doodh dalo aur slow flame par pakao jab tak doodh sookh jaye.", "items": [14, 15, 16]},
            {"id": 4, "start_time": "25.00", "end_time": "30.00", "transcript": "Last mein koncham elaichi powder aur cheeni swad anusaar milao.", "items": [17, 18, 19, 20]},
        ],
    },
}


def _recipe_path(recipe_id: str) -> Path:
    return RECIPES_DIR / f"{recipe_id}.json"


def _meta_path(recipe_id: str) -> Path:
    return RECIPES_DIR / f"{recipe_id}.meta.json"


def _save_meta(recipe_id: str, meta: dict[str, Any]) -> None:
    _meta_path(recipe_id).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _load_meta(recipe_id: str) -> dict[str, Any]:
    path = _meta_path(recipe_id)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _update_meta(recipe_id: str, updates: dict[str, Any]) -> None:
    meta = _load_meta(recipe_id)
    meta.update(updates)
    _save_meta(recipe_id, meta)


def _save_recipe(recipe: Recipe) -> None:
    _recipe_path(recipe.recipeId).write_text(
        json.dumps(recipe.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _load_recipe(recipe_id: str) -> Recipe:
    path = _recipe_path(recipe_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Recipe '{recipe_id}' not found.")
    return Recipe.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _media_file_for(recipe: Recipe) -> Optional[Path]:
    if not recipe.audioKey or recipe.audioKey.startswith("demo/"):
        return None
    candidate = AUDIO_DIR / Path(recipe.audioKey).name
    return candidate if candidate.is_file() else None


def _media_type_for(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    return "video" if path.suffix.lower() in VIDEO_EXTENSIONS else "audio"


def _extract_transcript_text(transcribe_data: dict[str, Any]) -> str:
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


def _count_cooking_signals(text: str) -> int:
    if not text:
        return 0
    hits = 0
    words = {w.lower() for w in _ASCII_WORD_RE.findall(text)}
    hits += len(words & _COOKING_TERMS_ASCII)
    for term in _COOKING_TERMS_INDIC:
        if term in text:
            hits += 1
    return hits


def _save_not_recipe(recipe_id: str, audio_key: str, detail: str = NOT_RECIPE_MESSAGE) -> None:
    _update_meta(recipe_id, {"notRecipe": True})
    _save_recipe(
        Recipe(
            recipeId=recipe_id,
            status="FAILED",
            title="Not a Recipe Video",
            audioKey=audio_key,
            errorMessage=detail,
        )
    )


async def _save_upload_chunked(upload: UploadFile, dest: Path) -> None:
    written = 0
    try:
        with dest.open("wb") as fh:
            while chunk := await upload.read(1024 * 1024):
                written += len(chunk)
                if written > MAX_MEDIA_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {MAX_MEDIA_MB} MB limit.",
                    )
                fh.write(chunk)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise


def _serialize_recipe(recipe: Recipe) -> dict[str, Any]:
    data = recipe.model_dump(mode="json")
    meta = _load_meta(recipe.recipeId)
    media_path = _media_file_for(recipe)
    has_media = media_path is not None
    lang_code = meta.get("language")
    data["hasAudio"] = has_media
    data["audioUrl"] = f"/api/audio/{recipe.recipeId}" if has_media else None
    data["mediaType"] = _media_type_for(media_path)
    data["youtubeUrl"] = meta.get("youtubeUrl")
    data["sourceTitle"] = meta.get("sourceTitle")
    data["language"] = lang_code
    data["languageLabel"] = SUPPORTED_LANGUAGES.get(lang_code) if lang_code else None
    data["notRecipe"] = bool(meta.get("notRecipe", False))
    return data


def _run_pipeline_sync(
    recipe_id: str,
    audio_key: str,
    media_path: Optional[Path],
    transcribe_data: Optional[dict[str, Any]],
    youtube_url: Optional[str] = None,
    language: str = "auto",
) -> None:
    try:
        source_title = ""
        if youtube_url:
            _save_recipe(
                Recipe(
                    recipeId=recipe_id,
                    status="UPLOADING",
                    title="Downloading YouTube audio...",
                    audioKey=audio_key,
                )
            )
            media_path, source_title, canonical_url = download_youtube_audio(
                youtube_url, AUDIO_DIR, recipe_id
            )
            audio_key = f"uploads/{media_path.name}"
            _update_meta(recipe_id, {"youtubeUrl": canonical_url, "sourceTitle": source_title})

        if transcribe_data is None:
            if media_path is None:
                raise ValueError("No audio/video file, YouTube link, or transcript provided.")
            _save_recipe(
                Recipe(
                    recipeId=recipe_id,
                    status="TRANSCRIBING",
                    title="Transcribing audio...",
                    audioKey=audio_key,
                )
            )
            transcribe_data, resolved_lang = transcribe_audio_to_aws_json(
                media_path, job_name=recipe_id, language=language
            )
            _update_meta(recipe_id, {"language": resolved_lang})

        # Guard 1: Reject silent / music-only / near-empty clips before calling the LLM
        full_text = _extract_transcript_text(transcribe_data)
        if len(full_text.split()) < 5:
            _save_not_recipe(
                recipe_id,
                audio_key,
                "No spoken recipe instructions were detected in this clip. Please upload a recipe video.",
            )
            return

        _save_recipe(
            Recipe(
                recipeId=recipe_id,
                status="EXTRACTING",
                title="Extracting & grounding recipe...",
                audioKey=audio_key,
            )
        )

        os.environ["MODEL_PROVIDER"] = PROVIDER
        if PROVIDER == "ollama":
            os.environ["OLLAMA_MODEL"] = MODEL_ID

        result = extract_and_verify(
            transcribe_data,
            recipe_id=recipe_id,
            audio_key=audio_key,
            model_id=MODEL_ID,
        )
        verified_recipe: Recipe = result.recipe if hasattr(result, "recipe") else result

        # Guard 2: Catch non-recipe videos via LLM isCookingAudio flag, empty extraction, or zero cooking signals
        cooking_hits = _count_cooking_signals(f"{source_title} {full_text}")
        err_lower = (verified_recipe.errorMessage or "").lower()
        flagged_by_model = verified_recipe.status == "FAILED" and any(
            kw in err_lower for kw in ("cooking", "recipe", "food", "not a")
        )
        empty_extraction = (
            len(verified_recipe.ingredients) == 0 and len(verified_recipe.steps) == 0
        )
        no_cooking_signals = cooking_hits == 0

        if flagged_by_model or empty_extraction or no_cooking_signals:
            _save_not_recipe(recipe_id, audio_key, NOT_RECIPE_MESSAGE)
            return

        _update_meta(recipe_id, {"notRecipe": False})
        _save_recipe(verified_recipe)
    except Exception as exc:
        _save_recipe(
            Recipe(
                recipeId=recipe_id,
                status="FAILED",
                title="Processing failed",
                audioKey=audio_key,
                errorMessage=str(exc),
            )
        )


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "provider": PROVIDER,
        "model": MODEL_ID,
        "languages": list(SUPPORTED_LANGUAGES.keys()),
    }


@app.get("/api/recipes")
def list_recipes() -> list[dict[str, Any]]:
    files = sorted(
        (p for p in RECIPES_DIR.glob("*.json") if not p.name.endswith(".meta.json")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    out = []
    for p in files[:30]:
        try:
            r = Recipe.model_validate(json.loads(p.read_text(encoding="utf-8")))
            meta = _load_meta(r.recipeId)
            label = (
                r.title
                if r.title != "Untitled Recipe"
                else (meta.get("sourceTitle") or r.title)
            )
            out.append(
                {
                    "recipeId": r.recipeId,
                    "title": label,
                    "status": r.status,
                    "questionCount": sum(1 for q in r.questions if not q.answer),
                }
            )
        except Exception:
            continue
    return out


@app.post("/api/recipes")
async def create_recipe(
    background_tasks: BackgroundTasks,
    media: Optional[UploadFile] = File(default=None),
    audio: Optional[UploadFile] = File(default=None),
    transcript: Optional[UploadFile] = File(default=None),
    youtube_url: Optional[str] = Form(default=None),
    language: str = Form(default="auto"),
    use_demo: bool = Form(default=False),
) -> dict[str, Any]:
    lang_clean = (language or "auto").strip().lower()
    if lang_clean not in ALLOWED_LANGUAGE_CHOICES:
        raise HTTPException(
            status_code=400,
            detail="Only English (en), Hindi (hi), and Telugu (te) are supported.",
        )

    upload_file = media or audio
    yt_clean = (youtube_url or "").strip() or None
    if not use_demo and not yt_clean and upload_file is None and transcript is None:
        raise HTTPException(
            status_code=400,
            detail="Paste a YouTube link, upload an audio/video clip (or optional Transcribe JSON), or run the demo.",
        )

    if yt_clean and not extract_youtube_id(yt_clean):
        raise HTTPException(
            status_code=400,
            detail="Invalid YouTube link. Paste a valid youtube.com/watch?v=... or youtu.be/... URL.",
        )

    recipe_id = uuid.uuid4().hex[:10]
    media_path: Optional[Path] = None
    audio_key = f"demo/{recipe_id}"
    transcribe_data: Optional[dict[str, Any]] = None

    if yt_clean:
        audio_key = f"uploads/{recipe_id}.m4a"
        _update_meta(recipe_id, {"youtubeUrl": yt_clean})
    elif upload_file is not None and upload_file.filename:
        ext = Path(upload_file.filename).suffix.lower() or ".mp4"
        saved_name = f"{recipe_id}{ext}"
        media_path = AUDIO_DIR / saved_name
        await _save_upload_chunked(upload_file, media_path)
        audio_key = f"uploads/{saved_name}"

    if use_demo:
        transcribe_data = DEMO_TRANSCRIBE_JSON
    elif transcript is not None and transcript.filename and not yt_clean:
        try:
            raw_bytes = await transcript.read()
            transcribe_data = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid Transcribe JSON: {exc}")

    if lang_clean in SUPPORTED_LANGUAGES:
        _update_meta(recipe_id, {"language": lang_clean})

    if yt_clean:
        init_status = "UPLOADING"
        init_title = "Downloading YouTube audio..."
    elif transcribe_data is None:
        init_status = "TRANSCRIBING"
        init_title = "Transcribing audio..."
    else:
        init_status = "EXTRACTING"
        init_title = "Extracting & grounding recipe..."

    initial = Recipe(
        recipeId=recipe_id,
        status=init_status,
        title=init_title,
        audioKey=audio_key,
    )
    _save_recipe(initial)
    background_tasks.add_task(
        _run_pipeline_sync,
        recipe_id,
        audio_key,
        media_path,
        transcribe_data,
        yt_clean,
        lang_clean,
    )
    return _serialize_recipe(initial)


@app.get("/api/recipes/{recipe_id}")
def get_recipe(recipe_id: str) -> dict[str, Any]:
    return _serialize_recipe(_load_recipe(recipe_id))


@app.post("/api/recipes/{recipe_id}/answers")
def submit_answer(recipe_id: str, payload: AnswerSubmission) -> dict[str, Any]:
    recipe = _load_recipe(recipe_id)
    try:
        updated = apply_family_answer(recipe, payload.questionId, payload.answer)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _save_recipe(updated)
    return _serialize_recipe(updated)


@app.get("/api/audio/{recipe_id}")
def get_media(recipe_id: str) -> FileResponse:
    recipe = _load_recipe(recipe_id)
    path = _media_file_for(recipe)
    if path is None:
        raise HTTPException(status_code=404, detail="No media file attached to this recipe.")
    ext = path.suffix.lower()
    media_type = (
        MEDIA_MIME_OVERRIDES.get(ext)
        or mimetypes.guess_type(str(path))[0]
        or "application/octet-stream"
    )
    return FileResponse(path, media_type=media_type)


if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")