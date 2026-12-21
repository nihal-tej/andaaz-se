from __future__ import annotations

import json
import logging
import mimetypes
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

from agent.curate import generate_curated_recipe
from agent.extract import (
    DEFAULT_MODEL_ID,
    DEFAULT_OLLAMA_MODEL,
    extract_and_verify,
)
from agent.judge import run_support_judge
from agent.question_filter import filter_relevant_questions
from agent.schema import AnswerSubmission, Recipe
from agent.stt_api import (
    extract_transcript_text,
    translate_with_sarvam as _cloud_translate_with_sarvam,
)
from agent.verify import apply_family_answer
from api.auth_local import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SEC,
    authenticate_user,
    get_session_user,
    list_public_users,
    logout_session,
    register_user,
)
from api.transcribe_local import (
    ALLOWED_LANGUAGE_CHOICES,
    MAX_DURATION_SEC,
    SUPPORTED_LANGUAGES,
    get_audio_duration,
    transcribe_audio_to_aws_json,
    transcribe_voice_clip_sarvam,
)
from api.video_local import (
    DEFAULT_VISION_MODEL,
    analyze_video_segments,
    attach_visual_evidence,
    has_video_stream,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent
DATA_DIR = ROOT_DIR / "local_data"
AUDIO_DIR = DATA_DIR / "audio"
RECIPES_DIR = DATA_DIR / "recipes"
FRAMES_DIR = DATA_DIR / "frames"
FRONTEND_DIR = ROOT_DIR / "frontend"

AUDIO_DIR.mkdir(parents=True, exist_ok=True)
RECIPES_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

MAX_MEDIA_MB = int(os.environ.get("MAX_UPLOAD_MB", "10"))
MAX_MEDIA_BYTES = MAX_MEDIA_MB * 1024 * 1024
MEDIA_RETENTION_DAYS = int(os.environ.get("MEDIA_RETENTION_DAYS", "7"))
ENABLE_SUPPORT_JUDGE = os.environ.get("ENABLE_SUPPORT_JUDGE", "true").lower() in {
    "1", "true", "yes", "on"
}

logger = logging.getLogger("andaaz_se")

NOT_RECIPE_MESSAGE = (
    "This does not appear to be a recipe video or audio. Please upload a recipe video."
)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".3gp"}
ALLOWED_MEDIA_EXTENSIONS = {
    ".m4a", ".mp3", ".wav", ".flac", ".ogg", ".webm", ".amr",
    ".mp4", ".mov", ".m4v", ".mkv", ".aac",
}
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
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".amr": "audio/amr",
    ".aac": "audio/aac",
}

PROVIDER = os.environ.get("MODEL_PROVIDER", "ollama").lower()
MODEL_ID = (
    os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    if PROVIDER == "ollama"
    else os.environ.get("MODEL_ID", DEFAULT_MODEL_ID)
)

app = FastAPI(title="Andaaz Se Local API")

# Holds transient non-recipe / failure results so active polling can show the message
# without persisting invalid items into local_data/.
_EPHEMERAL_RESULTS: dict[str, dict[str, Any]] = {}
_TRANSLATION_CACHE: dict[tuple[str, str], str] = {}


class TranslateRequest(BaseModel):
    """Payload for `POST /api/translate`."""
    text: str
    targetLang: str = "en"
    force: bool = False


class RecipeRenameRequest(BaseModel):
    """Payload for `PATCH /api/recipes/{id}`."""
    title: str


class AuthRegisterRequest(BaseModel):
    """Payload for `POST /api/auth/register`."""
    username: str
    password: str
    displayName: Optional[str] = None


class AuthLoginRequest(BaseModel):
    """Payload for `POST /api/auth/login`."""
    username: str
    password: str


def _extract_session_token(request: Request) -> Optional[str]:
    """Reads session token from `Authorization: Bearer` header or `andaaz_session` cookie."""
    auth_header = request.headers.get("authorization") or ""
    if auth_header.lower().startswith("bearer "):
        tok = auth_header[7:].strip()
        if tok:
            return tok
    return request.cookies.get(SESSION_COOKIE_NAME)


def _get_current_user(request: Request) -> Optional[dict[str, str]]:
    """Returns the currently authenticated local user, or None if unauthenticated."""
    return get_session_user(_extract_session_token(request))


def _require_user(request: Request) -> dict[str, str]:
    """Requires an authenticated local user or raises HTTP 401."""
    user = _get_current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Please log in to continue.")
    return user


def _set_session_cookie(response: Response, token: str) -> None:
    """Attaches the HTTP-only session cookie to an auth response."""
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SEC,
        httponly=True,
        samesite="lax",
        path="/",
    )


def _clear_session_cookie(response: Response) -> None:
    """Clears the session cookie on logout."""
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")


def _recipe_owner_username(recipe: Recipe, meta: Optional[dict[str, Any]] = None) -> Optional[str]:
    """Resolves the recipe owner's username from the Recipe model or sidecar `.meta.json`."""
    if recipe.ownerUsername:
        return recipe.ownerUsername
    m = meta if meta is not None else _load_meta(recipe.recipeId)
    val = m.get("ownerUsername")
    return str(val) if val else None


def _is_recipe_owner(recipe: Recipe, user: Optional[dict[str, str]], meta: Optional[dict[str, Any]] = None) -> bool:
    """Returns True when `user` owns `recipe`."""
    if not user:
        return False
    owner_u = _recipe_owner_username(recipe, meta)
    return bool(owner_u and owner_u == user["username"])


def _can_view_recipe(recipe: Recipe, user: Optional[dict[str, str]], meta: Optional[dict[str, Any]] = None) -> bool:
    """Enforces visibility: owners see all own recipes; others only see READY non-rejected ones."""
    if _is_recipe_owner(recipe, user, meta):
        return True
    m = meta if meta is not None else _load_meta(recipe.recipeId)
    if bool(m.get("notRecipe", False)):
        return False
    return recipe.status == "READY"


def _prune_expired_media(retention_days: int = MEDIA_RETENTION_DAYS) -> int:
    """Deletes uploaded audio/video files older than retention_days while keeping recipe JSON intact."""
    if retention_days <= 0:
        return 0
    cutoff = time.time() - (retention_days * 86400)
    removed = 0
    for media_file in AUDIO_DIR.iterdir():
        if media_file.is_file() and media_file.stat().st_mtime < cutoff:
            media_file.unlink(missing_ok=True)
            removed += 1
    return removed


_prune_expired_media()


def _recipe_path(recipe_id: str) -> Path:
    """Returns path to `local_data/recipes/{recipe_id}.json`."""
    return RECIPES_DIR / f"{recipe_id}.json"


def _meta_path(recipe_id: str) -> Path:
    """Returns path to `local_data/recipes/{recipe_id}.meta.json`."""
    return RECIPES_DIR / f"{recipe_id}.meta.json"


def _save_meta(recipe_id: str, meta: dict[str, Any]) -> None:
    """Persists sidecar recipe metadata JSON to disk."""
    _meta_path(recipe_id).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _load_meta(recipe_id: str) -> dict[str, Any]:
    """Loads sidecar metadata JSON for `recipe_id`, returning `{}` if absent."""
    path = _meta_path(recipe_id)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _update_meta(recipe_id: str, updates: dict[str, Any]) -> None:
    """Merges `updates` into sidecar `.meta.json` for `recipe_id`."""
    meta = _load_meta(recipe_id)
    meta.update(updates)
    _save_meta(recipe_id, meta)


def _build_curated_recipe(
    recipe: Recipe,
    *,
    use_llm: bool = False,
) -> Optional[dict[str, Any]]:
    """Generates curated final recipe summary using configured LLM provider or fallback."""
    return generate_curated_recipe(
        recipe,
        model_id=MODEL_ID,
        use_llm=use_llm,
        provider=PROVIDER,
    )


def _sync_recipe_display_fields(recipe: Recipe) -> Recipe:
    """Ensures everything displayed in the UI is persisted inside local_data/recipes/{id}.json."""
    meta = _load_meta(recipe.recipeId)
    lang_code = recipe.language or meta.get("language")
    recipe.language = lang_code
    recipe.languageLabel = SUPPORTED_LANGUAGES.get(lang_code) if lang_code else recipe.languageLabel
    recipe.ownerUsername = recipe.ownerUsername or meta.get("ownerUsername")
    recipe.ownerName = recipe.ownerName or meta.get("ownerName") or recipe.ownerUsername
    all_answered = all(bool(q.answer) for q in recipe.questions)
    if recipe.status == "READY" and all_answered:
        if not recipe.curatedRecipe or not recipe.curatedRecipe.get("steps"):
            recipe.curatedRecipe = _build_curated_recipe(recipe, use_llm=False)
    else:
        recipe.curatedRecipe = None
    return recipe


def _save_recipe(recipe: Recipe) -> None:
    """Syncs display/owner/curated fields and writes the recipe JSON file."""
    _sync_recipe_display_fields(recipe)
    _recipe_path(recipe.recipeId).write_text(
        json.dumps(recipe.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _load_recipe(recipe_id: str) -> Recipe:
    """Loads and validates a local recipe JSON file or raises HTTP 404."""
    path = _recipe_path(recipe_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Recipe '{recipe_id}' not found.")
    return Recipe.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _media_file_for(recipe: Recipe) -> Optional[Path]:
    """Resolves the local uploaded audio/video path for `recipe`, or None if missing/expired."""
    if not recipe.audioKey:
        return None
    candidate = AUDIO_DIR / Path(recipe.audioKey).name
    return candidate if candidate.is_file() else None


def _media_type_for(path: Optional[Path]) -> Optional[str]:
    """Classifies a local media file as `'video'` or `'audio'` by extension."""
    if path is None:
        return None
    return "video" if path.suffix.lower() in VIDEO_EXTENSIONS else "audio"


def _delete_recipe_artifacts(recipe_id: str, media_path: Optional[Path] = None) -> None:
    """Removes any persisted recipe JSON, metadata, media file, and extracted frames."""
    _recipe_path(recipe_id).unlink(missing_ok=True)
    _meta_path(recipe_id).unlink(missing_ok=True)
    if media_path is not None:
        media_path.unlink(missing_ok=True)
    for leftover in AUDIO_DIR.glob(f"{recipe_id}.*"):
        leftover.unlink(missing_ok=True)
    frames_dir = FRAMES_DIR / recipe_id
    if frames_dir.is_dir():
        shutil.rmtree(frames_dir, ignore_errors=True)


def _save_not_recipe(
    recipe_id: str,
    audio_key: str,
    detail: str = NOT_RECIPE_MESSAGE,
    media_path: Optional[Path] = None,
) -> None:
    """Deletes stored files for rejected non-recipes and holds the result ephemerally for polling."""
    meta = _load_meta(recipe_id)
    lang_code = meta.get("language")
    failed = Recipe(
        recipeId=recipe_id,
        status="FAILED",
        title="Not a Recipe Video",
        audioKey=audio_key,
        errorMessage=detail,
    )
    payload = failed.model_dump(mode="json")
    payload.update(
        {
            "hasAudio": False,
            "audioUrl": None,
            "mediaType": None,
            "language": lang_code,
            "languageLabel": SUPPORTED_LANGUAGES.get(lang_code) if lang_code else None,
            "ownerUsername": meta.get("ownerUsername"),
            "ownerName": meta.get("ownerName"),
            "notRecipe": True,
        }
    )
    _delete_recipe_artifacts(recipe_id, media_path)
    _EPHEMERAL_RESULTS[recipe_id] = payload


def _save_failed_ephemeral(
    recipe_id: str,
    audio_key: str,
    title: str,
    detail: str,
    media_path: Optional[Path] = None,
) -> None:
    """Deletes failed upload artifacts and stores error details ephemerally for the UI poll."""
    meta = _load_meta(recipe_id)
    lang_code = meta.get("language")
    failed = Recipe(
        recipeId=recipe_id,
        status="FAILED",
        title=title,
        audioKey=audio_key,
        errorMessage=detail,
    )
    payload = failed.model_dump(mode="json")
    payload.update(
        {
            "hasAudio": False,
            "audioUrl": None,
            "mediaType": None,
            "language": lang_code,
            "languageLabel": SUPPORTED_LANGUAGES.get(lang_code) if lang_code else None,
            "ownerUsername": meta.get("ownerUsername"),
            "ownerName": meta.get("ownerName"),
            "notRecipe": False,
        }
    )
    _delete_recipe_artifacts(recipe_id, media_path)
    _EPHEMERAL_RESULTS[recipe_id] = payload


async def _save_upload_chunked(upload: UploadFile, dest: Path) -> None:
    """Streams an uploaded file to disk while enforcing `MAX_MEDIA_BYTES`."""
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


def _serialize_recipe(recipe: Recipe, current_user: Optional[dict[str, str]] = None) -> dict[str, Any]:
    """Serializes a local recipe for the API, omitting internal `blocked` items."""
    data = recipe.model_dump(mode="json")
    data.pop("blocked", None)  # Kept in local JSON storage only; never exposed to users
    meta = _load_meta(recipe.recipeId)
    media_path = _media_file_for(recipe)
    has_media = media_path is not None
    lang_code = meta.get("language")
    owner_u = _recipe_owner_username(recipe, meta)
    owner_n = recipe.ownerName or meta.get("ownerName") or owner_u
    data["hasAudio"] = has_media
    data["audioUrl"] = f"/api/audio/{recipe.recipeId}" if has_media else None
    data["mediaType"] = _media_type_for(media_path)
    data["mediaExpired"] = bool(
        not has_media and recipe.audioKey and recipe.status in {"READY", "NEEDS_ANSWERS"}
    )
    data["language"] = lang_code
    data["languageLabel"] = SUPPORTED_LANGUAGES.get(lang_code) if lang_code else None
    data["notRecipe"] = bool(meta.get("notRecipe", False))
    data["ownerUsername"] = owner_u
    data["ownerName"] = owner_n
    data["isOwner"] = _is_recipe_owner(recipe, current_user, meta)
    return data


def _log_event(recipe_id: str, stage: str, **fields: Any) -> None:
    """Structured operational log without raw transcript text (privacy-safe)."""
    payload = {"recipeId": recipe_id, "stage": stage, **fields}
    logger.info(json.dumps(payload, ensure_ascii=False))


def _run_pipeline_sync(
    recipe_id: str,
    audio_key: str,
    media_path: Optional[Path],
    transcribe_data: Optional[dict[str, Any]],
    language: str = "auto",
) -> None:
    """Executes the local STT -> VLM frames -> LLM extraction -> verifier -> judge -> curate flow."""
    t0 = time.monotonic()
    _log_event(recipe_id, "started", language=language)
    try:
        if transcribe_data is None:
            if media_path is None:
                raise ValueError("No audio/video file or transcript provided.")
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
        full_text = extract_transcript_text(transcribe_data)
        if len(full_text.split()) < 5:
            _save_not_recipe(
                recipe_id,
                audio_key,
                "No spoken recipe instructions were detected in this clip. Please upload a recipe video.",
                media_path=media_path,
            )
            return

        visual_by_seg = {}
        video_is_cooking: Optional[bool] = None
        if (
            media_path is not None
            and PROVIDER == "ollama"
            and has_video_stream(media_path)
        ):
            _save_recipe(
                Recipe(
                    recipeId=recipe_id,
                    status="EXTRACTING",
                    title="Analyzing video frames & gestures...",
                    audioKey=audio_key,
                )
            )
            visual_by_seg, video_is_cooking = analyze_video_segments(
                transcribe_data, media_path, FRAMES_DIR, recipe_id
            )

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

        # Guard 2: Joint audio + video (VLM) recipe decision with clear mismatch reporting
        err_lower = (verified_recipe.errorMessage or "").lower()
        flagged_by_model = verified_recipe.status == "FAILED" and any(
            kw in err_lower for kw in ("cooking", "recipe", "food", "not a")
        )
        audio_is_cooking = not flagged_by_model

        if video_is_cooking is not None and audio_is_cooking != video_is_cooking:
            _log_event(
                recipe_id,
                "rejected_mismatch",
                audioIsCooking=audio_is_cooking,
                videoIsCooking=video_is_cooking,
            )
            if audio_is_cooking and not video_is_cooking:
                mismatch_msg = (
                    "Audio/video mismatch: the audio mentions cooking, but the video frames "
                    "do not appear to show a recipe. Please upload a matching recipe video."
                )
            else:
                mismatch_msg = (
                    "Audio/video mismatch: the video appears to show cooking, but the audio "
                    "does not contain recipe instructions. Please upload a video with clear spoken recipe steps."
                )
            _save_not_recipe(recipe_id, audio_key, mismatch_msg, media_path=media_path)
            return

        if not audio_is_cooking and video_is_cooking is False:
            _log_event(recipe_id, "rejected_not_recipe", audioIsCooking=False, videoIsCooking=False)
            _save_not_recipe(
                recipe_id,
                audio_key,
                "Neither the audio nor the video appears to be a recipe. Please upload a recipe video.",
                media_path=media_path,
            )
            return

        if not audio_is_cooking:
            _log_event(recipe_id, "rejected_not_recipe", audioIsCooking=False, videoIsCooking=video_is_cooking)
            _save_not_recipe(recipe_id, audio_key, NOT_RECIPE_MESSAGE, media_path=media_path)
            return

        if (
            len(verified_recipe.ingredients) == 0
            and len(verified_recipe.steps) == 0
            and not verified_recipe.questions
        ):
            _save_failed_ephemeral(
                recipe_id,
                audio_key,
                verified_recipe.title or "Extraction failed",
                (
                    "Detected speech, but could not verify ingredients or steps from the transcript. "
                    "Try a clearer recording or a stronger local model."
                ),
                media_path=media_path,
            )
            return

        verified_recipe = attach_visual_evidence(verified_recipe, visual_by_seg)

        judge_flagged = 0
        if ENABLE_SUPPORT_JUDGE and PROVIDER == "ollama" and (
            any(i.state == "HEARD" for i in verified_recipe.ingredients)
            or any(s.state == "HEARD" for s in verified_recipe.steps)
        ):
            _save_recipe(
                Recipe(
                    recipeId=recipe_id,
                    status="EXTRACTING",
                    title="Verifying quotes with support judge...",
                    audioKey=audio_key,
                )
            )
            verified_recipe, judge_flagged = run_support_judge(
                verified_recipe, model_id=MODEL_ID
            )

        verified_recipe, removed_qs = filter_relevant_questions(
            verified_recipe,
            use_llm=(PROVIDER == "ollama"),
            model_id=MODEL_ID,
        )
        if removed_qs:
            verified_recipe.removedQuestions.extend(removed_qs)
            _log_event(recipe_id, "questions_filtered", removedCount=len(removed_qs))

        if verified_recipe.status == "READY" and all(bool(q.answer) for q in verified_recipe.questions):
            verified_recipe.curatedRecipe = _build_curated_recipe(
                verified_recipe, use_llm=(PROVIDER == "ollama")
            )

        _EPHEMERAL_RESULTS.pop(recipe_id, None)
        _update_meta(recipe_id, {"notRecipe": False})
        _save_recipe(verified_recipe)
        _log_event(
            recipe_id,
            "completed",
            status=verified_recipe.status,
            ingredients=len(verified_recipe.ingredients),
            steps=len(verified_recipe.steps),
            questions=len(verified_recipe.questions),
            judgeFlagged=judge_flagged,
            elapsedSec=round(time.monotonic() - t0, 2),
        )
    except Exception as exc:
        _log_event(
            recipe_id,
            "failed",
            errorType=type(exc).__name__,
            elapsedSec=round(time.monotonic() - t0, 2),
        )
        _save_failed_ephemeral(
            recipe_id,
            audio_key,
            "Processing failed",
            str(exc),
            media_path=media_path,
        )


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Returns active local LLM, VLM, STT, and translation provider info."""
    return {
        "status": "ok",
        "provider": PROVIDER,
        "model": MODEL_ID,
        "sttProvider": "sarvam",
        "visionModel": os.environ.get("OLLAMA_VISION_MODEL", DEFAULT_VISION_MODEL)
        if PROVIDER == "ollama"
        else None,
        "translationProvider": "sarvam" if os.environ.get("SARVAM_API_KEY", "").strip() else PROVIDER,
        "languages": list(SUPPORTED_LANGUAGES.keys()),
    }


def _recipe_thumbnail(recipe: Recipe) -> Optional[str]:
    """Returns the first keyframe URL attached to `recipe`, or None."""
    for ing in recipe.ingredients:
        if ing.visualEvidence and ing.visualEvidence.frameUrl:
            return ing.visualEvidence.frameUrl
    for step in recipe.steps:
        if step.visualEvidence and step.visualEvidence.frameUrl:
            return step.visualEvidence.frameUrl
    return None


@app.post("/api/auth/register")
def auth_register(payload: AuthRegisterRequest, response: Response) -> dict[str, Any]:
    """Registers a new local user and sets an HTTP-only session cookie."""
    try:
        user, token = register_user(
            username=payload.username,
            password=payload.password,
            display_name=payload.displayName,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _set_session_cookie(response, token)
    return {"user": user, "token": token}


@app.post("/api/auth/login")
def auth_login(payload: AuthLoginRequest, response: Response) -> dict[str, Any]:
    """Authenticates a local user and sets an HTTP-only session cookie."""
    try:
        user, token = authenticate_user(username=payload.username, password=payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    _set_session_cookie(response, token)
    return {"user": user, "token": token}


@app.post("/api/auth/logout")
def auth_logout(request: Request, response: Response) -> dict[str, Any]:
    """Ends the caller's session and clears the session cookie."""
    logout_session(_extract_session_token(request))
    _clear_session_cookie(response)
    return {"ok": True}


@app.get("/api/auth/me")
def auth_me(request: Request) -> dict[str, Any]:
    """Returns the signed-in user's profile or HTTP 401."""
    user = _require_user(request)
    return {"user": user}


@app.get("/api/users")
def list_users() -> list[dict[str, str]]:
    """Lists registered cooks for the discovery filter dropdown."""
    return list_public_users()


@app.get("/api/recipes")
def list_recipes(
    request: Request,
    q: Optional[str] = None,
    language: Optional[str] = None,
    status: Optional[str] = None,
    owner: Optional[str] = None,
    scope: str = "all",
    curated_only: bool = False,
) -> list[dict[str, Any]]:
    """Lists visible recipes with status/cook/language filtering and two-tier search ranking."""
    current_user = _get_current_user(request)
    files = sorted(
        (p for p in RECIPES_DIR.glob("*.json") if not p.name.endswith(".meta.json")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    query = (q or "").strip().lower()
    lang_filter = (language or "").strip().lower()
    status_filter = (status or "").strip().upper()
    owner_filter = (owner or "").strip().lower()
    scope_clean = (scope or "all").strip().lower()

    recipe_matches: list[dict[str, Any]] = []
    owner_matches: list[dict[str, Any]] = []

    for p in files[:100]:
        try:
            r = Recipe.model_validate(json.loads(p.read_text(encoding="utf-8")))
            meta = _load_meta(r.recipeId)
            not_recipe = bool(meta.get("notRecipe", False))
            owner_u = _recipe_owner_username(r, meta)
            owner_n = r.ownerName or meta.get("ownerName") or owner_u or "Community"
            is_owner = _is_recipe_owner(r, current_user, meta)

            # Visibility: owner sees all of their own recipes; others ONLY see READY recipes
            if not is_owner and (not_recipe or r.status != "READY"):
                continue

            if scope_clean == "mine" and not is_owner:
                continue

            if owner_filter and owner_filter != "all":
                if (owner_u or "").lower() != owner_filter:
                    continue

            if curated_only and (not_recipe or r.status not in {"READY", "NEEDS_ANSWERS"}):
                continue

            lang_code = meta.get("language")
            if lang_filter and lang_filter != "all" and lang_code != lang_filter:
                continue
            if status_filter and status_filter != "ALL" and r.status != status_filter:
                continue

            label = r.title
            matched_by = "recipe"
            if query:
                recipe_haystack = " ".join(
                    [
                        label,
                        *(i.name for i in r.ingredients),
                        *(i.heardAs for i in r.ingredients),
                        *(s.text for s in r.steps),
                        *(s.quote for s in r.steps),
                    ]
                ).lower()
                user_haystack = f"{owner_n} {owner_u or ''}".lower()
                if query in recipe_haystack:
                    matched_by = "recipe"
                elif query in user_haystack:
                    matched_by = "user"
                else:
                    continue

            card = {
                "recipeId": r.recipeId,
                "title": label,
                "status": r.status,
                "questionCount": sum(1 for q_item in r.questions if not q_item.answer),
                "ingredientCount": len(r.ingredients),
                "stepCount": len(r.steps),
                "previewIngredients": [i.name for i in r.ingredients[:4]],
                "thumbnailUrl": _recipe_thumbnail(r),
                "language": lang_code,
                "languageLabel": SUPPORTED_LANGUAGES.get(lang_code) if lang_code else None,
                "notRecipe": not_recipe,
                "ownerUsername": owner_u,
                "ownerName": owner_n,
                "isOwner": is_owner,
                "matchedBy": matched_by if query else None,
            }
            if matched_by == "user":
                owner_matches.append(card)
            else:
                recipe_matches.append(card)
        except Exception:
            continue
    return recipe_matches + owner_matches


@app.post("/api/recipes")
async def create_recipe(
    request: Request,
    background_tasks: BackgroundTasks,
    media: Optional[UploadFile] = File(default=None),
    transcript: Optional[UploadFile] = File(default=None),
    language: str = Form(default="auto"),
) -> dict[str, Any]:
    """Accepts an uploaded audio/video clip or Transcribe JSON and queues background extraction."""
    current_user = _require_user(request)
    lang_clean = (language or "auto").strip().lower()
    if lang_clean not in ALLOWED_LANGUAGE_CHOICES:
        raise HTTPException(
            status_code=400,
            detail="Only English (en), Hindi (hi), and Telugu (te) are supported.",
        )

    if media is None and transcript is None:
        raise HTTPException(
            status_code=400,
            detail="Upload an audio/video clip (or optional Transcribe JSON).",
        )

    recipe_id = uuid.uuid4().hex[:10]
    media_path: Optional[Path] = None
    audio_key = f"uploads/{recipe_id}"
    transcribe_data: Optional[dict[str, Any]] = None

    if media is not None and media.filename:
        ext = Path(media.filename).suffix.lower()
        if ext not in ALLOWED_MEDIA_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported format '{ext or 'unknown'}'. "
                    "Use M4A, MP3, WAV, OGG, WebM, FLAC, AMR, MP4, or MOV."
                ),
            )
        saved_name = f"{recipe_id}{ext}"
        media_path = AUDIO_DIR / saved_name
        await _save_upload_chunked(media, media_path)
        duration = get_audio_duration(media_path)
        if duration is not None and duration > MAX_DURATION_SEC:
            media_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Clip is {int(duration // 60)}m {int(duration % 60)}s long. "
                    f"Please upload a video or audio clip up to {int(MAX_DURATION_SEC // 60)} minutes."
                ),
            )
        audio_key = f"uploads/{saved_name}"

    if transcript is not None and transcript.filename:
        try:
            raw_bytes = await transcript.read()
            transcribe_data = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid Transcribe JSON: {exc}")

    _update_meta(
        recipe_id,
        {
            "ownerUsername": current_user["username"],
            "ownerName": current_user["displayName"],
        },
    )
    if lang_clean in SUPPORTED_LANGUAGES:
        _update_meta(recipe_id, {"language": lang_clean})

    if transcribe_data is None:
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
        ownerUsername=current_user["username"],
        ownerName=current_user["displayName"],
    )
    _save_recipe(initial)
    background_tasks.add_task(
        _run_pipeline_sync,
        recipe_id,
        audio_key,
        media_path,
        transcribe_data,
        lang_clean,
    )
    return _serialize_recipe(initial, current_user)


@app.post("/api/transcribe")
async def transcribe_voice_clip(
    audio: UploadFile = File(...),
    language: str = Form(default="auto"),
    mode: str = Form(default="transcribe"),
) -> dict[str, Any]:
    """Transcribes a short voice search query or spoken answer via Sarvam AI (English/Hindi/Telugu)."""
    lang_clean = (language or "auto").strip().lower()
    if lang_clean not in ALLOWED_LANGUAGE_CHOICES:
        raise HTTPException(
            status_code=400,
            detail="Only English (en), Hindi (hi), and Telugu (te) are supported.",
        )

    suffix = Path(audio.filename or "voice.webm").suffix.lower() or ".webm"
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            while chunk := await audio.read(1024 * 1024):
                tmp.write(chunk)

        text, resolved_lang = transcribe_voice_clip_sarvam(
            tmp_path, language=lang_clean, mode=mode
        )
        return {
            "text": text,
            "language": resolved_lang,
            "languageLabel": SUPPORTED_LANGUAGES.get(resolved_lang),
            "provider": "sarvam",
            "translated": mode == "translate",
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


@app.post("/api/translate")
def translate_text(payload: TranslateRequest) -> dict[str, Any]:
    """Translates text into English, Hindi, or Telugu using Sarvam AI (preferred) or local Ollama."""
    text = (payload.text or "").strip()
    lang = (payload.targetLang or "en").strip().lower()
    if not text or lang not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail="Provide text and a supported targetLang (en, hi, or te).",
        )
    # Skip translation only when target is English, text is pure ASCII, and force is not requested
    if lang == "en" and text.isascii() and not payload.force:
        return {"text": text, "language": "en", "provider": "passthrough"}

    cache_key = (lang, text)
    if cache_key in _TRANSLATION_CACHE:
        return {"text": _TRANSLATION_CACHE[cache_key], "language": lang, "provider": "cache"}

    sarvam_key = os.environ.get("SARVAM_API_KEY", "").strip()
    if sarvam_key:
        try:
            translated = _cloud_translate_with_sarvam(text, lang)
            if translated:
                _TRANSLATION_CACHE[cache_key] = translated
                return {"text": translated, "language": lang, "provider": "sarvam"}
        except Exception as exc:
            logger.warning("Sarvam translation failed (%s); falling back to local model", type(exc).__name__)

    if PROVIDER != "ollama":
        return {"text": text, "language": lang, "provider": "fallback"}

    import httpx
    import ollama

    lang_name = SUPPORTED_LANGUAGES[lang]
    if lang == "en":
        system_prompt = (
            "The user speaks English, Hindi, or Telugu (including mixed Hinglish/Tenglish). "
            "Translate the following cooking phrase or answer into concise, accurate English. "
            "Preserve any amounts/units exactly. Return ONLY the English text, nothing else."
        )
    else:
        script_hint = "Devanagari script" if lang == "hi" else "Telugu script"
        system_prompt = (
            f"Translate the following cooking phrase, quote, or question accurately into natural {lang_name} ({script_hint}). "
            "Preserve any cooking terms, quantities, and quoted text faithfully. "
            f"Return ONLY the translated text in {script_hint}, nothing else."
        )

    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    timeout = httpx.Timeout(connect=10.0, read=60.0, write=30.0, pool=10.0)
    client = ollama.Client(host=host, timeout=timeout)
    try:
        resp = client.chat(
            model=MODEL_ID,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
            options={"temperature": 0.0, "num_predict": 200},
            keep_alive="10m",
        )
        msg = resp.get("message") if isinstance(resp, dict) else getattr(resp, "message", None)
        translated = (msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")).strip()
        if not translated:
            return {"text": text, "language": lang, "provider": "fallback"}
        _TRANSLATION_CACHE[cache_key] = translated
        return {"text": translated, "language": lang, "provider": "ollama"}
    except Exception as exc:
        logger.warning("Translation failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail=f"Could not translate to {lang_name}.")


@app.get("/api/recipes/{recipe_id}")
def get_recipe(recipe_id: str, request: Request) -> dict[str, Any]:
    """Returns recipe details (checking ephemeral failures and owner visibility rules)."""
    current_user = _get_current_user(request)
    if recipe_id in _EPHEMERAL_RESULTS:
        ephem = _EPHEMERAL_RESULTS[recipe_id]
        owner_u = ephem.get("ownerUsername")
        if owner_u and (not current_user or current_user["username"] != owner_u):
            raise HTTPException(status_code=403, detail="This recipe is private to its owner.")
        return ephem
    recipe = _load_recipe(recipe_id)
    if not _can_view_recipe(recipe, current_user):
        raise HTTPException(
            status_code=403,
            detail="This recipe is not ready yet and is only visible to its owner.",
        )
    return _serialize_recipe(recipe, current_user)


@app.patch("/api/recipes/{recipe_id}")
def rename_recipe(recipe_id: str, payload: RecipeRenameRequest, request: Request) -> dict[str, Any]:
    """Allows the recipe owner to rename their recipe at any time."""
    current_user = _require_user(request)
    recipe = _load_recipe(recipe_id)
    if not _is_recipe_owner(recipe, current_user):
        raise HTTPException(
            status_code=403,
            detail="Only the recipe owner can rename this recipe.",
        )
    new_title = " ".join((payload.title or "").split()).strip()
    if not new_title:
        raise HTTPException(status_code=400, detail="Recipe name cannot be empty.")
    if len(new_title) > 120:
        raise HTTPException(status_code=400, detail="Recipe name must be 120 characters or fewer.")
    recipe.title = new_title
    if isinstance(recipe.curatedRecipe, dict):
        recipe.curatedRecipe = {**recipe.curatedRecipe, "title": new_title}
    _save_recipe(recipe)
    _log_event(recipe_id, "renamed")
    return _serialize_recipe(recipe, current_user)


@app.delete("/api/recipes/failed")
def delete_failed_recipes(request: Request) -> dict[str, Any]:
    """Removes all FAILED recipes owned by the authenticated user."""
    current_user = _require_user(request)
    deleted_ids: list[str] = []
    for p in list(RECIPES_DIR.glob("*.json")):
        if p.name.endswith(".meta.json"):
            continue
        try:
            r = Recipe.model_validate(json.loads(p.read_text(encoding="utf-8")))
            meta = _load_meta(r.recipeId)
            owner_u = _recipe_owner_username(r, meta)
            if owner_u != current_user["username"]:
                continue
            if r.status != "FAILED":
                continue
            _EPHEMERAL_RESULTS.pop(r.recipeId, None)
            _delete_recipe_artifacts(r.recipeId)
            deleted_ids.append(r.recipeId)
        except Exception:
            continue
    _log_event("bulk", "deleted_failed", count=len(deleted_ids))
    return {"deletedCount": len(deleted_ids), "deletedIds": deleted_ids}


@app.post("/api/recipes/{recipe_id}/retry")
def retry_recipe(
    recipe_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
) -> dict[str, Any]:
    """Retries a FAILED recipe owned by the authenticated user using its stored media file."""
    current_user = _require_user(request)
    recipe = _load_recipe(recipe_id)
    if not _is_recipe_owner(recipe, current_user):
        raise HTTPException(
            status_code=403,
            detail="Only the recipe owner can retry this recipe.",
        )
    if recipe.status != "FAILED":
        raise HTTPException(status_code=400, detail="Only failed recipes can be retried.")

    meta = _load_meta(recipe_id)
    media_path = _media_file_for(recipe)
    lang_clean = str(recipe.language or meta.get("language") or "auto").strip().lower()
    if lang_clean not in ALLOWED_LANGUAGE_CHOICES:
        lang_clean = "auto"

    if media_path is None:
        raise HTTPException(
            status_code=400,
            detail="No original audio/video file is available to retry. Please re-upload.",
        )

    _update_meta(
        recipe_id,
        {
            "notRecipe": False,
            "ownerUsername": current_user["username"],
            "ownerName": current_user["displayName"],
        },
    )
    retrying = Recipe(
        recipeId=recipe_id,
        status="TRANSCRIBING",
        title="Transcribing audio...",
        audioKey=recipe.audioKey or f"uploads/{recipe_id}",
        ownerUsername=current_user["username"],
        ownerName=current_user["displayName"],
    )
    _save_recipe(retrying)
    background_tasks.add_task(
        _run_pipeline_sync,
        recipe_id,
        retrying.audioKey,
        media_path,
        None,
        lang_clean,
    )
    _log_event(recipe_id, "retried", language=lang_clean)
    return _serialize_recipe(retrying, current_user)


@app.delete("/api/recipes/{recipe_id}")
def delete_recipe(recipe_id: str, request: Request) -> dict[str, Any]:
    """Privacy delete: only the recipe owner can remove their recipe, media, and frames."""
    current_user = _require_user(request)
    safe_id = Path(recipe_id).name
    if safe_id != recipe_id:
        raise HTTPException(status_code=400, detail="Invalid recipe ID.")
    existed = (
        _recipe_path(safe_id).is_file()
        or _meta_path(safe_id).is_file()
        or safe_id in _EPHEMERAL_RESULTS
    )
    if not existed:
        raise HTTPException(status_code=404, detail=f"Recipe '{recipe_id}' not found.")
    meta = _load_meta(safe_id)
    owner_u = meta.get("ownerUsername")
    if _recipe_path(safe_id).is_file():
        rec = _load_recipe(safe_id)
        owner_u = _recipe_owner_username(rec, meta)
    elif safe_id in _EPHEMERAL_RESULTS:
        owner_u = _EPHEMERAL_RESULTS[safe_id].get("ownerUsername") or owner_u
    if owner_u != current_user["username"]:
        raise HTTPException(
            status_code=403,
            detail="Only the recipe owner can delete this recipe.",
        )
    _EPHEMERAL_RESULTS.pop(safe_id, None)
    _delete_recipe_artifacts(safe_id)
    _log_event(safe_id, "deleted")
    return {"deleted": True, "recipeId": safe_id}


@app.post("/api/recipes/{recipe_id}/answers")
def submit_answer(recipe_id: str, payload: AnswerSubmission, request: Request) -> dict[str, Any]:
    """Saves a cook's answer for an unclear item and regenerates the curated method when ready."""
    current_user = _require_user(request)
    recipe = _load_recipe(recipe_id)
    if not _is_recipe_owner(recipe, current_user):
        raise HTTPException(
            status_code=403,
            detail="Only the recipe owner can modify this recipe.",
        )
    try:
        updated = apply_family_answer(recipe, payload.questionId, payload.answer)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if updated.status == "READY" and all(bool(q.answer) for q in updated.questions):
        updated.curatedRecipe = _build_curated_recipe(
            updated, use_llm=(PROVIDER == "ollama")
        )
        _log_event(
            recipe_id,
            "curated_generated",
            curatedSteps=len((updated.curatedRecipe or {}).get("steps", [])),
        )
    _save_recipe(updated)
    return _serialize_recipe(updated, current_user)


@app.get("/api/audio/{recipe_id}")
def get_media(recipe_id: str, request: Request) -> FileResponse:
    """Streams the stored local audio or video file for playback."""
    current_user = _get_current_user(request)
    recipe = _load_recipe(recipe_id)
    if not _can_view_recipe(recipe, current_user):
        raise HTTPException(
            status_code=403,
            detail="This recipe is not ready yet and is only visible to its owner.",
        )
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


@app.get("/api/frames/{recipe_id}/{frame_name}")
def get_frame(recipe_id: str, frame_name: str, request: Request) -> FileResponse:
    """Serves a path-traversal-safe JPEG keyframe extracted from a local video."""
    safe_recipe = Path(recipe_id).name
    safe_frame = Path(frame_name).name
    if safe_recipe != recipe_id or safe_frame != frame_name or not safe_frame.endswith(".jpg"):
        raise HTTPException(status_code=400, detail="Invalid frame path.")
    if _recipe_path(safe_recipe).is_file():
        current_user = _get_current_user(request)
        recipe = _load_recipe(safe_recipe)
        if not _can_view_recipe(recipe, current_user):
            raise HTTPException(
                status_code=403,
                detail="This recipe is not ready yet and is only visible to its owner.",
            )
    path = FRAMES_DIR / safe_recipe / safe_frame
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Frame not found.")
    return FileResponse(path, media_type="image/jpeg")


if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")