from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from pydantic import ValidationError

from agent.schema import AnswerSubmission, Recipe
from agent.stt_api import (
    resolve_stt_provider,
    transcribe_bytes_with_groq,
    transcribe_short_sarvam,
    translate_with_sarvam,
)
from agent.verify import apply_family_answer

_IS_AWS_MODE = bool(os.environ.get("AWS_LAMBDA_FUNCTION_NAME")) or (
    os.environ.get("APP_MODE", "").strip().lower() == "aws"
)

logger = logging.getLogger("andaaz_se.api")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)
logger.setLevel(logging.INFO)

AWS_REGION = os.environ.get("AWS_REGION", "ap-south-1")
DEFAULT_MODEL_ID = os.environ.get("MODEL_ID", "global.amazon.nova-2-lite-v1:0")
DEFAULT_LANGUAGES = os.environ.get("LANGUAGES", "en-IN,hi-IN")
JOB_PREFIX = os.environ.get("TRANSCRIBE_JOB_PREFIX", "andaaz-se-")

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
}
ALLOWED_LANGUAGE_CHOICES = {"auto", *SUPPORTED_LANGUAGES.keys()}
LANG_TO_TRANSCRIBE: dict[str, str] = {
    "en": "en-IN",
    "hi": "hi-IN",
}

AWS_MEDIA_FORMATS: dict[str, str] = {
    ".m4a": "m4a",
    ".mp3": "mp3",
    ".wav": "wav",
    ".flac": "flac",
    ".ogg": "ogg",
    ".aac": "aac",
    ".amr": "amr",
    ".webm": "webm",
    ".mp4": "mp4",
}
_GROQ_ALLOWED_EXTS = {".m4a", ".mp3", ".wav", ".flac", ".ogg", ".webm", ".mp4"}
_RECIPE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_MAX_VOICE_CLIP_BYTES = 2 * 1024 * 1024
_MAX_TRANSLATE_CHARS = 500

_S3_CLIENT = None
_DDB_TABLE = None
_TRANSCRIBE_CLIENT = None
_LAMBDA_CLIENT = None
_BEDROCK_CLIENT = None


def _allowed_aws_extensions() -> set[str]:
    try:
        provider = resolve_stt_provider()
        if provider == "groq":
            return _GROQ_ALLOWED_EXTS
    except RuntimeError:
        pass
    if os.environ.get("TRANSCRIPTION_MODE", "").strip().lower() == "transcribe":
        return {".m4a", ".mp3", ".wav", ".flac", ".ogg", ".amr", ".webm", ".mp4"}
    return set(AWS_MEDIA_FORMATS.keys())


def _get_s3():
    global _S3_CLIENT
    if _S3_CLIENT is None:
        _S3_CLIENT = boto3.client("s3", region_name=os.environ.get("AWS_REGION", AWS_REGION))
    return _S3_CLIENT


def _get_table():
    global _DDB_TABLE
    name = os.environ.get("TABLE_NAME", "")
    if _DDB_TABLE is None or _DDB_TABLE.name != name:
        _DDB_TABLE = boto3.resource(
            "dynamodb", region_name=os.environ.get("AWS_REGION", AWS_REGION)
        ).Table(name)
    return _DDB_TABLE


def _get_transcribe():
    global _TRANSCRIBE_CLIENT
    if _TRANSCRIBE_CLIENT is None:
        _TRANSCRIBE_CLIENT = boto3.client(
            "transcribe", region_name=os.environ.get("AWS_REGION", AWS_REGION)
        )
    return _TRANSCRIBE_CLIENT


def _get_lambda():
    global _LAMBDA_CLIENT
    if _LAMBDA_CLIENT is None:
        _LAMBDA_CLIENT = boto3.client(
            "lambda", region_name=os.environ.get("AWS_REGION", AWS_REGION)
        )
    return _LAMBDA_CLIENT


def _get_bedrock():
    global _BEDROCK_CLIENT
    if _BEDROCK_CLIENT is None:
        _BEDROCK_CLIENT = boto3.client(
            "bedrock-runtime",
            region_name=os.environ.get("AWS_REGION", AWS_REGION),
            config=Config(connect_timeout=5, read_timeout=20, retries={"max_attempts": 2}),
        )
    return _BEDROCK_CLIENT


def _max_upload_mb() -> int:
    return int(os.environ.get("MAX_UPLOAD_MB", "10"))


def _max_upload_bytes() -> int:
    return _max_upload_mb() * 1024 * 1024


def _upload_ttl() -> int:
    return int(os.environ.get("PRESIGNED_UPLOAD_TTL", "900"))


def _playback_ttl() -> int:
    return int(os.environ.get("PRESIGNED_PLAYBACK_TTL", "3600"))


def _log_event(recipe_id: str, stage: str, **fields: Any) -> None:
    """Privacy-safe structured log: never logs raw transcript text or secrets."""
    payload = {"recipeId": recipe_id, "stage": stage, **fields}
    logger.info(json.dumps(payload, ensure_ascii=False))


def _cors_headers(event: dict[str, Any]) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    allowed_origin = os.environ.get("ALLOWED_ORIGIN", "").strip().rstrip("/")
    if not allowed_origin or allowed_origin == "*":
        return headers
    req_headers = event.get("headers") or {}
    req_origin = next(
        (str(v).strip().rstrip("/") for k, v in req_headers.items() if k.lower() == "origin"),
        "",
    )
    if req_origin and req_origin == allowed_origin:
        headers["Access-Control-Allow-Origin"] = allowed_origin
        headers["Access-Control-Allow-Methods"] = "GET,POST,DELETE,OPTIONS"
        headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
        headers["Vary"] = "Origin"
    return headers


def _json_response(
    event: dict[str, Any],
    status_code: int,
    payload: dict[str, Any],
) -> dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": _cors_headers(event),
        "body": json.dumps(payload, ensure_ascii=False),
    }


def _error_response(event: dict[str, Any], status_code: int, detail: str) -> dict[str, Any]:
    return _json_response(event, status_code, {"detail": detail})


def _parse_json_body(event: dict[str, Any]) -> dict[str, Any]:
    raw_body = event.get("body")
    if not raw_body:
        return {}
    if event.get("isBase64Encoded"):
        raw_body = base64.b64decode(raw_body).decode("utf-8")
    parsed = json.loads(raw_body)
    if not isinstance(parsed, dict):
        raise ValueError("Request body must be a JSON object.")
    return parsed


def _build_curated_recipe(recipe: Recipe) -> Optional[dict[str, Any]]:
    all_answered = all(bool(q.answer) for q in recipe.questions)
    if recipe.status != "READY" or not all_answered:
        return None
    if not recipe.ingredients and not recipe.steps:
        return None
    return {
        "title": recipe.title,
        "ingredients": [
            {"name": i.name, "quantity": i.quantity, "state": i.state}
            for i in recipe.ingredients
        ],
        "steps": [
            {"step": idx + 1, "text": s.text, "cue": s.cue, "state": s.state}
            for idx, s in enumerate(recipe.steps)
        ],
    }


def _serialize_aws_recipe(
    item: dict[str, Any],
    *,
    include_playback_url: bool = True,
) -> dict[str, Any]:
    recipe = Recipe.from_dynamodb_item(item)
    lang_code = recipe.language or item.get("language")
    if lang_code:
        recipe.language = lang_code
        recipe.languageLabel = SUPPORTED_LANGUAGES.get(lang_code) or recipe.languageLabel
    recipe.curatedRecipe = _build_curated_recipe(recipe)
    data = recipe.model_dump(mode="json")

    audio_url: Optional[str] = None
    has_audio = False
    media_type: Optional[str] = None
    ext = Path(recipe.audioKey).suffix.lower() if recipe.audioKey else ""

    if include_playback_url and recipe.audioKey and ext in AWS_MEDIA_FORMATS:
        bucket = os.environ.get("BUCKET_NAME", "")
        if bucket:
            s3 = _get_s3()
            try:
                s3.head_object(Bucket=bucket, Key=recipe.audioKey)
                audio_url = s3.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": bucket, "Key": recipe.audioKey},
                    ExpiresIn=_playback_ttl(),
                )
                has_audio = True
                media_type = "video" if ext == ".mp4" else "audio"
            except ClientError:
                has_audio = False

    data["hasAudio"] = has_audio
    data["audioUrl"] = audio_url
    data["mediaType"] = media_type
    data["youtubeUrl"] = None
    data["sourceTitle"] = None
    data["notRecipe"] = bool(item.get("notRecipe", False))
    return data


def _resolve_upload_extension(body: dict[str, Any]) -> str:
    filename = str(body.get("filename") or "").strip()
    extension = str(body.get("extension") or "").strip()
    if filename:
        ext = Path(filename).suffix.lower()
    elif extension:
        ext = "." + extension.lstrip(".").lower()
    else:
        ext = ".m4a"
    allowed = _allowed_aws_extensions()
    if ext not in allowed:
        allowed_list = ", ".join(sorted(e.lstrip(".").upper() for e in allowed))
        raise ValueError(
            f"Unsupported audio format '{ext or 'unknown'}'. Allowed: {allowed_list}."
        )
    return ext


def _invoke_agent_async(recipe_id: str, audio_key: str, lang_choice: str) -> None:
    agent_fn = os.environ.get("AGENT_FUNCTION_NAME", "").strip()
    if not agent_fn:
        raise RuntimeError("AGENT_FUNCTION_NAME is not configured.")
    payload = {
        "source": "andaaz-se.api",
        "recipeId": recipe_id,
        "audioKey": audio_key,
        "language": lang_choice,
    }
    _get_lambda().invoke(
        FunctionName=agent_fn,
        InvocationType="Event",
        Payload=json.dumps(payload).encode("utf-8"),
    )


def _start_transcribe_job(
    recipe_id: str,
    bucket: str,
    audio_key: str,
    media_format: str,
    lang_choice: str,
) -> None:
    transcribe = _get_transcribe()
    prefix = os.environ.get("TRANSCRIBE_JOB_PREFIX", JOB_PREFIX)
    job_name = f"{prefix}{recipe_id}"
    common_args: dict[str, Any] = {
        "TranscriptionJobName": job_name,
        "Media": {"MediaFileUri": f"s3://{bucket}/{audio_key}"},
        "MediaFormat": media_format,
        "OutputBucketName": bucket,
        "OutputKey": f"transcripts/{recipe_id}.json",
    }

    if lang_choice in LANG_TO_TRANSCRIBE:
        transcribe.start_transcription_job(
            **common_args,
            LanguageCode=LANG_TO_TRANSCRIBE[lang_choice],
        )
        return

    raw_langs = os.environ.get("LANGUAGES", DEFAULT_LANGUAGES)
    lang_options = [c.strip() for c in raw_langs.split(",") if c.strip()] or ["en-IN", "hi-IN"]
    if len(lang_options) == 1:
        transcribe.start_transcription_job(**common_args, LanguageCode=lang_options[0])
        return

    try:
        transcribe.start_transcription_job(
            **common_args,
            IdentifyMultipleLanguages=True,
            LanguageOptions=lang_options,
        )
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code", "") != "BadRequestException":
            raise
        transcribe.start_transcription_job(
            **common_args,
            IdentifyLanguage=True,
            LanguageOptions=lang_options,
        )


def _handle_create_recipe(event: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    lang_clean = str(body.get("language") or "auto").strip().lower()
    if lang_clean not in ALLOWED_LANGUAGE_CHOICES:
        return _error_response(
            event,
            400,
            "Only English (en), Hindi (hi), or auto are supported.",
        )

    try:
        ext = _resolve_upload_extension(body)
    except ValueError as exc:
        return _error_response(event, 400, str(exc))

    max_bytes = _max_upload_bytes()
    size_bytes = body.get("sizeBytes")
    if size_bytes is not None:
        if isinstance(size_bytes, bool) or not isinstance(size_bytes, (int, float)):
            return _error_response(event, 400, "Invalid sizeBytes value.")
        if size_bytes <= 0:
            return _error_response(event, 400, "Audio file cannot be empty.")
        if size_bytes > max_bytes:
            return _error_response(
                event, 413, f"File exceeds {_max_upload_mb()} MB upload limit."
            )

    recipe_id = uuid.uuid4().hex
    audio_key = f"uploads/{recipe_id}{ext}"
    bucket = os.environ.get("BUCKET_NAME", "")
    table = _get_table()

    initial = Recipe(
        recipeId=recipe_id,
        status="UPLOADING",
        title="Uploading audio...",
        audioKey=audio_key,
        language=lang_clean if lang_clean in SUPPORTED_LANGUAGES else None,
        languageLabel=SUPPORTED_LANGUAGES.get(lang_clean) if lang_clean in SUPPORTED_LANGUAGES else None,
    )
    now = int(time.time())
    ddb_item = initial.to_dynamodb_item()
    ddb_item["notRecipe"] = False
    ddb_item["createdAt"] = now
    ddb_item["updatedAt"] = now
    table.put_item(Item=ddb_item)

    presigned = _get_s3().generate_presigned_post(
        Bucket=bucket,
        Key=audio_key,
        Conditions=[["content-length-range", 1, max_bytes]],
        ExpiresIn=_upload_ttl(),
    )

    _log_event(recipe_id, "created", ext=ext, language=lang_clean)
    return _json_response(
        event,
        201,
        {
            "recipeId": recipe_id,
            "status": "UPLOADING",
            "title": "Uploading audio...",
            "audioKey": audio_key,
            "uploadUrl": presigned["url"],
            "uploadFields": presigned["fields"],
            "maxUploadBytes": max_bytes,
            "allowedExtensions": sorted(_allowed_aws_extensions()),
        },
    )


def _handle_process_recipe(
    event: dict[str, Any], recipe_id: str, body: dict[str, Any]
) -> dict[str, Any]:
    if not _RECIPE_ID_RE.fullmatch(recipe_id):
        return _error_response(event, 404, f"Recipe '{recipe_id}' not found.")

    table = _get_table()
    item = table.get_item(Key={"recipeId": recipe_id}).get("Item")
    if not item:
        return _error_response(event, 404, f"Recipe '{recipe_id}' not found.")

    current_status = str(item.get("status") or "")
    if current_status in {"TRANSCRIBING", "EXTRACTING", "NEEDS_ANSWERS", "READY"}:
        return _json_response(event, 200, _serialize_aws_recipe(item, include_playback_url=False))

    audio_key = str(item.get("audioKey") or "")
    ext = Path(audio_key).suffix.lower()
    if ext not in _allowed_aws_extensions():
        return _error_response(event, 400, "Recipe has an unsupported audio key format.")

    bucket = os.environ.get("BUCKET_NAME", "")
    s3 = _get_s3()
    try:
        head = s3.head_object(Bucket=bucket, Key=audio_key)
    except ClientError:
        return _error_response(
            event, 400, "Uploaded audio not found in S3. Please upload the file first."
        )

    content_length = int(head.get("ContentLength") or 0)
    max_bytes = _max_upload_bytes()
    if content_length <= 0:
        try:
            s3.delete_object(Bucket=bucket, Key=audio_key)
        except ClientError:
            pass
        return _error_response(event, 400, "Uploaded audio file is empty.")

    if content_length > max_bytes:
        try:
            s3.delete_object(Bucket=bucket, Key=audio_key)
        except ClientError:
            pass
        limit_msg = f"File exceeds {_max_upload_mb()} MB upload limit."
        failed = Recipe(
            recipeId=recipe_id,
            status="FAILED",
            title="Upload too large",
            audioKey=audio_key,
            errorMessage=limit_msg,
        )
        ddb_failed = failed.to_dynamodb_item()
        ddb_failed["updatedAt"] = int(time.time())
        table.put_item(Item=ddb_failed)
        return _error_response(event, 413, limit_msg)

    lang_choice = str(body.get("language") or item.get("language") or "auto").strip().lower()
    if lang_choice not in ALLOWED_LANGUAGE_CHOICES:
        return _error_response(
            event,
            400,
            "Only English (en), Hindi (hi), or auto are supported.",
        )

    use_aws_transcribe = os.environ.get("TRANSCRIPTION_MODE", "").strip().lower() == "transcribe"
    now = int(time.time())
    update_expr = "SET #st = :st, #ti = :ti, updatedAt = :ts"
    expr_names = {"#st": "status", "#ti": "title"}
    expr_vals: dict[str, Any] = {
        ":st": "TRANSCRIBING",
        ":ti": "Transcribing audio...",
        ":ts": now,
    }
    if lang_choice in SUPPORTED_LANGUAGES:
        update_expr += ", #lg = :lg, languageLabel = :ll"
        expr_names["#lg"] = "language"
        expr_vals[":lg"] = lang_choice
        expr_vals[":ll"] = SUPPORTED_LANGUAGES[lang_choice]

    # Persist TRANSCRIBING before async invocation so fast completions are never overwritten
    table.update_item(
        Key={"recipeId": recipe_id},
        UpdateExpression=update_expr,
        ExpressionAttributeNames=expr_names,
        ExpressionAttributeValues=expr_vals,
    )

    if use_aws_transcribe:
        try:
            _start_transcribe_job(
                recipe_id=recipe_id,
                bucket=bucket,
                audio_key=audio_key,
                media_format=AWS_MEDIA_FORMATS[ext],
                lang_choice=lang_choice,
            )
        except ClientError as exc:
            err_code = exc.response.get("Error", {}).get("Code", "")
            if err_code != "ConflictException":
                _log_event(recipe_id, "transcribe_start_failed", errorCode=err_code)
                return _error_response(event, 502, "Could not start transcription job.")
        _log_event(recipe_id, "transcribe_started", sizeBytes=content_length, language=lang_choice)
    else:
        try:
            _invoke_agent_async(recipe_id, audio_key, lang_choice)
        except Exception as exc:
            _log_event(recipe_id, "agent_invoke_failed", errorType=type(exc).__name__)
            failed = Recipe(
                recipeId=recipe_id,
                status="FAILED",
                title="Processing failed",
                audioKey=audio_key,
                errorMessage="Could not start audio processing job.",
            )
            ddb_failed = failed.to_dynamodb_item()
            ddb_failed["updatedAt"] = int(time.time())
            table.put_item(Item=ddb_failed)
            return _error_response(event, 502, "Could not start audio processing job.")
        _log_event(recipe_id, "agent_invoked", sizeBytes=content_length, language=lang_choice)

    item["status"] = "TRANSCRIBING"
    item["title"] = expr_vals[":ti"]
    if lang_choice in SUPPORTED_LANGUAGES:
        item["language"] = lang_choice
        item["languageLabel"] = SUPPORTED_LANGUAGES[lang_choice]

    return _json_response(event, 202, _serialize_aws_recipe(item, include_playback_url=False))


def _handle_get_recipe(event: dict[str, Any], recipe_id: str) -> dict[str, Any]:
    if not _RECIPE_ID_RE.fullmatch(recipe_id):
        return _error_response(event, 404, f"Recipe '{recipe_id}' not found.")

    item = _get_table().get_item(Key={"recipeId": recipe_id}).get("Item")
    if not item:
        return _error_response(event, 404, f"Recipe '{recipe_id}' not found.")

    return _json_response(event, 200, _serialize_aws_recipe(item, include_playback_url=True))


def _handle_submit_answer(
    event: dict[str, Any], recipe_id: str, body: dict[str, Any]
) -> dict[str, Any]:
    if not _RECIPE_ID_RE.fullmatch(recipe_id):
        return _error_response(event, 404, f"Recipe '{recipe_id}' not found.")

    try:
        payload = AnswerSubmission.model_validate(body)
    except ValidationError as exc:
        return _error_response(event, 400, f"Invalid answer payload: {exc.errors()[0]['msg']}")

    table = _get_table()
    item = table.get_item(Key={"recipeId": recipe_id}).get("Item")
    if not item:
        return _error_response(event, 404, f"Recipe '{recipe_id}' not found.")

    recipe = Recipe.from_dynamodb_item(item)
    try:
        updated = apply_family_answer(recipe, payload.questionId, payload.answer)
    except KeyError as exc:
        return _error_response(event, 404, str(exc))
    except ValueError as exc:
        return _error_response(event, 400, str(exc))

    lang_code = updated.language or item.get("language")
    if lang_code:
        updated.language = lang_code
        updated.languageLabel = SUPPORTED_LANGUAGES.get(lang_code)
    updated.curatedRecipe = _build_curated_recipe(updated)

    ddb_item = updated.to_dynamodb_item()
    if lang_code:
        ddb_item["language"] = lang_code
        if updated.languageLabel:
            ddb_item["languageLabel"] = updated.languageLabel
    ddb_item["notRecipe"] = bool(item.get("notRecipe", False))
    if item.get("createdAt") is not None:
        ddb_item["createdAt"] = item["createdAt"]
    ddb_item["updatedAt"] = int(time.time())
    table.put_item(Item=ddb_item)

    _log_event(recipe_id, "answer_saved", status=updated.status)
    return _json_response(event, 200, _serialize_aws_recipe(ddb_item, include_playback_url=True))


def _handle_delete_recipe(event: dict[str, Any], recipe_id: str) -> dict[str, Any]:
    if not _RECIPE_ID_RE.fullmatch(recipe_id):
        return _error_response(event, 404, f"Recipe '{recipe_id}' not found.")

    table = _get_table()
    item = table.get_item(Key={"recipeId": recipe_id}).get("Item")
    if not item:
        return _error_response(event, 404, f"Recipe '{recipe_id}' not found.")

    bucket = os.environ.get("BUCKET_NAME", "")
    if bucket:
        s3 = _get_s3()
        keys_to_delete = {f"transcripts/{recipe_id}.json"}
        audio_key = str(item.get("audioKey") or "")
        if audio_key.startswith(f"uploads/{recipe_id}"):
            keys_to_delete.add(audio_key)
        for key in keys_to_delete:
            try:
                s3.delete_object(Bucket=bucket, Key=key)
            except ClientError:
                pass

    table.delete_item(Key={"recipeId": recipe_id})
    _log_event(recipe_id, "deleted")
    return _json_response(event, 200, {"deleted": True, "recipeId": recipe_id})


def _handle_transcribe_voice(event: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    lang_clean = str(body.get("language") or "auto").strip().lower()
    if lang_clean not in ALLOWED_LANGUAGE_CHOICES:
        return _error_response(
            event,
            400,
            "Only English (en), Hindi (hi), or auto are supported.",
        )

    mode = str(body.get("mode") or "transcribe").strip().lower()
    if mode not in {"transcribe", "translate", "verbatim", "translit", "codemix"}:
        mode = "transcribe"

    raw_b64 = str(body.get("audioBase64") or "").strip()
    if not raw_b64:
        return _error_response(event, 400, "Missing audioBase64 payload.")
    if "," in raw_b64 and raw_b64.lower().startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]

    try:
        audio_bytes = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError):
        return _error_response(event, 400, "Invalid base64 audio payload.")

    if not audio_bytes:
        return _error_response(event, 400, "Voice clip is empty.")
    if len(audio_bytes) > _MAX_VOICE_CLIP_BYTES:
        return _error_response(event, 413, "Voice clip exceeds 2 MB limit.")

    filename = str(body.get("filename") or "voice.webm").strip() or "voice.webm"
    ext = Path(filename).suffix.lower() or ".webm"
    if ext not in AWS_MEDIA_FORMATS:
        return _error_response(event, 400, f"Unsupported voice clip format '{ext}'.")

    try:
        provider = resolve_stt_provider()
        if provider == "sarvam":
            text, resolved_lang = transcribe_short_sarvam(
                audio_bytes, f"voice{ext}", language=lang_clean, mode=mode
            )
            translated = mode == "translate"
        else:
            groq_data, resolved_lang = transcribe_bytes_with_groq(
                audio_bytes,
                f"voice{ext}",
                lang_choice=lang_clean,
                include_word_timestamps=False,
            )
            text = str(groq_data.get("text") or "").strip()
            translated = False
    except RuntimeError as exc:
        return _error_response(event, 502, str(exc))

    _log_event("voice", "voice_transcribed", provider=provider, language=resolved_lang or lang_clean)
    return _json_response(
        event,
        200,
        {
            "text": text,
            "language": resolved_lang,
            "languageLabel": SUPPORTED_LANGUAGES.get(resolved_lang) if resolved_lang else None,
            "provider": provider,
            "translated": translated,
        },
    )


def _handle_translate(event: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    text = str(body.get("text") or "").strip()
    lang = str(body.get("targetLang") or "en").strip().lower()
    force = bool(body.get("force", False))
    if not text or lang not in SUPPORTED_LANGUAGES:
        return _error_response(
            event,
            400,
            "Provide text and a supported targetLang (en or hi).",
        )
    if len(text) > _MAX_TRANSLATE_CHARS:
        return _error_response(
            event,
            400,
            f"Text exceeds {_MAX_TRANSLATE_CHARS} character translation limit.",
        )
    if lang == "en" and text.isascii() and not force:
        return _json_response(event, 200, {"text": text, "language": "en", "provider": "passthrough"})

    # 1) Prefer Sarvam Mayura when SARVAM_API_KEY is available
    if os.environ.get("SARVAM_API_KEY", "").strip():
        try:
            sarvam_translated = translate_with_sarvam(text, lang)
            if sarvam_translated:
                return _json_response(
                    event,
                    200,
                    {"text": sarvam_translated, "language": lang, "provider": "sarvam"},
                )
        except Exception as exc:
            logger.warning("Sarvam translation failed (%s); falling back to Bedrock", type(exc).__name__)

    # 2) Bedrock Nova 2 Lite fallback
    lang_name = SUPPORTED_LANGUAGES[lang]
    if lang == "en":
        system_prompt = (
            "The user ONLY speaks Hindi or English (including mixed Hinglish). "
            "Translate the following spoken cooking answer into concise, clear English (e.g. '2 tbsp', '10 minutes', 'a pinch'). "
            "Return ONLY the English text, nothing else."
        )
    else:
        system_prompt = (
            "The user ONLY speaks Hindi or English. "
            "Translate the following cooking question into natural, friendly Hindi (Devanagari script). "
            "Keep any quoted original phrase inside quotes as-is. Return ONLY the translated question, nothing else."
        )

    model_id = os.environ.get("MODEL_ID", DEFAULT_MODEL_ID)
    try:
        resp = _get_bedrock().converse(
            modelId=model_id,
            system=[{"text": system_prompt}],
            messages=[{"role": "user", "content": [{"text": text}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 200},
        )
        blocks = resp.get("output", {}).get("message", {}).get("content", [])
        translated = "\n".join(
            b["text"] for b in blocks if isinstance(b, dict) and isinstance(b.get("text"), str)
        ).strip()
        return _json_response(
            event,
            200,
            {"text": translated or text, "language": lang, "provider": "bedrock"},
        )
    except Exception as exc:
        logger.warning("Bedrock translation failed (%s)", type(exc).__name__)
        return _error_response(event, 502, f"Could not translate to {lang_name}.")


def _handle_health(event: dict[str, Any]) -> dict[str, Any]:
    raw_langs = os.environ.get("LANGUAGES", DEFAULT_LANGUAGES)
    try:
        stt_provider = resolve_stt_provider()
    except RuntimeError:
        stt_provider = os.environ.get("STT_PROVIDER", "unconfigured")
    return _json_response(
        event,
        200,
        {
            "status": "ok",
            "mode": "aws",
            "provider": "bedrock",
            "model": os.environ.get("MODEL_ID", DEFAULT_MODEL_ID),
            "sttProvider": stt_provider,
            "translationProvider": "sarvam" if os.environ.get("SARVAM_API_KEY", "").strip() else "bedrock",
            "languages": [c.strip() for c in raw_langs.split(",") if c.strip()],
        },
    )


def _extract_http_route(event: dict[str, Any]) -> tuple[str, str]:
    req_ctx = event.get("requestContext") or {}
    http_info = req_ctx.get("http") or {}
    method = str(http_info.get("method") or event.get("httpMethod") or "GET").upper()
    raw_path = str(http_info.get("path") or event.get("rawPath") or event.get("path") or "/")

    stage = str(req_ctx.get("stage") or "")
    if stage and stage != "$default" and raw_path.startswith(f"/{stage}/"):
        raw_path = raw_path[len(stage) + 1 :]
    if len(raw_path) > 1:
        raw_path = raw_path.rstrip("/")
    return method, raw_path


def lambda_handler(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    """AWS API Gateway HTTP API v2 handler for Andaaz Se Mode A."""
    method, path = _extract_http_route(event)

    if method == "OPTIONS":
        return {"statusCode": 204, "headers": _cors_headers(event), "body": ""}

    if method == "GET" and path == "/health":
        return _handle_health(event)

    if method == "POST" and path == "/transcribe":
        try:
            body = _parse_json_body(event)
        except Exception:
            return _error_response(event, 400, "Invalid JSON request body.")
        return _handle_transcribe_voice(event, body)

    if method == "POST" and path == "/translate":
        try:
            body = _parse_json_body(event)
        except Exception:
            return _error_response(event, 400, "Invalid JSON request body.")
        return _handle_translate(event, body)

    if method == "POST" and path == "/recipes":
        try:
            body = _parse_json_body(event)
        except Exception:
            return _error_response(event, 400, "Invalid JSON request body.")
        return _handle_create_recipe(event, body)

    m_process = re.fullmatch(r"/recipes/([^/]+)/process", path)
    if method == "POST" and m_process:
        try:
            body = _parse_json_body(event)
        except Exception:
            return _error_response(event, 400, "Invalid JSON request body.")
        return _handle_process_recipe(event, m_process.group(1), body)

    m_answers = re.fullmatch(r"/recipes/([^/]+)/answers", path)
    if method == "POST" and m_answers:
        try:
            body = _parse_json_body(event)
        except Exception:
            return _error_response(event, 400, "Invalid JSON request body.")
        return _handle_submit_answer(event, m_answers.group(1), body)

    m_get = re.fullmatch(r"/recipes/([^/]+)", path)
    if method == "GET" and m_get:
        return _handle_get_recipe(event, m_get.group(1))
    if method == "DELETE" and m_get:
        return _handle_delete_recipe(event, m_get.group(1))

    return _error_response(event, 404, "Not found.")


if not _IS_AWS_MODE:
    from api.local_app import app  # noqa: F401
