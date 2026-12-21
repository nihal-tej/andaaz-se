from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import re
import secrets
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from pydantic import ValidationError

from agent.curate import generate_curated_recipe
from agent.schema import AnswerSubmission, Recipe
from agent.stt_api import (
    resolve_stt_provider,
    transcribe_bytes_with_groq,
    transcribe_short_sarvam,
    translate_with_sarvam,
)
from agent.verify import apply_family_answer
from api.auth_local import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SEC,
    build_user_record,
    normalize_username,
    public_user,
    verify_user_password,
)

_IS_AWS_MODE = bool(os.environ.get("AWS_LAMBDA_FUNCTION_NAME")) or (
    os.environ.get("APP_MODE", "").strip().lower() == "aws"
)

logger = logging.getLogger("andaaz_se.api")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)
logger.setLevel(logging.INFO)

AWS_REGION = os.environ.get("AWS_REGION", "ap-south-1")
DEFAULT_MODEL_ID = os.environ.get("MODEL_ID", "global.amazon.nova-2-lite-v1:0")
DEFAULT_LANGUAGES = os.environ.get("LANGUAGES", "en-IN,hi-IN,te-IN")
JOB_PREFIX = os.environ.get("TRANSCRIBE_JOB_PREFIX", "andaaz-se-")

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
}
ALLOWED_LANGUAGE_CHOICES = {"auto", *SUPPORTED_LANGUAGES.keys()}
LANG_TO_TRANSCRIBE: dict[str, str] = {
    "en": "en-IN",
    "hi": "hi-IN",
    "te": "te-IN",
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
AWS_VIDEO_EXTENSIONS = {".mp4", ".webm"}
_RECIPE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_MAX_VOICE_CLIP_BYTES = 2 * 1024 * 1024
_MAX_TRANSLATE_CHARS = 1000

_S3_CLIENT = None
_DDB_TABLE = None
_USERS_TABLE = None
_SESSIONS_TABLE = None
_TRANSCRIBE_CLIENT = None
_LAMBDA_CLIENT = None
_BEDROCK_CLIENT = None


def _allowed_aws_extensions() -> set[str]:
    """Returns allowed upload file extensions based on the active cloud STT provider."""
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
    """Returns a cached S3 client."""
    global _S3_CLIENT
    if _S3_CLIENT is None:
        _S3_CLIENT = boto3.client("s3", region_name=os.environ.get("AWS_REGION", AWS_REGION))
    return _S3_CLIENT


def _get_table():
    """Returns the DynamoDB Recipes table handle."""
    global _DDB_TABLE
    name = os.environ.get("TABLE_NAME", "")
    if _DDB_TABLE is None or _DDB_TABLE.name != name:
        _DDB_TABLE = boto3.resource(
            "dynamodb", region_name=os.environ.get("AWS_REGION", AWS_REGION)
        ).Table(name)
    return _DDB_TABLE


def _get_users_table():
    """Returns the DynamoDB Users table handle."""
    global _USERS_TABLE
    name = os.environ.get("USERS_TABLE_NAME", "")
    if not name:
        raise RuntimeError("USERS_TABLE_NAME is not configured.")
    if _USERS_TABLE is None or _USERS_TABLE.name != name:
        _USERS_TABLE = boto3.resource(
            "dynamodb", region_name=os.environ.get("AWS_REGION", AWS_REGION)
        ).Table(name)
    return _USERS_TABLE


def _get_sessions_table():
    """Returns the DynamoDB Sessions table handle."""
    global _SESSIONS_TABLE
    name = os.environ.get("SESSIONS_TABLE_NAME", "")
    if not name:
        raise RuntimeError("SESSIONS_TABLE_NAME is not configured.")
    if _SESSIONS_TABLE is None or _SESSIONS_TABLE.name != name:
        _SESSIONS_TABLE = boto3.resource(
            "dynamodb", region_name=os.environ.get("AWS_REGION", AWS_REGION)
        ).Table(name)
    return _SESSIONS_TABLE


def _get_transcribe():
    """Returns a cached Amazon Transcribe client."""
    global _TRANSCRIBE_CLIENT
    if _TRANSCRIBE_CLIENT is None:
        _TRANSCRIBE_CLIENT = boto3.client(
            "transcribe", region_name=os.environ.get("AWS_REGION", AWS_REGION)
        )
    return _TRANSCRIBE_CLIENT


def _get_lambda():
    """Returns a cached AWS Lambda client for asynchronous AgentFunction invocation."""
    global _LAMBDA_CLIENT
    if _LAMBDA_CLIENT is None:
        _LAMBDA_CLIENT = boto3.client(
            "lambda", region_name=os.environ.get("AWS_REGION", AWS_REGION)
        )
    return _LAMBDA_CLIENT


def _get_bedrock():
    """Returns a cached Bedrock Runtime client for text translation fallback."""
    global _BEDROCK_CLIENT
    if _BEDROCK_CLIENT is None:
        _BEDROCK_CLIENT = boto3.client(
            "bedrock-runtime",
            region_name=os.environ.get("AWS_REGION", AWS_REGION),
            config=Config(connect_timeout=5, read_timeout=20, retries={"max_attempts": 2}),
        )
    return _BEDROCK_CLIENT


def _max_upload_mb() -> int:
    """Returns the configured max upload size in MB."""
    return int(os.environ.get("MAX_UPLOAD_MB", "10"))


def _max_upload_bytes() -> int:
    """Returns the configured max upload size in bytes."""
    return _max_upload_mb() * 1024 * 1024


def _upload_ttl() -> int:
    """Returns presigned S3 upload URL expiration in seconds."""
    return int(os.environ.get("PRESIGNED_UPLOAD_TTL", "900"))


def _playback_ttl() -> int:
    """Returns presigned S3 media/frame playback URL expiration in seconds."""
    return int(os.environ.get("PRESIGNED_PLAYBACK_TTL", "3600"))


def _log_event(recipe_id: str, stage: str, **fields: Any) -> None:
    """Privacy-safe structured log: never logs raw transcript text or secrets."""
    payload = {"recipeId": recipe_id, "stage": stage, **fields}
    logger.info(json.dumps(payload, ensure_ascii=False))


def _cors_headers(event: dict[str, Any]) -> dict[str, str]:
    """Builds JSON response headers plus strict origin-matched CORS headers when configured."""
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
        headers["Access-Control-Allow-Methods"] = "GET,POST,PATCH,DELETE,OPTIONS"
        headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
        headers["Vary"] = "Origin"
    return headers


def _json_response(
    event: dict[str, Any],
    status_code: int,
    payload: Any,
) -> dict[str, Any]:
    """Formats an API Gateway HTTP API v2 JSON response."""
    return {
        "statusCode": status_code,
        "headers": _cors_headers(event),
        "body": json.dumps(payload, ensure_ascii=False),
    }


def _extract_session_token(event: dict[str, Any]) -> Optional[str]:
    """Reads session token from `Authorization: Bearer` header or `andaaz_session` cookie."""
    req_headers = event.get("headers") or {}
    for k, v in req_headers.items():
        if k.lower() == "authorization" and isinstance(v, str):
            if v.lower().startswith("bearer "):
                tok = v[7:].strip()
                if tok:
                    return tok
    cookie_header = next(
        (str(v) for k, v in req_headers.items() if k.lower() == "cookie" and v),
        "",
    )
    if cookie_header:
        prefix = f"{SESSION_COOKIE_NAME}="
        for chunk in cookie_header.split(";"):
            part = chunk.strip()
            if part.startswith(prefix):
                tok = part[len(prefix) :].strip()
                if tok:
                    return tok
    return None


def _get_current_user(event: dict[str, Any]) -> Optional[dict[str, str]]:
    """Validates the caller's session token against DynamoDB, deleting expired sessions."""
    token = _extract_session_token(event)
    if not token:
        return None
    try:
        sess = _get_sessions_table().get_item(Key={"token": token}).get("Item")
    except Exception:
        return None
    if not isinstance(sess, dict):
        return None
    try:
        expires_at = float(sess.get("expiresAt", 0))
    except (TypeError, ValueError):
        expires_at = 0.0
    if expires_at <= time.time():
        try:
            _get_sessions_table().delete_item(Key={"token": token})
        except Exception:
            pass
        return None
    username = str(sess.get("username") or "").strip()
    if not username:
        return None
    return {
        "username": username,
        "displayName": str(sess.get("displayName") or username),
    }


def _require_user(
    event: dict[str, Any],
) -> tuple[Optional[dict[str, str]], Optional[dict[str, Any]]]:
    """Returns `(user, None)` if authenticated, otherwise `(None, 401_response)`."""
    user = _get_current_user(event)
    if user is None:
        return None, _error_response(event, 401, "Please log in to continue.")
    return user, None


def _create_aws_session(user_record: dict[str, Any]) -> str:
    """Stores a new 7-day TTL session row in DynamoDB and returns its token."""
    now = int(time.time())
    token = secrets.token_urlsafe(32)
    _get_sessions_table().put_item(
        Item={
            "token": token,
            "username": user_record["username"],
            "displayName": user_record.get("displayName") or user_record["username"],
            "createdAt": now,
            "expiresAt": now + SESSION_TTL_SEC,
        }
    )
    return token


def _item_owner_username(item: dict[str, Any]) -> Optional[str]:
    """Extracts the owner's normalized username from a DynamoDB recipe record."""
    val = str(item.get("ownerUsername") or "").strip()
    return val or None


def _is_recipe_owner(item: dict[str, Any], user: Optional[dict[str, str]]) -> bool:
    """Returns True when `user` owns the given recipe item."""
    if not user:
        return False
    owner_u = _item_owner_username(item)
    return bool(owner_u and owner_u == user["username"])


def _can_view_recipe(item: dict[str, Any], user: Optional[dict[str, str]]) -> bool:
    """Enforces visibility: owners see all states; others only see READY non-rejected recipes."""
    if _is_recipe_owner(item, user):
        return True
    if bool(item.get("notRecipe", False)):
        return False
    return str(item.get("status") or "") == "READY"


def _error_response(event: dict[str, Any], status_code: int, detail: str) -> dict[str, Any]:
    """Returns a FastAPI-compatible `{detail}` error JSON response."""
    return _json_response(event, status_code, {"detail": detail})


def _parse_json_body(event: dict[str, Any]) -> dict[str, Any]:
    """Decodes and validates a JSON object body from an API Gateway event."""
    raw_body = event.get("body")
    if not raw_body:
        return {}
    if event.get("isBase64Encoded"):
        raw_body = base64.b64decode(raw_body).decode("utf-8")
    parsed = json.loads(raw_body)
    if not isinstance(parsed, dict):
        raise ValueError("Request body must be a JSON object.")
    return parsed


def _build_curated_recipe(
    recipe: Recipe,
    *,
    use_llm: bool = False,
) -> Optional[dict[str, Any]]:
    """Builds the curated final recipe summary using Bedrock or deterministic fallback."""
    return generate_curated_recipe(
        recipe,
        model_id=os.environ.get("MODEL_ID", DEFAULT_MODEL_ID),
        use_llm=use_llm,
        provider="bedrock",
        region_name=os.environ.get("AWS_REGION", AWS_REGION),
    )


def _serialize_aws_recipe(
    item: dict[str, Any],
    *,
    current_user: Optional[dict[str, str]] = None,
    include_playback_url: bool = True,
) -> dict[str, Any]:
    """Serializes a DynamoDB recipe record for API output, hiding `blocked` and signing S3 URLs."""
    recipe = Recipe.from_dynamodb_item(item)
    lang_code = recipe.language or item.get("language")
    owner_u = recipe.ownerUsername or _item_owner_username(item)
    owner_n = recipe.ownerName or item.get("ownerName") or owner_u
    recipe.ownerUsername = owner_u
    recipe.ownerName = str(owner_n) if owner_n else None
    if lang_code:
        recipe.language = lang_code
        recipe.languageLabel = SUPPORTED_LANGUAGES.get(lang_code) or recipe.languageLabel

    all_answered = all(bool(q.answer) for q in recipe.questions)
    if recipe.status == "READY" and all_answered:
        if not recipe.curatedRecipe or not recipe.curatedRecipe.get("steps"):
            recipe.curatedRecipe = _build_curated_recipe(recipe, use_llm=False)
    else:
        recipe.curatedRecipe = None

    data = recipe.model_dump(mode="json")
    data.pop("blocked", None)  # Kept in DynamoDB storage only; never exposed to users

    audio_url: Optional[str] = None
    has_audio = False
    media_expired = False
    media_type: Optional[str] = None
    ext = Path(recipe.audioKey).suffix.lower() if recipe.audioKey else ""
    bucket = os.environ.get("BUCKET_NAME", "")
    s3 = _get_s3() if bucket else None

    if include_playback_url and recipe.audioKey and ext in AWS_MEDIA_FORMATS and s3 is not None:
        try:
            s3.head_object(Bucket=bucket, Key=recipe.audioKey)
            audio_url = s3.generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": recipe.audioKey},
                ExpiresIn=_playback_ttl(),
            )
            has_audio = True
            has_video_flag = item.get("hasVideo")
            if ext == ".mp4" or (ext == ".webm" and has_video_flag is True):
                media_type = "video"
            else:
                media_type = "audio"
        except ClientError:
            has_audio = False
            if recipe.status in {"READY", "NEEDS_ANSWERS"}:
                media_expired = True

    if include_playback_url:
        for coll_key in ("ingredients", "steps"):
            for entry in data.get(coll_key) or []:
                ev = entry.get("visualEvidence") if isinstance(entry, dict) else None
                if not isinstance(ev, dict):
                    continue
                fkey = str(ev.get("frameUrl") or "")
                if fkey.startswith("frames/"):
                    if media_expired or not bucket or s3 is None:
                        ev["frameUrl"] = None
                    else:
                        ev["frameUrl"] = _presign_frame_url(s3, bucket, fkey)

    data["hasAudio"] = has_audio
    data["audioUrl"] = audio_url
    data["mediaType"] = media_type
    data["mediaExpired"] = media_expired
    data["notRecipe"] = bool(item.get("notRecipe", False))
    data["ownerUsername"] = owner_u
    data["ownerName"] = str(owner_n) if owner_n else None
    data["isOwner"] = _is_recipe_owner(item, current_user)
    return data


def _resolve_upload_extension(body: dict[str, Any]) -> str:
    """Validates and normalizes the uploaded media file extension."""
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


def _clean_frame_keys(raw_keys: Any, recipe_id: str) -> list[str]:
    """Filters client-submitted S3 frame keys to valid `frames/{recipe_id}/frame_<ms>.jpg` paths."""
    if not isinstance(raw_keys, list):
        return []
    pat = re.compile(rf"^frames/{re.escape(recipe_id)}/frame_\d+\.jpg$")
    cleaned: list[str] = []
    for k in raw_keys:
        if isinstance(k, str) and pat.fullmatch(k.strip()) and k.strip() not in cleaned:
            cleaned.append(k.strip())
        if len(cleaned) >= 8:
            break
    return cleaned


def _presign_frame_url(s3: Any, bucket: str, frame_key: str) -> Optional[str]:
    """Generates a short-lived presigned GET URL for a stored JPEG keyframe."""
    if not bucket or not frame_key or not frame_key.startswith("frames/"):
        return None
    try:
        return s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": frame_key},
            ExpiresIn=_playback_ttl(),
        )
    except Exception:
        return None


def _collect_frame_keys_from_item(item: dict[str, Any], rid: str) -> set[str]:
    """Collects all S3 `frames/{rid}/...` keys referenced on a recipe item for cleanup."""
    keys: set[str] = set()
    for fk in item.get("frameKeys") or []:
        if isinstance(fk, str) and fk.startswith(f"frames/{rid}/"):
            keys.add(fk)
    tk = item.get("thumbnailKey")
    if isinstance(tk, str) and tk.startswith(f"frames/{rid}/"):
        keys.add(tk)
    for coll in ("ingredients", "steps"):
        for entry in item.get(coll) or []:
            if isinstance(entry, dict):
                ev = entry.get("visualEvidence")
                if isinstance(ev, dict):
                    fu = ev.get("frameUrl")
                    if isinstance(fu, str) and fu.startswith(f"frames/{rid}/"):
                        keys.add(fu)
    return keys


def _invoke_agent_async(
    recipe_id: str,
    audio_key: str,
    lang_choice: str,
    *,
    has_video: Optional[bool] = None,
    frame_keys: Optional[list[str]] = None,
) -> None:
    """Asynchronously triggers `AgentFunction` (`InvocationType="Event"`) to process media."""
    agent_fn = os.environ.get("AGENT_FUNCTION_NAME", "").strip()
    if not agent_fn:
        raise RuntimeError("AGENT_FUNCTION_NAME is not configured.")
    payload: dict[str, Any] = {
        "source": "andaaz-se.api",
        "recipeId": recipe_id,
        "audioKey": audio_key,
        "language": lang_choice,
    }
    if has_video is not None:
        payload["hasVideo"] = bool(has_video)
    if frame_keys:
        payload["frameKeys"] = list(frame_keys)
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
    """Starts an optional Amazon Transcribe job when `TRANSCRIPTION_MODE=transcribe`."""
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


def _handle_auth_register(event: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    """Handles `POST /auth/register`: creates user in DynamoDB and returns a session token."""
    username = str(body.get("username") or "")
    password = str(body.get("password") or "")
    display_name = body.get("displayName")
    try:
        record = build_user_record(
            username=username,
            password=password,
            display_name=str(display_name) if display_name is not None else None,
        )
    except ValueError as exc:
        return _error_response(event, 400, str(exc))

    try:
        _get_users_table().put_item(
            Item=record,
            ConditionExpression="attribute_not_exists(username)",
        )
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
            return _error_response(
                event, 400, f"Username '{record['username']}' is already taken."
            )
        raise

    token = _create_aws_session(record)
    return _json_response(event, 200, {"user": public_user(record), "token": token})


def _handle_auth_login(event: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    """Handles `POST /auth/login`: verifies scrypt digest and issues a 7-day token."""
    clean_user = normalize_username(str(body.get("username") or ""))
    password = str(body.get("password") or "")
    record = _get_users_table().get_item(Key={"username": clean_user}).get("Item")
    if not verify_user_password(record, password):
        return _error_response(event, 401, "Invalid username or password.")

    token = _create_aws_session(record)  # type: ignore[arg-type]
    return _json_response(event, 200, {"user": public_user(record), "token": token})  # type: ignore[arg-type]


def _handle_auth_logout(event: dict[str, Any]) -> dict[str, Any]:
    """Handles `POST /auth/logout`: invalidates the caller's session token."""
    token = _extract_session_token(event)
    if token:
        try:
            _get_sessions_table().delete_item(Key={"token": token})
        except Exception:
            pass
    return _json_response(event, 200, {"ok": True})


def _handle_auth_me(event: dict[str, Any]) -> dict[str, Any]:
    """Handles `GET /auth/me`: returns the authenticated user's profile."""
    user, err = _require_user(event)
    if err is not None:
        return err
    return _json_response(event, 200, {"user": user})


def _handle_list_users(event: dict[str, Any]) -> dict[str, Any]:
    """Handles `GET /users`: returns registered cooks for the discovery filter dropdown."""
    users_table = _get_users_table()
    items: list[dict[str, Any]] = []
    scan_kwargs: dict[str, Any] = {"ProjectionExpression": "username, displayName"}
    while len(items) < 250:
        resp = users_table.scan(**scan_kwargs)
        items.extend(resp.get("Items") or [])
        last_key = resp.get("LastEvaluatedKey")
        if not last_key:
            break
        scan_kwargs["ExclusiveStartKey"] = last_key
    out = [
        public_user(rec)
        for rec in items
        if isinstance(rec, dict) and rec.get("username")
    ]
    out.sort(key=lambda u: u["displayName"].lower())
    return _json_response(event, 200, out)


def _scan_recent_recipe_items(limit: int = 200) -> list[dict[str, Any]]:
    """Scans DynamoDB recipe records and sorts newest-first by `updatedAt`/`createdAt`."""
    table = _get_table()
    items: list[dict[str, Any]] = []
    scan_kwargs: dict[str, Any] = {}
    while len(items) < limit:
        resp = table.scan(**scan_kwargs)
        items.extend(resp.get("Items") or [])
        last_key = resp.get("LastEvaluatedKey")
        if not last_key:
            break
        scan_kwargs["ExclusiveStartKey"] = last_key
    items.sort(
        key=lambda it: float(it.get("updatedAt") or it.get("createdAt") or 0),
        reverse=True,
    )
    return items[:limit]


def _handle_list_recipes(event: dict[str, Any]) -> dict[str, Any]:
    """Handles `GET /recipes`: applies visibility, filter chips, and two-tier search ranking."""
    current_user = _get_current_user(event)
    params = event.get("queryStringParameters") or {}
    query = str(params.get("q") or "").strip().lower()
    lang_filter = str(params.get("language") or "").strip().lower()
    status_filter = str(params.get("status") or "").strip().upper()
    owner_filter = str(params.get("owner") or "").strip().lower()
    scope_clean = str(params.get("scope") or "all").strip().lower()
    curated_only = str(params.get("curated_only") or "").strip().lower() in {"1", "true", "yes"}

    recipe_matches: list[dict[str, Any]] = []
    owner_matches: list[dict[str, Any]] = []
    bucket = os.environ.get("BUCKET_NAME", "")
    s3 = _get_s3() if bucket else None
    now_ts = time.time()

    for item in _scan_recent_recipe_items():
        try:
            r = Recipe.from_dynamodb_item(item)
        except Exception:
            continue
        not_recipe = bool(item.get("notRecipe", False))
        owner_u = _item_owner_username(item) or r.ownerUsername
        owner_n = str(r.ownerName or item.get("ownerName") or owner_u or "Community")
        is_owner = bool(current_user and owner_u and owner_u == current_user["username"])

        if not is_owner and (not_recipe or r.status != "READY"):
            continue
        if scope_clean == "mine" and not is_owner:
            continue
        if owner_filter and owner_filter != "all" and (owner_u or "").lower() != owner_filter:
            continue
        if curated_only and (not_recipe or r.status not in {"READY", "NEEDS_ANSWERS"}):
            continue

        lang_code = r.language or item.get("language")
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

        thumb_key = next(
            (i.visualEvidence.frameUrl for i in r.ingredients if i.visualEvidence and i.visualEvidence.frameUrl),
            None,
        ) or next(
            (s.visualEvidence.frameUrl for s in r.steps if s.visualEvidence and s.visualEvidence.frameUrl),
            None,
        ) or (str(item.get("thumbnailKey")) if item.get("thumbnailKey") else None)
        created_at = item.get("createdAt")
        media_expired = bool(created_at and (now_ts - float(created_at)) >= (7 * 86400))
        thumb_url = (
            _presign_frame_url(s3, bucket, thumb_key)
            if thumb_key and not not_recipe and not media_expired and s3 is not None
            else None
        )

        card = {
            "recipeId": r.recipeId,
            "title": label,
            "status": r.status,
            "questionCount": sum(1 for q_item in r.questions if not q_item.answer),
            "ingredientCount": len(r.ingredients),
            "stepCount": len(r.steps),
            "previewIngredients": [i.name for i in r.ingredients[:4]],
            "thumbnailUrl": thumb_url,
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

    return _json_response(event, 200, recipe_matches + owner_matches)


def _load_owned_recipe_item(
    event: dict[str, Any], recipe_id: str, user: dict[str, str]
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Loads a recipe from DynamoDB and verifies `user` is its owner (404/403 otherwise)."""
    if not _RECIPE_ID_RE.fullmatch(recipe_id):
        return None, _error_response(event, 404, f"Recipe '{recipe_id}' not found.")
    item = _get_table().get_item(Key={"recipeId": recipe_id}).get("Item")
    if not item:
        return None, _error_response(event, 404, f"Recipe '{recipe_id}' not found.")
    if not _is_recipe_owner(item, user):
        return None, _error_response(
            event, 403, "Only the recipe owner can modify this recipe."
        )
    return item, None


def _handle_create_recipe(event: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    """Handles `POST /recipes`: creates DynamoDB record and presigned S3 POST upload URLs."""
    current_user, auth_err = _require_user(event)
    if auth_err is not None or current_user is None:
        return auth_err  # type: ignore[return-value]

    lang_clean = str(body.get("language") or "auto").strip().lower()
    if lang_clean not in ALLOWED_LANGUAGE_CHOICES:
        return _error_response(
            event,
            400,
            "Only English (en), Hindi (hi), Telugu (te), or auto are supported.",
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
        ownerUsername=current_user["username"],
        ownerName=current_user["displayName"],
    )
    now = int(time.time())
    ddb_item = initial.to_dynamodb_item()
    ddb_item["notRecipe"] = False
    ddb_item["createdAt"] = now
    ddb_item["updatedAt"] = now
    has_video_flag = body.get("hasVideo")
    if isinstance(has_video_flag, bool):
        ddb_item["hasVideo"] = has_video_flag
    table.put_item(Item=ddb_item)

    s3 = _get_s3()
    presigned = s3.generate_presigned_post(
        Bucket=bucket,
        Key=audio_key,
        Conditions=[["content-length-range", 1, max_bytes]],
        ExpiresIn=_upload_ttl(),
    )
    frame_upload_url: Optional[str] = None
    frame_upload_fields: Optional[dict[str, Any]] = None
    if ext in AWS_VIDEO_EXTENSIONS and has_video_flag is not False:
        frame_presigned = s3.generate_presigned_post(
            Bucket=bucket,
            Key=f"frames/{recipe_id}/${{filename}}",
            Conditions=[["content-length-range", 1, 512 * 1024]],
            ExpiresIn=_upload_ttl(),
        )
        frame_upload_url = frame_presigned["url"]
        frame_upload_fields = frame_presigned["fields"]

    _log_event(recipe_id, "created", ext=ext, language=lang_clean)
    resp_payload: dict[str, Any] = {
        "recipeId": recipe_id,
        "status": "UPLOADING",
        "title": "Uploading audio...",
        "audioKey": audio_key,
        "uploadUrl": presigned["url"],
        "uploadFields": presigned["fields"],
        "maxUploadBytes": max_bytes,
        "allowedExtensions": sorted(_allowed_aws_extensions()),
        "ownerUsername": current_user["username"],
        "ownerName": current_user["displayName"],
        "isOwner": True,
    }
    if frame_upload_url and frame_upload_fields:
        resp_payload["frameUploadUrl"] = frame_upload_url
        resp_payload["frameUploadFields"] = frame_upload_fields
        resp_payload["frameKeyPrefix"] = f"frames/{recipe_id}/"
    return _json_response(event, 201, resp_payload)


def _handle_process_recipe(
    event: dict[str, Any], recipe_id: str, body: dict[str, Any]
) -> dict[str, Any]:
    """Handles `POST /recipes/{id}/process`: verifies S3 upload and invokes AgentFunction."""
    current_user, auth_err = _require_user(event)
    if auth_err is not None or current_user is None:
        return auth_err  # type: ignore[return-value]

    item, item_err = _load_owned_recipe_item(event, recipe_id, current_user)
    if item_err is not None or item is None:
        return item_err  # type: ignore[return-value]
    table = _get_table()

    current_status = str(item.get("status") or "")
    if current_status in {"TRANSCRIBING", "EXTRACTING", "NEEDS_ANSWERS", "READY"}:
        return _json_response(
            event,
            200,
            _serialize_aws_recipe(item, current_user=current_user, include_playback_url=False),
        )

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
            ownerUsername=current_user["username"],
            ownerName=current_user["displayName"],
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
            "Only English (en), Hindi (hi), Telugu (te), or auto are supported.",
        )

    use_aws_transcribe = os.environ.get("TRANSCRIPTION_MODE", "").strip().lower() == "transcribe"
    has_video: Optional[bool] = (
        bool(body["hasVideo"])
        if isinstance(body.get("hasVideo"), bool)
        else (bool(item["hasVideo"]) if isinstance(item.get("hasVideo"), bool) else None)
    )
    frame_keys = _clean_frame_keys(body.get("frameKeys"), recipe_id)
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
    if has_video is not None:
        update_expr += ", hasVideo = :hv"
        expr_vals[":hv"] = has_video
    if frame_keys:
        update_expr += ", frameKeys = :fk"
        expr_vals[":fk"] = frame_keys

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
            _invoke_agent_async(
                recipe_id,
                audio_key,
                lang_choice,
                has_video=has_video,
                frame_keys=frame_keys,
            )
        except Exception as exc:
            _log_event(recipe_id, "agent_invoke_failed", errorType=type(exc).__name__)
            failed = Recipe(
                recipeId=recipe_id,
                status="FAILED",
                title="Processing failed",
                audioKey=audio_key,
                ownerUsername=current_user["username"],
                ownerName=current_user["displayName"],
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

    return _json_response(
        event,
        202,
        _serialize_aws_recipe(item, current_user=current_user, include_playback_url=False),
    )


def _handle_get_recipe(event: dict[str, Any], recipe_id: str) -> dict[str, Any]:
    """Handles `GET /recipes/{id}`: enforces visibility and returns presigned playback URLs."""
    if not _RECIPE_ID_RE.fullmatch(recipe_id):
        return _error_response(event, 404, f"Recipe '{recipe_id}' not found.")

    item = _get_table().get_item(Key={"recipeId": recipe_id}).get("Item")
    if not item:
        return _error_response(event, 404, f"Recipe '{recipe_id}' not found.")

    current_user = _get_current_user(event)
    if not _can_view_recipe(item, current_user):
        return _error_response(
            event, 403, "This recipe is not ready yet and is only visible to its owner."
        )

    return _json_response(
        event,
        200,
        _serialize_aws_recipe(item, current_user=current_user, include_playback_url=True),
    )


def _handle_rename_recipe(
    event: dict[str, Any], recipe_id: str, body: dict[str, Any]
) -> dict[str, Any]:
    """Handles `PATCH /recipes/{id}`: renames an owned recipe and syncs `curatedRecipe.title`."""
    current_user, auth_err = _require_user(event)
    if auth_err is not None or current_user is None:
        return auth_err  # type: ignore[return-value]

    item, item_err = _load_owned_recipe_item(event, recipe_id, current_user)
    if item_err is not None or item is None:
        return item_err  # type: ignore[return-value]

    new_title = " ".join(str(body.get("title") or "").split()).strip()
    if not new_title:
        return _error_response(event, 400, "Recipe name cannot be empty.")
    if len(new_title) > 120:
        return _error_response(event, 400, "Recipe name must be 120 characters or fewer.")

    recipe = Recipe.from_dynamodb_item(item)
    recipe.title = new_title
    if isinstance(recipe.curatedRecipe, dict):
        recipe.curatedRecipe = {**recipe.curatedRecipe, "title": new_title}

    ddb_item = recipe.to_dynamodb_item()
    for copy_key in (
        "language",
        "languageLabel",
        "notRecipe",
        "createdAt",
        "ownerUsername",
        "ownerName",
        "thumbnailKey",
        "frameKeys",
        "hasVideo",
    ):
        if item.get(copy_key) is not None and ddb_item.get(copy_key) is None:
            ddb_item[copy_key] = item[copy_key]
    ddb_item["updatedAt"] = int(time.time())
    _get_table().put_item(Item=ddb_item)

    _log_event(recipe_id, "renamed")
    return _json_response(
        event,
        200,
        _serialize_aws_recipe(ddb_item, current_user=current_user, include_playback_url=True),
    )


def _handle_submit_answer(
    event: dict[str, Any], recipe_id: str, body: dict[str, Any]
) -> dict[str, Any]:
    """Handles `POST /recipes/{id}/answers`: applies cook answers and builds curated recipe."""
    current_user, auth_err = _require_user(event)
    if auth_err is not None or current_user is None:
        return auth_err  # type: ignore[return-value]

    if not _RECIPE_ID_RE.fullmatch(recipe_id):
        return _error_response(event, 404, f"Recipe '{recipe_id}' not found.")

    try:
        payload = AnswerSubmission.model_validate(body)
    except ValidationError as exc:
        return _error_response(event, 400, f"Invalid answer payload: {exc.errors()[0]['msg']}")

    item, item_err = _load_owned_recipe_item(event, recipe_id, current_user)
    if item_err is not None or item is None:
        return item_err  # type: ignore[return-value]
    table = _get_table()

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
    updated.ownerUsername = updated.ownerUsername or item.get("ownerUsername")
    updated.ownerName = updated.ownerName or item.get("ownerName")
    updated.curatedRecipe = _build_curated_recipe(
        updated,
        use_llm=(updated.status == "READY"),
    )

    ddb_item = updated.to_dynamodb_item()
    if lang_code:
        ddb_item["language"] = lang_code
        if updated.languageLabel:
            ddb_item["languageLabel"] = updated.languageLabel
    ddb_item["notRecipe"] = bool(item.get("notRecipe", False))
    for copy_key in ("createdAt", "thumbnailKey", "frameKeys", "hasVideo"):
        if item.get(copy_key) is not None:
            ddb_item[copy_key] = item[copy_key]
    ddb_item["updatedAt"] = int(time.time())
    table.put_item(Item=ddb_item)

    _log_event(recipe_id, "answer_saved", status=updated.status)
    return _json_response(
        event,
        200,
        _serialize_aws_recipe(ddb_item, current_user=current_user, include_playback_url=True),
    )


def _handle_delete_failed_recipes(event: dict[str, Any]) -> dict[str, Any]:
    """Handles `DELETE /recipes/failed`: deletes all FAILED recipes and S3 objects owned by user."""
    current_user, auth_err = _require_user(event)
    if auth_err is not None or current_user is None:
        return auth_err  # type: ignore[return-value]

    bucket = os.environ.get("BUCKET_NAME", "")
    s3 = _get_s3() if bucket else None
    table = _get_table()
    deleted_ids: list[str] = []

    for item in _scan_recent_recipe_items(limit=500):
        owner_u = _item_owner_username(item)
        if owner_u != current_user["username"]:
            continue
        if str(item.get("status") or "").upper() != "FAILED":
            continue
        rid = str(item.get("recipeId") or "")
        if not rid or not _RECIPE_ID_RE.fullmatch(rid):
            continue
        if s3 and bucket:
            keys_to_delete = {f"transcripts/{rid}.json"}
            audio_key = str(item.get("audioKey") or "")
            if audio_key.startswith(f"uploads/{rid}"):
                keys_to_delete.add(audio_key)
            keys_to_delete.update(_collect_frame_keys_from_item(item, rid))
            for key in keys_to_delete:
                try:
                    s3.delete_object(Bucket=bucket, Key=key)
                except ClientError:
                    pass
        table.delete_item(Key={"recipeId": rid})
        deleted_ids.append(rid)

    _log_event("bulk", "deleted_failed", count=len(deleted_ids))
    return _json_response(
        event,
        200,
        {"deletedCount": len(deleted_ids), "deletedIds": deleted_ids},
    )


def _handle_retry_recipe(event: dict[str, Any], recipe_id: str) -> dict[str, Any]:
    """Handles `POST /recipes/{id}/retry`: re-runs processing for a FAILED recipe from S3 media."""
    current_user, auth_err = _require_user(event)
    if auth_err is not None or current_user is None:
        return auth_err  # type: ignore[return-value]

    item, item_err = _load_owned_recipe_item(event, recipe_id, current_user)
    if item_err is not None or item is None:
        return item_err  # type: ignore[return-value]

    if str(item.get("status") or "").upper() != "FAILED":
        return _error_response(event, 400, "Only failed recipes can be retried.")

    lang_clean = str(item.get("language") or "auto").strip().lower()
    if lang_clean not in ALLOWED_LANGUAGE_CHOICES:
        lang_clean = "auto"
    audio_key = str(item.get("audioKey") or f"uploads/{recipe_id}.mp4")
    created_at = item.get("createdAt")
    now = int(time.time())
    table = _get_table()

    # Retry using the existing uploaded S3 media object
    bucket = os.environ.get("BUCKET_NAME", "")
    ext = Path(audio_key).suffix.lower()
    if not bucket or ext not in _allowed_aws_extensions():
        return _error_response(
            event, 400, "No original audio/video file is available to retry. Please re-upload."
        )
    try:
        _get_s3().head_object(Bucket=bucket, Key=audio_key)
    except ClientError:
        return _error_response(
            event, 400, "Original audio/video file is no longer in S3. Please re-upload."
        )

    retrying = Recipe(
        recipeId=recipe_id,
        status="TRANSCRIBING",
        title="Transcribing audio...",
        audioKey=audio_key,
        language=lang_clean if lang_clean in SUPPORTED_LANGUAGES else None,
        languageLabel=SUPPORTED_LANGUAGES.get(lang_clean) if lang_clean in SUPPORTED_LANGUAGES else None,
        ownerUsername=current_user["username"],
        ownerName=current_user["displayName"],
    )
    ddb_item = retrying.to_dynamodb_item()
    ddb_item["notRecipe"] = False
    for copy_key in ("createdAt", "frameKeys", "hasVideo", "thumbnailKey"):
        if item.get(copy_key) is not None:
            ddb_item[copy_key] = item[copy_key]
    ddb_item["updatedAt"] = now
    table.put_item(Item=ddb_item)

    has_video_retry = bool(item["hasVideo"]) if isinstance(item.get("hasVideo"), bool) else None
    frame_keys_retry = _clean_frame_keys(item.get("frameKeys"), recipe_id)

    use_aws_transcribe = os.environ.get("TRANSCRIPTION_MODE", "").strip().lower() == "transcribe"
    if use_aws_transcribe:
        try:
            _start_transcribe_job(
                recipe_id=recipe_id,
                bucket=bucket,
                audio_key=audio_key,
                media_format=AWS_MEDIA_FORMATS[ext],
                lang_choice=lang_clean,
            )
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code", "") != "ConflictException":
                return _error_response(event, 502, "Could not restart transcription job.")
    else:
        try:
            _invoke_agent_async(
                recipe_id,
                audio_key,
                lang_clean,
                has_video=has_video_retry,
                frame_keys=frame_keys_retry,
            )
        except Exception as exc:
            _log_event(recipe_id, "retry_agent_failed", errorType=type(exc).__name__)
            failed = Recipe(
                recipeId=recipe_id,
                status="FAILED",
                title="Processing failed",
                audioKey=audio_key,
                ownerUsername=current_user["username"],
                ownerName=current_user["displayName"],
                errorMessage="Could not restart audio processing job.",
            )
            ddb_failed = failed.to_dynamodb_item()
            ddb_failed["notRecipe"] = False
            if created_at is not None:
                ddb_failed["createdAt"] = created_at
            ddb_failed["updatedAt"] = int(time.time())
            table.put_item(Item=ddb_failed)
            return _error_response(event, 502, "Could not restart audio processing job.")

    _log_event(recipe_id, "audio_retried", language=lang_clean)
    return _json_response(
        event,
        202,
        _serialize_aws_recipe(ddb_item, current_user=current_user, include_playback_url=False),
    )


def _handle_delete_recipe(event: dict[str, Any], recipe_id: str) -> dict[str, Any]:
    """Handles `DELETE /recipes/{id}`: permanently deletes recipe record, media, frames, and transcript."""
    current_user, auth_err = _require_user(event)
    if auth_err is not None or current_user is None:
        return auth_err  # type: ignore[return-value]

    item, item_err = _load_owned_recipe_item(event, recipe_id, current_user)
    if item_err is not None or item is None:
        return item_err  # type: ignore[return-value]

    bucket = os.environ.get("BUCKET_NAME", "")
    if bucket:
        s3 = _get_s3()
        keys_to_delete = {f"transcripts/{recipe_id}.json"}
        audio_key = str(item.get("audioKey") or "")
        if audio_key.startswith(f"uploads/{recipe_id}"):
            keys_to_delete.add(audio_key)
        keys_to_delete.update(_collect_frame_keys_from_item(item, recipe_id))
        for key in keys_to_delete:
            try:
                s3.delete_object(Bucket=bucket, Key=key)
            except ClientError:
                pass

    _get_table().delete_item(Key={"recipeId": recipe_id})
    _log_event(recipe_id, "deleted")
    return _json_response(event, 200, {"deleted": True, "recipeId": recipe_id})


def _handle_transcribe_voice(event: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    """Handles `POST /transcribe`: transcribes or translates short voice search/answer clips."""
    lang_clean = str(body.get("language") or "auto").strip().lower()
    if lang_clean not in ALLOWED_LANGUAGE_CHOICES:
        return _error_response(
            event,
            400,
            "Only English (en), Hindi (hi), Telugu (te), or auto are supported.",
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
    """Handles `POST /translate`: translates cooking text via Sarvam Mayura or Bedrock fallback."""
    text = str(body.get("text") or "").strip()
    lang = str(body.get("targetLang") or "en").strip().lower()
    force = bool(body.get("force", False))
    if not text or lang not in SUPPORTED_LANGUAGES:
        return _error_response(
            event,
            400,
            "Provide text and a supported targetLang (en, hi, or te).",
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
    """Handles `GET /health`: returns active cloud models, STT, and translation providers."""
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
            "visionModel": os.environ.get("VISION_MODEL_ID", "").strip()
            or os.environ.get("MODEL_ID", DEFAULT_MODEL_ID),
            "sttProvider": stt_provider,
            "translationProvider": "sarvam" if os.environ.get("SARVAM_API_KEY", "").strip() else "bedrock",
            "languages": [c.strip() for c in raw_langs.split(",") if c.strip()],
        },
    )


def _extract_http_route(event: dict[str, Any]) -> tuple[str, str]:
    """Extracts normalized `(METHOD, path)` from an API Gateway HTTP API v2 event."""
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

    if method == "GET" and path == "/auth/me":
        return _handle_auth_me(event)
    if method == "GET" and path == "/users":
        return _handle_list_users(event)
    if method == "POST" and path == "/auth/logout":
        return _handle_auth_logout(event)
    if method == "POST" and path in {"/auth/register", "/auth/login"}:
        try:
            body = _parse_json_body(event)
        except Exception:
            return _error_response(event, 400, "Invalid JSON request body.")
        if path == "/auth/register":
            return _handle_auth_register(event, body)
        return _handle_auth_login(event, body)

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

    if method == "GET" and path == "/recipes":
        return _handle_list_recipes(event)

    if method == "POST" and path == "/recipes":
        try:
            body = _parse_json_body(event)
        except Exception:
            return _error_response(event, 400, "Invalid JSON request body.")
        return _handle_create_recipe(event, body)

    if method == "DELETE" and path == "/recipes/failed":
        return _handle_delete_failed_recipes(event)

    m_retry = re.fullmatch(r"/recipes/([^/]+)/retry", path)
    if method == "POST" and m_retry:
        return _handle_retry_recipe(event, m_retry.group(1))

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
    if method == "PATCH" and m_get:
        try:
            body = _parse_json_body(event)
        except Exception:
            return _error_response(event, 400, "Invalid JSON request body.")
        return _handle_rename_recipe(event, m_get.group(1), body)
    if method == "DELETE" and m_get:
        return _handle_delete_recipe(event, m_get.group(1))

    return _error_response(event, 404, "Not found.")


if not _IS_AWS_MODE:
    try:
        from api.local_app import app  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name not in {"fastapi", "dotenv"}:
            raise
        app = None  # type: ignore[assignment]
