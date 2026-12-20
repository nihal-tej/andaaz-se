from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import boto3

from agent.curate import generate_curated_recipe
from agent.extract import DEFAULT_MODEL_ID, DEFAULT_REGION, extract_and_verify
from agent.judge import run_support_judge
from agent.question_filter import filter_relevant_questions
from agent.schema import Recipe
from agent.stt_api import (
    extract_transcript_text,
    groq_verbose_to_transcribe_json,
    resolve_stt_provider,
    short_lang_code,
    transcribe_bytes_with_groq,
    transcribe_long_sarvam,
)
from agent.youtube_media import download_youtube_media

logger = logging.getLogger("andaaz_se.agent")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)
logger.setLevel(logging.INFO)

BUCKET_NAME = os.environ.get("BUCKET_NAME", "")
TABLE_NAME = os.environ.get("TABLE_NAME", "")
MODEL_ID = os.environ.get("MODEL_ID", DEFAULT_MODEL_ID)
AWS_REGION = os.environ.get("AWS_REGION", DEFAULT_REGION)
MAX_DURATION_SEC = float(os.environ.get("MAX_DURATION_SEC", "360"))
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "10"))
JOB_PREFIX = os.environ.get("TRANSCRIBE_JOB_PREFIX", "andaaz-se-")

SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
}

_RECIPE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
NOT_RECIPE_MESSAGE = (
    "This does not appear to be a recipe audio or video. Please upload a cooking clip."
)
_MEDIA_CONTENT_TYPES = {
    ".mp4": "video/mp4",
    ".m4a": "audio/mp4",
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
}

_S3_CLIENT = None
_DDB_TABLE = None
_TRANSCRIBE_CLIENT = None


def _get_s3():
    global _S3_CLIENT
    if _S3_CLIENT is None:
        _S3_CLIENT = boto3.client("s3", region_name=os.environ.get("AWS_REGION", AWS_REGION))
    return _S3_CLIENT


def _get_table(table_name: Optional[str] = None):
    global _DDB_TABLE
    name = table_name or os.environ.get("TABLE_NAME", TABLE_NAME)
    if _DDB_TABLE is None or _DDB_TABLE.name != name:
        _DDB_TABLE = boto3.resource("dynamodb", region_name=os.environ.get("AWS_REGION", AWS_REGION)).Table(name)
    return _DDB_TABLE


def _get_transcribe():
    global _TRANSCRIBE_CLIENT
    if _TRANSCRIBE_CLIENT is None:
        _TRANSCRIBE_CLIENT = boto3.client("transcribe", region_name=os.environ.get("AWS_REGION", AWS_REGION))
    return _TRANSCRIBE_CLIENT


def _log_event(recipe_id: str, stage: str, **fields: Any) -> None:
    """Privacy-safe structured log: never logs raw transcript text, quotes, or secrets."""
    payload = {"recipeId": recipe_id, "stage": stage, **fields}
    logger.info(json.dumps(payload, ensure_ascii=False))


def _extract_recipe_id(job_name: str) -> Optional[str]:
    if not job_name:
        return None
    candidate = job_name[len(JOB_PREFIX) :] if job_name.startswith(JOB_PREFIX) else job_name
    return candidate if _RECIPE_ID_RE.fullmatch(candidate) else None


def _estimate_duration_sec(transcribe_data: dict[str, Any]) -> float:
    results = transcribe_data.get("results") or {}
    max_end = 0.0
    for seg in results.get("audio_segments") or []:
        if isinstance(seg, dict) and seg.get("end_time") is not None:
            try:
                max_end = max(max_end, float(seg["end_time"]))
            except (TypeError, ValueError):
                pass
    for item in results.get("items") or []:
        if isinstance(item, dict) and item.get("end_time") is not None:
            try:
                max_end = max(max_end, float(item["end_time"]))
            except (TypeError, ValueError):
                pass
    return max_end


def _build_curated_recipe(
    recipe: Recipe,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    use_llm: bool = False,
) -> Optional[dict[str, Any]]:
    return generate_curated_recipe(
        recipe,
        model_id=model_id,
        use_llm=use_llm,
        provider="bedrock",
        region_name=region_name,
    )


def _transcribe_audio_cloud(
    bucket: str,
    recipe_id: str,
    audio_key: str,
    lang_choice: str,
) -> tuple[dict[str, Any], Optional[str], float, str]:
    s3 = _get_s3()
    obj = s3.get_object(Bucket=bucket, Key=audio_key)
    audio_bytes = obj["Body"].read()

    max_mb = int(os.environ.get("MAX_UPLOAD_MB", str(MAX_UPLOAD_MB)))
    max_bytes = max_mb * 1024 * 1024
    if not audio_bytes:
        raise ValueError("Uploaded audio file is empty.")
    if len(audio_bytes) > max_bytes:
        raise ValueError(f"Audio exceeds {max_mb} MB upload limit.")

    provider = resolve_stt_provider()
    job_name = f"{JOB_PREFIX}{recipe_id}"

    if provider == "sarvam":
        transcribe_data, resolved_lang, duration_sec = transcribe_long_sarvam(
            audio_bytes, audio_key, job_name, language=lang_choice
        )
    else:
        groq_data, resolved_lang = transcribe_bytes_with_groq(
            audio_bytes, audio_key, lang_choice=lang_choice, include_word_timestamps=True
        )
        duration_sec = float(groq_data.get("duration") or 0.0)
        transcribe_data = groq_verbose_to_transcribe_json(
            groq_data, job_name=job_name, resolved_lang=resolved_lang
        )

    if duration_sec <= 0.0:
        duration_sec = _estimate_duration_sec(transcribe_data)

    # Archive Transcribe-shaped JSON under transcripts/ (7-day S3 lifecycle rule)
    s3.put_object(
        Bucket=bucket,
        Key=f"transcripts/{recipe_id}.json",
        Body=json.dumps(transcribe_data, ensure_ascii=False).encode("utf-8"),
        ContentType="application/json",
    )
    return transcribe_data, resolved_lang, duration_sec, provider


def _resolve_transcribe_language(
    transcribe_data: dict[str, Any],
    fallback_lang: Optional[str],
    job_info: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    results = transcribe_data.get("results") or {}
    lang_code = results.get("language_code")
    if not lang_code:
        lang_ids = results.get("language_identification") or []
        if isinstance(lang_ids, list) and lang_ids:
            best = max(
                (entry for entry in lang_ids if isinstance(entry, dict)),
                key=lambda entry: float(entry.get("score") or 0.0),
                default={},
            )
            lang_code = best.get("code")
    if not lang_code and isinstance(job_info, dict):
        lang_code = job_info.get("LanguageCode")
    short = short_lang_code(lang_code)
    return short if short in SUPPORTED_LANGUAGES else fallback_lang


def _parse_s3_uri_in_bucket(uri: str, expected_bucket: str) -> Optional[str]:
    parsed = urlparse(uri)
    if parsed.scheme == "s3" and parsed.netloc == expected_bucket:
        return parsed.path.lstrip("/")
    if parsed.scheme == "https" and parsed.netloc.startswith(f"{expected_bucket}.s3"):
        return parsed.path.lstrip("/")
    if parsed.scheme == "https" and parsed.netloc.startswith("s3"):
        parts = parsed.path.lstrip("/").split("/", 1)
        if len(parts) == 2 and parts[0] == expected_bucket:
            return parts[1]
    return None


def _load_aws_transcribe_json(
    bucket: str,
    recipe_id: str,
    job_name: str,
) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    s3 = _get_s3()
    expected_key = f"transcripts/{recipe_id}.json"
    job_info: Optional[dict[str, Any]] = None

    try:
        obj = s3.get_object(Bucket=bucket, Key=expected_key)
        raw = obj["Body"].read().decode("utf-8")
        return json.loads(raw), job_info
    except Exception:
        resp = _get_transcribe().get_transcription_job(TranscriptionJobName=job_name)
        job_info = resp.get("TranscriptionJob") or {}
        uri = (job_info.get("Transcript") or {}).get("TranscriptFileUri", "")
        alt_key = _parse_s3_uri_in_bucket(uri, bucket)
        if not alt_key:
            raise FileNotFoundError(f"Transcript JSON not found in bucket for job {job_name}")
        obj = s3.get_object(Bucket=bucket, Key=alt_key)
        raw = obj["Body"].read().decode("utf-8")
        return json.loads(raw), job_info


def _save_recipe_item(
    table: Any,
    recipe: Recipe,
    *,
    language: Optional[str] = None,
    not_recipe: bool = False,
    created_at: Any = None,
    owner_username: Optional[str] = None,
    owner_name: Optional[str] = None,
    youtube_url: Optional[str] = None,
    source_title: Optional[str] = None,
    model_id: str = DEFAULT_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    use_curate_llm: bool = False,
) -> None:
    if language:
        recipe.language = language
        recipe.languageLabel = SUPPORTED_LANGUAGES.get(language)
    if owner_username and not recipe.ownerUsername:
        recipe.ownerUsername = str(owner_username)
    if owner_name and not recipe.ownerName:
        recipe.ownerName = str(owner_name)
    elif recipe.ownerUsername and not recipe.ownerName:
        recipe.ownerName = recipe.ownerUsername
    if youtube_url and not recipe.youtubeUrl:
        recipe.youtubeUrl = str(youtube_url)
    if source_title and not recipe.sourceTitle:
        recipe.sourceTitle = str(source_title)
    recipe.curatedRecipe = _build_curated_recipe(
        recipe,
        model_id=model_id,
        region_name=region_name,
        use_llm=use_curate_llm,
    )

    item = recipe.to_dynamodb_item()
    if language:
        item["language"] = language
        if recipe.languageLabel:
            item["languageLabel"] = recipe.languageLabel
    item["notRecipe"] = bool(not_recipe)
    if created_at is not None:
        item["createdAt"] = created_at
    item["updatedAt"] = int(time.time())
    table.put_item(Item=item)


def _maybe_fetch_yt_cookies(bucket: str, out_dir: Path, s3_client: Any = None) -> Optional[Path]:
    """Downloads optional YouTube cookies.txt from S3 into out_dir if configured/present."""
    if not bucket:
        return None
    cookies_key = os.environ.get("YT_COOKIES_S3_KEY", "config/yt_cookies.txt").strip().lstrip("/")
    if not cookies_key:
        return None
    client = s3_client or _get_s3()
    try:
        obj = client.get_object(Bucket=bucket, Key=cookies_key)
        raw = obj["Body"].read()
    except Exception:
        return None
    if not raw or not raw.strip():
        return None
    dest = out_dir / "yt_cookies.txt"
    dest.write_bytes(raw)
    return dest


def _update_stage(table: Any, recipe_id: str, status: str, title: str) -> None:
    table.update_item(
        Key={"recipeId": recipe_id},
        UpdateExpression="SET #st = :st, #ti = :ti, updatedAt = :ts",
        ExpressionAttributeNames={"#st": "status", "#ti": "title"},
        ExpressionAttributeValues={
            ":st": status,
            ":ti": title,
            ":ts": int(time.time()),
        },
    )


def lambda_handler(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    """
    Agent Lambda entrypoint supporting:
      1. Async invocation from ApiFunction (Sarvam Batch STT / Groq Whisper -> Bedrock Nova 2 Lite -> Judge -> Question Filter)
      2. EventBridge 'Transcribe Job State Change' events (Amazon Transcribe -> Bedrock -> Judge -> Question Filter)
    """
    t0 = time.monotonic()
    evt = event or {}
    detail = evt.get("detail") or {}
    is_eventbridge = bool(detail.get("TranscriptionJobName"))

    if is_eventbridge:
        job_name = str(detail.get("TranscriptionJobName") or "")
        job_status = str(detail.get("TranscriptionJobStatus") or "").upper()
        recipe_id = _extract_recipe_id(job_name)
        lang_choice = "auto"
    else:
        recipe_id = str(evt.get("recipeId") or "")
        job_name = f"{JOB_PREFIX}{recipe_id}"
        job_status = "CLOUD_STT"
        lang_choice = str(evt.get("language") or "auto").strip().lower()

    if not recipe_id or not _RECIPE_ID_RE.fullmatch(recipe_id):
        logger.warning("Ignoring event with unrecognized recipeId or job name")
        return {"ok": False, "reason": "unrecognized_recipe_id"}

    bucket = os.environ.get("BUCKET_NAME", BUCKET_NAME)
    table = _get_table()
    model_id = os.environ.get("MODEL_ID", MODEL_ID)
    region_name = os.environ.get("AWS_REGION", AWS_REGION)

    existing_resp = table.get_item(Key={"recipeId": recipe_id})
    existing_item = existing_resp.get("Item")
    if not existing_item:
        _log_event(recipe_id, "missing_record")
        return {"ok": False, "recipeId": recipe_id, "reason": "missing_record"}

    audio_key = str(evt.get("audioKey") or existing_item.get("audioKey") or f"uploads/{recipe_id}")
    saved_lang = existing_item.get("language")
    created_at = existing_item.get("createdAt")
    owner_username = existing_item.get("ownerUsername")
    owner_name = existing_item.get("ownerName")
    youtube_url = str(evt.get("youtubeUrl") or existing_item.get("youtubeUrl") or "").strip() or None
    source_title = str(existing_item.get("sourceTitle") or "").strip() or None
    if lang_choice == "auto" and saved_lang in SUPPORTED_LANGUAGES:
        lang_choice = saved_lang

    if is_eventbridge and job_status == "FAILED":
        failure_reason = "Audio transcription failed."
        try:
            job_resp = _get_transcribe().get_transcription_job(TranscriptionJobName=job_name)
            reason = (job_resp.get("TranscriptionJob") or {}).get("FailureReason")
            if reason:
                failure_reason = f"Transcription failed: {str(reason)[:240]}"
        except Exception:
            pass
        failed = Recipe(
            recipeId=recipe_id,
            status="FAILED",
            title="Transcription failed",
            audioKey=audio_key,
            errorMessage=failure_reason,
        )
        _save_recipe_item(
            table,
            failed,
            language=saved_lang,
            created_at=created_at,
            owner_username=owner_username,
            owner_name=owner_name,
            youtube_url=youtube_url,
            source_title=source_title,
        )
        _log_event(recipe_id, "transcribe_failed", elapsedSec=round(time.monotonic() - t0, 2))
        return {"ok": False, "recipeId": recipe_id, "status": "FAILED"}

    if is_eventbridge and job_status != "COMPLETED":
        _log_event(recipe_id, "ignored_status", jobStatus=job_status)
        return {"ok": True, "recipeId": recipe_id, "ignoredStatus": job_status}

    try:
        if not is_eventbridge and youtube_url:
            _log_event(recipe_id, "youtube_download_started")
            _update_stage(table, recipe_id, "UPLOADING", "Downloading YouTube video...")
            max_mb = int(os.environ.get("MAX_UPLOAD_MB", str(MAX_UPLOAD_MB)))
            max_bytes = max_mb * 1024 * 1024
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                cookies_path = _maybe_fetch_yt_cookies(bucket, tmp_path)
                media_path, dl_title, canonical_url = download_youtube_media(
                    youtube_url,
                    tmp_path,
                    recipe_id,
                    max_duration_sec=MAX_DURATION_SEC,
                    max_bytes=max_bytes,
                    prefer_single_stream=not shutil.which("ffmpeg"),
                    cookies_file=cookies_path,
                )
                youtube_url = canonical_url
                if dl_title:
                    source_title = dl_title
                ext = media_path.suffix.lower() or ".mp4"
                audio_key = f"uploads/{recipe_id}{ext}"
                content_type = _MEDIA_CONTENT_TYPES.get(ext, "application/octet-stream")
                _get_s3().put_object(
                    Bucket=bucket,
                    Key=audio_key,
                    Body=media_path.read_bytes(),
                    ContentType=content_type,
                )
            table.update_item(
                Key={"recipeId": recipe_id},
                UpdateExpression="SET #st = :st, #ti = :ti, audioKey = :ak, youtubeUrl = :yt, sourceTitle = :src, updatedAt = :ts",
                ExpressionAttributeNames={"#st": "status", "#ti": "title"},
                ExpressionAttributeValues={
                    ":st": "TRANSCRIBING",
                    ":ti": "Transcribing audio...",
                    ":ak": audio_key,
                    ":yt": youtube_url,
                    ":src": source_title,
                    ":ts": int(time.time()),
                },
            )
            _log_event(recipe_id, "youtube_download_completed", audioKey=audio_key)

        if not is_eventbridge:
            _log_event(recipe_id, "stt_started", language=lang_choice)
            transcribe_data, resolved_lang, duration_sec, stt_used = _transcribe_audio_cloud(
                bucket=bucket,
                recipe_id=recipe_id,
                audio_key=audio_key,
                lang_choice=lang_choice,
            )
            if not resolved_lang and saved_lang in SUPPORTED_LANGUAGES:
                resolved_lang = saved_lang
            _log_event(recipe_id, "stt_completed", provider=stt_used, durationSec=round(duration_sec, 1))
        else:
            transcribe_data, job_info = _load_aws_transcribe_json(bucket, recipe_id, job_name)
            resolved_lang = _resolve_transcribe_language(transcribe_data, saved_lang, job_info)
            duration_sec = _estimate_duration_sec(transcribe_data)

        # Guard 1: Enforce max audio length after transcription
        if duration_sec > MAX_DURATION_SEC:
            too_long = Recipe(
                recipeId=recipe_id,
                status="FAILED",
                title="Audio clip too long",
                audioKey=audio_key,
                errorMessage=(
                    f"Clip is {int(duration_sec // 60)}m {int(duration_sec % 60)}s long. "
                    f"Please upload an audio clip up to {int(MAX_DURATION_SEC // 60)} minutes."
                ),
            )
            _save_recipe_item(
                table,
                too_long,
                language=resolved_lang,
                created_at=created_at,
                owner_username=owner_username,
                owner_name=owner_name,
                youtube_url=youtube_url,
                source_title=source_title,
            )
            _log_event(recipe_id, "duration_exceeded", durationSec=round(duration_sec, 1))
            return {"ok": False, "recipeId": recipe_id, "status": "FAILED"}

        # Guard 2: Reject silent / music-only clips (< 5 words)
        full_text = extract_transcript_text(transcribe_data)
        if len(full_text.split()) < 5:
            silent_recipe = Recipe(
                recipeId=recipe_id,
                status="FAILED",
                title="Not a Recipe Video",
                audioKey=audio_key,
                errorMessage=(
                    "No spoken recipe instructions were detected in this clip. "
                    "Please upload a recipe audio or video."
                ),
            )
            _save_recipe_item(
                table,
                silent_recipe,
                language=resolved_lang,
                not_recipe=True,
                created_at=created_at,
                owner_username=owner_username,
                owner_name=owner_name,
                youtube_url=youtube_url,
                source_title=source_title,
            )
            _log_event(recipe_id, "no_speech_detected", wordCount=len(full_text.split()))
            return {"ok": True, "recipeId": recipe_id, "status": "FAILED", "notRecipe": True}

        _log_event(recipe_id, "extracting_started")
        _update_stage(table, recipe_id, "EXTRACTING", "Extracting & grounding recipe...")

        os.environ["MODEL_PROVIDER"] = "bedrock"
        result = extract_and_verify(
            transcribe_data,
            recipe_id=recipe_id,
            audio_key=audio_key,
            model_id=model_id,
            region_name=region_name,
        )
        verified = result.recipe

        err_lower = (verified.errorMessage or "").lower()
        is_not_recipe = verified.status == "FAILED" and any(
            kw in err_lower for kw in ("cooking", "recipe", "food", "not a")
        )
        if is_not_recipe:
            not_recipe_item = Recipe(
                recipeId=recipe_id,
                status="FAILED",
                title="Not a Recipe Video",
                audioKey=audio_key,
                errorMessage=NOT_RECIPE_MESSAGE,
            )
            _save_recipe_item(
                table,
                not_recipe_item,
                language=resolved_lang,
                not_recipe=True,
                created_at=created_at,
                owner_username=owner_username,
                owner_name=owner_name,
                youtube_url=youtube_url,
                source_title=source_title,
            )
            _log_event(recipe_id, "not_recipe", elapsedSec=round(time.monotonic() - t0, 2))
            return {"ok": True, "recipeId": recipe_id, "status": "FAILED", "notRecipe": True}

        if (
            len(verified.ingredients) == 0
            and len(verified.steps) == 0
            and not verified.questions
        ):
            empty_recipe = Recipe(
                recipeId=recipe_id,
                status="FAILED",
                title=verified.title or "Extraction failed",
                audioKey=audio_key,
                errorMessage=(
                    "Detected speech, but could not verify ingredients or steps from the audio. "
                    "Please try a clearer recording."
                ),
            )
            _save_recipe_item(
                table,
                empty_recipe,
                language=resolved_lang,
                created_at=created_at,
                owner_username=owner_username,
                owner_name=owner_name,
                youtube_url=youtube_url,
                source_title=source_title,
            )
            _log_event(recipe_id, "empty_extraction", elapsedSec=round(time.monotonic() - t0, 2))
            return {"ok": False, "recipeId": recipe_id, "status": "FAILED"}

        judge_flagged = 0
        judge_enabled = os.environ.get("ENABLE_SUPPORT_JUDGE", "true").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        has_heard = any(i.state == "HEARD" for i in verified.ingredients) or any(
            s.state == "HEARD" for s in verified.steps
        )
        if judge_enabled and has_heard and (time.monotonic() - t0) < 130.0:
            _update_stage(table, recipe_id, "EXTRACTING", "Verifying quotes with support judge...")
            verified, judge_flagged = run_support_judge(
                verified,
                model_id=model_id,
                provider="bedrock",
                region_name=region_name,
            )

        # Question relevance filter (deterministic + optional Bedrock check for freeform questions)
        verified, removed_qs = filter_relevant_questions(
            verified,
            use_llm=((time.monotonic() - t0) < 145.0),
            model_id=model_id,
            provider="bedrock",
            region_name=region_name,
        )
        if removed_qs:
            verified.removedQuestions.extend(removed_qs)
            _log_event(recipe_id, "questions_filtered", removedCount=len(removed_qs))

        _save_recipe_item(
            table,
            verified,
            language=resolved_lang,
            not_recipe=False,
            created_at=created_at,
            owner_username=owner_username,
            owner_name=owner_name,
            youtube_url=youtube_url,
            source_title=source_title,
            model_id=model_id,
            region_name=region_name,
            use_curate_llm=(verified.status == "READY" and (time.monotonic() - t0) < 160.0),
        )
        _log_event(
            recipe_id,
            "completed",
            status=verified.status,
            ingredients=len(verified.ingredients),
            steps=len(verified.steps),
            questions=len(verified.questions),
            blocked=len(verified.blocked),
            judgeFlagged=judge_flagged,
            elapsedSec=round(time.monotonic() - t0, 2),
        )
        return {"ok": True, "recipeId": recipe_id, "status": verified.status}

    except Exception as exc:
        _log_event(
            recipe_id,
            "failed",
            errorType=type(exc).__name__,
            elapsedSec=round(time.monotonic() - t0, 2),
        )
        safe_msg = (
            str(exc)[:220]
            if isinstance(exc, (RuntimeError, ValueError))
            else f"Recipe processing failed ({type(exc).__name__}). Please try again."
        )
        failed = Recipe(
            recipeId=recipe_id,
            status="FAILED",
            title="Processing failed",
            audioKey=audio_key,
            errorMessage=safe_msg,
        )
        _save_recipe_item(
            table,
            failed,
            language=saved_lang,
            created_at=created_at,
            owner_username=owner_username,
            owner_name=owner_name,
            youtube_url=youtube_url,
            source_title=source_title,
        )
        return {"ok": False, "recipeId": recipe_id, "status": "FAILED"}
