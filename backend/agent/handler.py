from __future__ import annotations

import json
import logging
import os
import re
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
from agent.video_bedrock import (
    VIDEO_EXT_TO_BEDROCK_FORMAT,
    analyze_video_bedrock,
    attach_visual_evidence,
)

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

_S3_CLIENT = None
_DDB_TABLE = None
_TRANSCRIBE_CLIENT = None


def _get_s3():
    """Returns a cached S3 client."""
    global _S3_CLIENT
    if _S3_CLIENT is None:
        _S3_CLIENT = boto3.client("s3", region_name=os.environ.get("AWS_REGION", AWS_REGION))
    return _S3_CLIENT


def _get_table(table_name: Optional[str] = None):
    """Returns a cached DynamoDB Recipes Table resource."""
    global _DDB_TABLE
    name = table_name or os.environ.get("TABLE_NAME", TABLE_NAME)
    if _DDB_TABLE is None or _DDB_TABLE.name != name:
        _DDB_TABLE = boto3.resource("dynamodb", region_name=os.environ.get("AWS_REGION", AWS_REGION)).Table(name)
    return _DDB_TABLE


def _get_transcribe():
    """Returns a cached Amazon Transcribe client."""
    global _TRANSCRIBE_CLIENT
    if _TRANSCRIBE_CLIENT is None:
        _TRANSCRIBE_CLIENT = boto3.client("transcribe", region_name=os.environ.get("AWS_REGION", AWS_REGION))
    return _TRANSCRIBE_CLIENT


def _log_event(recipe_id: str, stage: str, **fields: Any) -> None:
    """Privacy-safe structured log: never logs raw transcript text, quotes, or secrets."""
    payload = {"recipeId": recipe_id, "stage": stage, **fields}
    logger.info(json.dumps(payload, ensure_ascii=False))


def _extract_recipe_id(job_name: str) -> Optional[str]:
    """Extracts and validates the 32-hex-char recipeId from a Transcribe job name."""
    if not job_name:
        return None
    candidate = job_name[len(JOB_PREFIX) :] if job_name.startswith(JOB_PREFIX) else job_name
    return candidate if _RECIPE_ID_RE.fullmatch(candidate) else None


def _estimate_duration_sec(transcribe_data: dict[str, Any]) -> float:
    """Estimates total media duration in seconds from Transcribe segment or word timestamps."""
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
    """Builds the polished curatedRecipe summary via Bedrock or deterministic fallback."""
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
    """Downloads uploaded S3 media, runs Sarvam/Groq STT, and archives Transcribe JSON to S3."""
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
    """Maps Amazon Transcribe language metadata into our supported short codes (`en`/`hi`/`te`)."""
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
    """Extracts an object key from an `s3://` or HTTPS S3 URL if it belongs to `expected_bucket`."""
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
    """Loads completed Amazon Transcribe output JSON from S3 for EventBridge jobs."""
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


def _delete_s3_keys(bucket: str, keys: list[str]) -> None:
    """Best-effort cleanup of temporary S3 objects (e.g. rejected keyframe images)."""
    if not bucket or not keys:
        return
    s3 = _get_s3()
    for key in keys:
        if not key:
            continue
        try:
            s3.delete_object(Bucket=bucket, Key=key)
        except Exception:
            pass


def _first_thumbnail_key(recipe: Recipe, fallback_keys: list[str]) -> Optional[str]:
    """Returns the first visual evidence frame key, or falls back to the first uploaded keyframe."""
    for ing in recipe.ingredients:
        if ing.visualEvidence and ing.visualEvidence.frameUrl:
            return ing.visualEvidence.frameUrl
    for step in recipe.steps:
        if step.visualEvidence and step.visualEvidence.frameUrl:
            return step.visualEvidence.frameUrl
    return fallback_keys[0] if fallback_keys else None


def _save_recipe_item(
    table: Any,
    recipe: Recipe,
    *,
    language: Optional[str] = None,
    not_recipe: bool = False,
    created_at: Any = None,
    owner_username: Optional[str] = None,
    owner_name: Optional[str] = None,
    thumbnail_key: Optional[str] = None,
    frame_keys: Optional[list[str]] = None,
    has_video: Optional[bool] = None,
    model_id: str = DEFAULT_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    use_curate_llm: bool = False,
) -> None:
    """Persists a verified or failed Recipe record with metadata into DynamoDB."""
    if language:
        recipe.language = language
        recipe.languageLabel = SUPPORTED_LANGUAGES.get(language)
    if owner_username and not recipe.ownerUsername:
        recipe.ownerUsername = str(owner_username)
    if owner_name and not recipe.ownerName:
        recipe.ownerName = str(owner_name)
    elif recipe.ownerUsername and not recipe.ownerName:
        recipe.ownerName = recipe.ownerUsername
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
    if thumbnail_key:
        item["thumbnailKey"] = thumbnail_key
    if frame_keys:
        item["frameKeys"] = list(frame_keys)
    if has_video is not None:
        item["hasVideo"] = bool(has_video)
    if created_at is not None:
        item["createdAt"] = created_at
    item["updatedAt"] = int(time.time())
    table.put_item(Item=item)


def _update_stage(table: Any, recipe_id: str, status: str, title: str) -> None:
    """Updates recipe status and progress title in DynamoDB for UI polling."""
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
    raw_has_video = evt.get("hasVideo") if "hasVideo" in evt else existing_item.get("hasVideo")
    has_video: Optional[bool] = bool(raw_has_video) if raw_has_video is not None else None
    raw_frame_keys = evt.get("frameKeys") if "frameKeys" in evt else existing_item.get("frameKeys")
    frame_keys = [
        str(k)
        for k in (raw_frame_keys or [])
        if isinstance(k, str) and k.startswith(f"frames/{recipe_id}/")
    ][:8]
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
            frame_keys=frame_keys,
            has_video=has_video,
        )
        _log_event(recipe_id, "transcribe_failed", elapsedSec=round(time.monotonic() - t0, 2))
        return {"ok": False, "recipeId": recipe_id, "status": "FAILED"}

    if is_eventbridge and job_status != "COMPLETED":
        _log_event(recipe_id, "ignored_status", jobStatus=job_status)
        return {"ok": True, "recipeId": recipe_id, "ignoredStatus": job_status}

    try:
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
            )
            _log_event(recipe_id, "duration_exceeded", durationSec=round(duration_sec, 1))
            return {"ok": False, "recipeId": recipe_id, "status": "FAILED"}

        # Guard 1: Reject silent / music-only clips (< 5 words)
        full_text = extract_transcript_text(transcribe_data)
        if len(full_text.split()) < 5:
            _delete_s3_keys(bucket, frame_keys)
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
            )
            _log_event(recipe_id, "no_speech_detected", wordCount=len(full_text.split()))
            return {"ok": True, "recipeId": recipe_id, "status": "FAILED", "notRecipe": True}

        # Pre-extraction Bedrock multimodal video & gesture analysis (Nova 2 Lite)
        visual_by_seg = {}
        video_is_cooking: Optional[bool] = None
        media_ext = Path(audio_key).suffix.lower()
        should_try_video = (
            has_video is not False
            and (media_ext in VIDEO_EXT_TO_BEDROCK_FORMAT or bool(frame_keys))
            and (time.monotonic() - t0) < 150.0
        )
        if should_try_video:
            video_bytes: Optional[bytes] = None
            if bucket and media_ext in VIDEO_EXT_TO_BEDROCK_FORMAT:
                try:
                    video_bytes = _get_s3().get_object(Bucket=bucket, Key=audio_key)["Body"].read()
                except Exception:
                    video_bytes = None
            frame_images: list[tuple[str, bytes]] = []
            if bucket and frame_keys and (not video_bytes or len(video_bytes) > 24 * 1024 * 1024):
                s3_cli = _get_s3()
                for fk in frame_keys:
                    try:
                        frame_images.append((fk, s3_cli.get_object(Bucket=bucket, Key=fk)["Body"].read()))
                    except Exception:
                        pass

            if video_bytes or frame_images:
                _update_stage(table, recipe_id, "EXTRACTING", "Analyzing video frames & gestures...")
                vision_model = os.environ.get("VISION_MODEL_ID", "").strip() or model_id
                visual_by_seg, video_is_cooking = analyze_video_bedrock(
                    transcribe_data,
                    video_bytes=video_bytes,
                    video_ext=media_ext,
                    frame_keys=frame_keys,
                    frame_images=frame_images,
                    model_id=vision_model,
                    region_name=region_name,
                    explicit_has_video=has_video,
                    s3_video_uri=f"s3://{bucket}/{audio_key}" if bucket else None,
                )
                _log_event(
                    recipe_id,
                    "vision_completed",
                    visualSegments=len(visual_by_seg),
                    videoIsCooking=video_is_cooking,
                    frameCount=len(frame_keys),
                )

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

        # Guard 2: Joint audio + video (Bedrock Vision) recipe decision with mismatch reporting
        err_lower = (verified.errorMessage or "").lower()
        flagged_by_model = verified.status == "FAILED" and any(
            kw in err_lower for kw in ("cooking", "recipe", "food", "not a")
        )
        audio_is_cooking = not flagged_by_model

        if video_is_cooking is not None and audio_is_cooking != video_is_cooking:
            _delete_s3_keys(bucket, frame_keys)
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
            mismatch_item = Recipe(
                recipeId=recipe_id,
                status="FAILED",
                title="Not a Recipe Video",
                audioKey=audio_key,
                errorMessage=mismatch_msg,
            )
            _save_recipe_item(
                table,
                mismatch_item,
                language=resolved_lang,
                not_recipe=True,
                created_at=created_at,
                owner_username=owner_username,
                owner_name=owner_name,
            )
            _log_event(
                recipe_id,
                "not_recipe_mismatch",
                audioIsCooking=audio_is_cooking,
                videoIsCooking=video_is_cooking,
                elapsedSec=round(time.monotonic() - t0, 2),
            )
            return {"ok": True, "recipeId": recipe_id, "status": "FAILED", "notRecipe": True}

        if not audio_is_cooking and video_is_cooking is False:
            _delete_s3_keys(bucket, frame_keys)
            both_not_recipe = Recipe(
                recipeId=recipe_id,
                status="FAILED",
                title="Not a Recipe Video",
                audioKey=audio_key,
                errorMessage="Neither the audio nor the video appears to be a recipe. Please upload a recipe video.",
            )
            _save_recipe_item(
                table,
                both_not_recipe,
                language=resolved_lang,
                not_recipe=True,
                created_at=created_at,
                owner_username=owner_username,
                owner_name=owner_name,
            )
            _log_event(recipe_id, "not_recipe", elapsedSec=round(time.monotonic() - t0, 2))
            return {"ok": True, "recipeId": recipe_id, "status": "FAILED", "notRecipe": True}

        if not audio_is_cooking:
            _delete_s3_keys(bucket, frame_keys)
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
                frame_keys=frame_keys,
                has_video=has_video,
            )
            _log_event(recipe_id, "empty_extraction", elapsedSec=round(time.monotonic() - t0, 2))
            return {"ok": False, "recipeId": recipe_id, "status": "FAILED"}

        verified = attach_visual_evidence(verified, visual_by_seg)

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

        thumbnail_key = _first_thumbnail_key(verified, frame_keys)
        _save_recipe_item(
            table,
            verified,
            language=resolved_lang,
            not_recipe=False,
            created_at=created_at,
            owner_username=owner_username,
            owner_name=owner_name,
            thumbnail_key=thumbnail_key,
            frame_keys=frame_keys,
            has_video=has_video,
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
            frame_keys=frame_keys,
            has_video=has_video,
        )
        return {"ok": False, "recipeId": recipe_id, "status": "FAILED"}
