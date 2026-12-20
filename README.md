# Andaaz Se

Grounded spoken & video recipe extraction for Indian kitchens (English, Hindi, Telugu).  
Every extracted line links back to a timestamped moment in the original audio/video, and vague or unverified details become questions for the cook — never guesses.

## What's Built (Local Stack)

- **Audio + Video + Gesture Input**:
  - YouTube links (`<=480p mp4`, HLS and `m4a` fallback via `yt-dlp` + `deno` challenge solver).
  - Direct file upload (`M4A`, `MP3`, `WAV`, `FLAC`, `OGG`, `WebM`, `MP4`, `MOV`, up to **5 min / 25 MB**).
  - In-browser microphone recording (`MediaRecorder`) on **+ Add Recipe**.
- **Multimodal Extraction & Verification**:
  - Local Whisper (`whisper-cpp`) transcription for English, Hindi, and Telugu.
  - Local Vision Transformer-backed VLM (`qwen2.5vl:7b`) analyzes keyframes *before* extraction for hand gestures, visible ingredients, and on-screen text.
  - Local LLM (`qwen2.5:7b`) extracts a structured `DraftRecipe` using both speech and video notes.
  - Deterministic grounding verifier (`backend/agent/verify.py`) blocks invented numbers/units, flags vague phrases (`thoda sa`, `koncham`, `andaaz se`, etc.), and checks word confidences.
  - Second-pass **Support Judge** (`backend/agent/judge.py`) checks whether each quote semantically supports its English claim and flags drift as `UNCLEAR`.
- **Two-Page Web UI**:
  - **Recipes**: curated recipe search (text + voice search via Whisper), status/language filters, thumbnail cards.
  - **+ Add Recipe**: YouTube link, file upload, browser recording, or optional Transcribe JSON.
  - **Recipe Detail**: audio/video jump buttons, gesture/keyframe evidence, **Cooking Mode** (one step per screen), **Safe Scaling** (scales only `HEARD` quantities), spoken question recitation (`speechSynthesis`), voice answers (Whisper), and privacy **Delete**.
- **Storage Policy**:
  - Valid recipes persist in `local_data/recipes/`.
  - Non-recipes and failed runs are deleted immediately and never added to the library.
  - Uploaded media auto-expires after `MEDIA_RETENTION_DAYS` (default `7` days) while recipe JSON stays intact.

## Quick Start

From the repo root:

```bash
./aws/bin/uvicorn api.app:app --app-dir backend --reload --port 8000
```

Open `http://127.0.0.1:8000`.

### Environment Overrides

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_PROVIDER` | `ollama` | `ollama` (local) or `bedrock` (AWS) |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Local extractor & support judge model |
| `OLLAMA_VISION_MODEL` | `qwen2.5vl:7b` | Local video keyframe & gesture model |
| `ENABLE_SUPPORT_JUDGE` | `true` | Enable/disable second-pass semantic judge |
| `MAX_DURATION_SEC` | `300` | Max clip duration (5 minutes) |
| `MAX_UPLOAD_MB` | `25` | Max upload file size |
| `MEDIA_RETENTION_DAYS` | `7` | Auto-expire stored media after N days |
| `MAX_VIDEO_FRAMES` | `8` | Max keyframes analyzed per video |

## Tests & Evaluation

```bash
# Deterministic verifier + judge unit tests
./aws/bin/pytest backend/tests/test_verify.py -v

# Offline baseline vs. grounded + support judge benchmark
./aws/bin/python backend/eval_baseline.py

# Live Ollama evaluation on a Transcribe JSON file
./aws/bin/python backend/eval_baseline.py --transcript path/to/transcript.json
```

## Honest Limits (Before AWS Deployment)

- Cloud deployment (`template.yaml`, S3, DynamoDB, API Gateway/Lambda, Step Functions, Cognito, CI/CD) is deferred until AWS integration.
- Offline benchmark numbers test planted hallucinations; real-world WER and ungrounded rates still require a hand-labelled gold set of 10–30+ family recordings.
- Local Whisper quality on noisy Indic speech benefits from clear audio and the stronger `ggml-large-v3-turbo-q5_0.bin` model.
