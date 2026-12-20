# VisemeX-AI

**VisemeX-AI** is an AI-powered silent lip-reading project built to bridge communication when audio isn't available or reliable. Whether supporting assistive speech technology, working in loud environments, or enabling silent human-computer interaction, its core goal is accurately turning visual lip movement into readable text.

---

## Features

- **Silent Visual Speech Recognition:** Converts silent lip movements into English text using **Auto-AVSR (`LRS3_V_WER19.1`)** loaded once at server startup (CUDA GPU when available, or CPU fallback).
- **Face & Mouth ROI Extraction:** Uses **MediaPipe** to detect faces and align `96×96` mouth crops, returning an animated GIF preview alongside predictions—or a clear prompt (`"face not found, face the camera in good light"`) when no face is visible.
- **Upload Validation & Normalization:** Accepts `.mp4` and `.webm` clips (up to 15s / 50 MB by default), strips audio, and standardizes video to `25 fps` with `ffmpeg`.
- **Non-Blocking Async Inference:** `POST /api/transcribe` immediately returns a `job_id`, while the client polls `GET /api/result/{job_id}` for stage progress, transcript, and confidence score.
- **Webcam & File Upload UI:** Record a 5–10 second silent webcam clip directly in the browser or upload an existing video clip.
- **WER / CER Evaluation CLI:** Measure Word Error Rate and Character Error Rate across a CSV or JSONL test manifest.
- **Optional LLM Cleanup:** Configurable post-processing pass via any OpenAI-compatible `/chat/completions` endpoint.

---

## Project Structure

```text
VisemeX-AI/
├── server/                     # uv Python 3.12 + FastAPI backend
│   ├── src/visemex_server/
│   │   ├── app.py              # FastAPI routes & startup lifespan model load
│   │   ├── config.py           # Environment settings loader
│   │   ├── jobs.py             # Background inference job queue
│   │   ├── video_utils.py      # ffprobe validation & ffmpeg 25-fps conversion
│   │   ├── eval_wer.py         # WER / CER CLI evaluator
│   │   └── vsr/                # Auto-AVSR download, engine, optional LLM pass
│   ├── tests/test_backend.py   # Backend unit tests
│   ├── .env.example
│   ├── Dockerfile
│   └── pyproject.toml
├── client/                     # Next.js 16 + TypeScript + Tailwind frontend
│   ├── src/
│   │   ├── app/                # App Router layout & entry page
│   │   ├── components/         # VisemeWorkspace UI
│   │   └── lib/api.ts          # Typed backend API helpers
│   ├── .env.example
│   ├── Dockerfile
│   └── package.json
└── docker-compose.yml
```

---

## Prerequisites

- **Python 3.12** & [`uv`](https://docs.astral.sh/uv/)
- **Node.js** & `npm`
- **FFmpeg** (`ffmpeg` and `ffprobe` on `PATH`)
- *(Recommended)* NVIDIA GPU with CUDA drivers for fast inference

---

## Quick Start (Local)

### 1. Backend (`server/`)

```powershell
# Install dependencies (including CUDA PyTorch & MediaPipe)
uv --directory server sync

# Start server (downloads Auto-AVSR LRS3_V_WER19.1 weights on first run)
uv --directory server run visemex-server
```

For hot-reload during development:

```powershell
uv --directory server run uvicorn visemex_server.app:app --reload --reload-dir src --host 0.0.0.0 --port 8000
```

Backend runs at `http://localhost:8000` (Swagger docs at `http://localhost:8000/docs`).

### 2. Frontend (`client/`)

```powershell
npm --prefix client install
npm --prefix client run dev
```

Open `http://localhost:3000` in your browser.

---

## Quick Start (Docker)

```powershell
cp server/.env.example server/.env
docker compose up --build
```

---

## Environment Configuration

- Copy `server/.env.example` to `server/.env` to customize:
  - `CORS_ORIGINS` (default `http://localhost:3000,http://127.0.0.1:3000`)
  - `VISEMEX_DEVICE` (`auto`, `cuda:0`, or `cpu`)
  - `VISEMEX_MAX_UPLOAD_MB` (`50`), `VISEMEX_MAX_VIDEO_SECONDS` (`15.0`), `VISEMEX_TARGET_FPS` (`25`)
  - `VISEMEX_LLM_API_URL`, `VISEMEX_LLM_API_KEY`, `VISEMEX_LLM_MODEL` *(optional LLM correction)*
- Copy `client/.env.example` to `client/.env.local` if the backend runs on a non-default URL (`NEXT_PUBLIC_API_URL=http://localhost:8000`).

---

## API Endpoints

- `GET /health` — Service status, model readiness, and active device
- `GET /api/pipeline` — Pipeline configuration and stage readiness
- `POST /api/transcribe` — Accepts `.mp4` / `.webm` file upload, returns HTTP `202` with `job_id`
- `GET /api/result/{job_id}` — Poll status, mouth ROI preview GIF, transcript, and confidence

---

## WER Evaluation & Tests

Run WER/CER evaluation on a CSV (`video_path,reference`) or JSONL manifest:

```powershell
uv --directory server run visemex-eval --manifest path/to/test.csv --output results.json
```

Run backend unit tests and frontend checks:

```powershell
uv --directory server run --no-sync python -m unittest discover -s tests -v
npm --prefix client run lint
```

---

## Model Notes

The default `LRS3_V_WER19.1` checkpoint (`mpc001/auto_avsr`) is trained on English speech datasets (LRS2, LRS3, VoxCeleb2, AVSpeech). Best results occur with front-facing, well-lit English speech clips.
