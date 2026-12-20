"""FastAPI application for the VisemeX-AI silent lip-to-text backend."""

from contextlib import asynccontextmanager
from pathlib import Path
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from visemex_server.config import Settings, load_settings
from visemex_server.jobs import JobManager, TranscriptionJob
from visemex_server.video_utils import VideoValidationError, validate_and_normalize_video
from visemex_server.vsr.engine import FaceNotFoundError, VisemeEngine


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    service: str
    version: str
    model_loaded: bool
    device: str


class PipelineStage(BaseModel):
    """Represents one stage of the silent lip-to-text pipeline."""

    id: str
    label: str
    status: str
    detail: str


class PipelineStatusResponse(BaseModel):
    """Current backend capabilities and pipeline readiness."""

    service: str
    model_loaded: bool
    active_model: str
    device: str
    max_upload_mb: int
    max_video_seconds: float
    target_fps: int
    allowed_extensions: list[str]
    stages: list[PipelineStage]


class TranscribeQueuedResponse(BaseModel):
    """Immediate async job handle returned by POST /api/transcribe."""

    job_id: str
    status: str
    filename: str
    size_bytes: int


class JobResultResponse(BaseModel):
    """Polling response returned by GET /api/result/{job_id}."""

    job_id: str
    status: str
    stage: str
    filename: str
    content_type: str | None
    size_bytes: int
    transcript: str | None = None
    polished_transcript: str | None = None
    confidence: float | None = None
    mouth_preview_data_url: str | None = None
    duration_seconds: float | None = None
    fps: int | None = None
    frame_count: int | None = None
    device: str | None = None
    processing_ms: int | None = None
    error: str | None = None


settings: Settings = load_settings()
engine = VisemeEngine(settings)
job_manager = JobManager(max_workers=1)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load Auto-AVSR + MediaPipe once on startup and release resources on exit."""
    settings.tmp_dir.mkdir(parents=True, exist_ok=True)
    engine.load()
    try:
        yield
    finally:
        job_manager.shutdown()


app = FastAPI(
    title="VisemeX-AI API",
    description="Backend API for silent lip movement to text generation.",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _process_transcription_job(
    job: TranscriptionJob,
    raw_path: Path,
    set_stage,
) -> dict:
    """Validate, ffmpeg-normalize to 25 fps, crop mouth with MediaPipe, and run Auto-AVSR."""
    normalized_path = settings.tmp_dir / f"{job.job_id}_25fps.mp4"
    try:
        set_stage("converting_fps")
        meta = validate_and_normalize_video(
            raw_path,
            normalized_path,
            allowed_extensions=settings.allowed_extensions,
            max_duration_seconds=settings.max_video_seconds,
            target_fps=settings.target_fps,
        )
        prediction = engine.predict(normalized_path, on_stage=set_stage)
        return {
            "transcript": prediction.transcript,
            "polished_transcript": prediction.polished_transcript,
            "confidence": prediction.confidence,
            "mouth_preview_data_url": prediction.mouth_preview_data_url,
            "duration_seconds": round(meta.duration_seconds, 2),
            "fps": settings.target_fps,
            "frame_count": prediction.frame_count,
            "device": prediction.device,
        }
    except (VideoValidationError, FaceNotFoundError):
        raise
    finally:
        raw_path.unlink(missing_ok=True)
        normalized_path.unlink(missing_ok=True)


@app.get("/", tags=["meta"])
def root() -> dict[str, str]:
    """Basic service entry point."""
    return {
        "name": "VisemeX-AI API",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["health"])
def health_check() -> HealthResponse:
    """Return service health and model readiness."""
    return HealthResponse(
        status="ok",
        service="visemex-server",
        version="0.2.0",
        model_loaded=engine.loaded,
        device=engine.device,
    )


@app.get("/api/pipeline", response_model=PipelineStatusResponse, tags=["pipeline"])
def get_pipeline_status() -> PipelineStatusResponse:
    """Return current VSR pipeline stage configuration."""
    return PipelineStatusResponse(
        service="visemex-server",
        model_loaded=engine.loaded,
        active_model=engine.active_model_label,
        device=engine.device,
        max_upload_mb=settings.max_upload_mb,
        max_video_seconds=settings.max_video_seconds,
        target_fps=settings.target_fps,
        allowed_extensions=list(settings.allowed_extensions),
        stages=[
            PipelineStage(
                id="capture",
                label="Upload & ffmpeg 25fps",
                status="ready",
                detail=f"Validates {', '.join(settings.allowed_extensions)} <= {settings.max_video_seconds:.0f}s and normalizes to {settings.target_fps} fps",
            ),
            PipelineStage(
                id="lip-roi",
                label="MediaPipe Mouth Crop",
                status="ready" if engine.loaded else "loading",
                detail="Detects face landmarks and aligns 96x96 mouth patches",
            ),
            PipelineStage(
                id="vsr-model",
                label="Auto-AVSR Inference",
                status="ready" if engine.loaded else "loading",
                detail=f"Loaded at startup on {engine.device}",
            ),
            PipelineStage(
                id="text-out",
                label="Async Job & Text Output",
                status="ready",
                detail="Returns job_id immediately; client polls GET /api/result/{id}",
            ),
        ],
    )


@app.post(
    "/api/transcribe",
    response_model=TranscribeQueuedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["inference"],
)
async def transcribe_lip_video(file: UploadFile = File(...)) -> TranscribeQueuedResponse:
    """Validate upload, save to disk, and enqueue async Auto-AVSR inference."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded filename.")

    ext = Path(file.filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        allowed_label = ", ".join(settings.allowed_extensions)
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext or 'unknown'}'. Only {allowed_label} files are accepted.",
        )

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    if len(payload) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {settings.max_upload_mb} MB upload limit.",
        )

    settings.tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_path = settings.tmp_dir / f"upload_{uuid.uuid4().hex[:12]}{ext}"
    raw_path.write_bytes(payload)

    job = job_manager.create_and_submit(
        filename=file.filename,
        content_type=file.content_type,
        size_bytes=len(payload),
        raw_path=raw_path,
        worker_fn=_process_transcription_job,
    )
    return TranscribeQueuedResponse(
        job_id=job.job_id,
        status=job.status,
        filename=job.filename,
        size_bytes=job.size_bytes,
    )


@app.get("/api/result/{job_id}", response_model=JobResultResponse, tags=["inference"])
def get_transcription_result(job_id: str) -> JobResultResponse:
    """Poll status and result of a queued transcription job."""
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    return JobResultResponse(
        job_id=job.job_id,
        status=job.status,
        stage=job.stage,
        filename=job.filename,
        content_type=job.content_type,
        size_bytes=job.size_bytes,
        transcript=job.transcript,
        polished_transcript=job.polished_transcript,
        confidence=job.confidence,
        mouth_preview_data_url=job.mouth_preview_data_url,
        duration_seconds=job.duration_seconds,
        fps=job.fps,
        frame_count=job.frame_count,
        device=job.device,
        processing_ms=job.processing_ms,
        error=job.error,
    )
