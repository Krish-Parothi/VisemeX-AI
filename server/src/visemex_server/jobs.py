"""Async background job queue for lip-reading inference requests."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Any, Callable
import uuid


@dataclass
class TranscriptionJob:
    """Represents the lifecycle and result of one video transcription job."""

    job_id: str
    filename: str
    content_type: str | None
    size_bytes: int
    status: str = "queued"
    stage: str = "queued"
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
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


class JobManager:
    """Manages queued background video transcription tasks."""

    def __init__(self, max_workers: int = 1) -> None:
        self._jobs: dict[str, TranscriptionJob] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="vsr-job")

    def create_and_submit(
        self,
        *,
        filename: str,
        content_type: str | None,
        size_bytes: int,
        raw_path: Path,
        worker_fn: Callable[[TranscriptionJob, Path, Callable[[str], None]], dict[str, Any]],
    ) -> TranscriptionJob:
        """Register a job and dispatch it to the background worker pool."""
        job_id = uuid.uuid4().hex[:12]
        job = TranscriptionJob(
            job_id=job_id,
            filename=filename,
            content_type=content_type,
            size_bytes=size_bytes,
        )
        with self._lock:
            self._jobs[job_id] = job

        self._executor.submit(self._run_job, job_id, raw_path, worker_fn)
        return job

    def _update_job(self, job_id: str, **updates: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            for key, value in updates.items():
                setattr(job, key, value)
            job.updated_at = time.time()

    def _run_job(
        self,
        job_id: str,
        raw_path: Path,
        worker_fn: Callable[[TranscriptionJob, Path, Callable[[str], None]], dict[str, Any]],
    ) -> None:
        start = time.perf_counter()
        job = self.get(job_id)
        if job is None:
            return

        def set_stage(stage_name: str) -> None:
            self._update_job(job_id, status="processing", stage=stage_name)

        try:
            self._update_job(job_id, status="processing", stage="validating")
            result = worker_fn(job, raw_path, set_stage)
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            self._update_job(
                job_id,
                status="completed",
                stage="completed",
                processing_ms=elapsed_ms,
                **result,
            )
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            self._update_job(
                job_id,
                status="failed",
                stage="failed",
                processing_ms=elapsed_ms,
                error=str(exc) or "Lip-reading inference failed.",
            )

    def get(self, job_id: str) -> TranscriptionJob | None:
        """Retrieve a copy/reference of a job by ID."""
        with self._lock:
            return self._jobs.get(job_id)

    def shutdown(self) -> None:
        """Shutdown background worker pool cleanly."""
        self._executor.shutdown(wait=False, cancel_futures=True)
