"""Video validation, ffprobe inspection, and ffmpeg 25-fps normalization."""

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


class VideoValidationError(ValueError):
    """Raised when an uploaded video fails format, size, or duration checks."""


@dataclass(frozen=True)
class VideoMetadata:
    """Basic video stream metadata extracted via ffprobe."""

    duration_seconds: float
    fps: float
    width: int
    height: int


def _parse_rate(rate_str: str) -> float:
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_val = float(den)
        return float(num) / den_val if den_val else 0.0
    return float(rate_str) if rate_str else 0.0


def probe_video(video_path: Path) -> VideoMetadata:
    """Inspect a video file with ffprobe and return stream metadata."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,duration:format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise VideoValidationError(
            "Unable to read video file. Please upload a valid .mp4 or .webm clip."
        )

    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise VideoValidationError("Unable to parse video metadata.") from exc

    streams = info.get("streams") or []
    if not streams:
        raise VideoValidationError("No video stream found in the uploaded file.")

    stream = streams[0]
    raw_duration = stream.get("duration") or (info.get("format") or {}).get("duration")
    if raw_duration is None:
        # WebM streams from MediaRecorder sometimes omit container duration until remuxed.
        duration = _measure_duration_with_opencv(video_path)
    else:
        duration = float(raw_duration)

    if duration <= 0:
        raise VideoValidationError("Uploaded video appears empty (0 seconds).")

    return VideoMetadata(
        duration_seconds=duration,
        fps=_parse_rate(str(stream.get("r_frame_rate", "0"))),
        width=int(stream.get("width", 0)),
        height=int(stream.get("height", 0)),
    )


def _measure_duration_with_opencv(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if frames and frames > 0 and fps > 0:
            return float(frames / fps)
        count = 0
        while cap.grab():
            count += 1
        return float(count / fps) if count > 0 else 0.0
    finally:
        cap.release()


def validate_and_normalize_video(
    input_path: Path,
    output_path: Path,
    *,
    allowed_extensions: tuple[str, ...],
    max_duration_seconds: float,
    target_fps: int = 25,
) -> VideoMetadata:
    """Validate format/duration and convert the video to silent 25-fps MP4."""
    ext = input_path.suffix.lower()
    if ext not in allowed_extensions:
        allowed_label = ", ".join(allowed_extensions)
        raise VideoValidationError(
            f"Unsupported file type '{ext or 'unknown'}'. Allowed: {allowed_label}."
        )

    meta = probe_video(input_path)
    if meta.duration_seconds > max_duration_seconds:
        raise VideoValidationError(
            f"Video is too long ({meta.duration_seconds:.1f}s). "
            f"Please keep clips under {max_duration_seconds:.0f} seconds."
        )

    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-an",
        "-vf",
        f"fps={target_fps}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not output_path.exists():
        detail = proc.stderr.strip() or "ffmpeg failed to normalize video."
        raise VideoValidationError(f"Video conversion error: {detail}")

    normalized_meta = probe_video(output_path)
    if normalized_meta.duration_seconds > max_duration_seconds:
        raise VideoValidationError(
            f"Video is too long ({normalized_meta.duration_seconds:.1f}s). "
            f"Please keep clips under {max_duration_seconds:.0f} seconds."
        )
    return normalized_meta


def read_video_rgb(video_path: Path) -> np.ndarray:
    """Read all frames from a video as an RGB uint8 numpy array [T, H, W, 3]."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoValidationError("Unable to decode normalized video frames.")

    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(rgb)
    finally:
        cap.release()

    if not frames:
        raise VideoValidationError("Normalized video contains zero readable frames.")
    return np.stack(frames, axis=0)
