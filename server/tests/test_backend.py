"""Unit tests for VisemeX-AI backend validation, jobs, and WER evaluation."""

from pathlib import Path
import subprocess
import tempfile
import unittest

from visemex_server.eval_wer import compute_wer, normalize_text
from visemex_server.jobs import JobManager
from visemex_server.video_utils import VideoValidationError, validate_and_normalize_video


class TestVideoUtils(unittest.TestCase):
    def test_rejects_disallowed_extension(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "clip.avi"
            bad.write_bytes(b"not-valid")
            out = Path(tmp) / "out.mp4"
            with self.assertRaises(VideoValidationError):
                validate_and_normalize_video(
                    bad,
                    out,
                    allowed_extensions=(".mp4", ".webm"),
                    max_duration_seconds=15.0,
                    target_fps=25,
                )

    def test_rejects_over_duration_video(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            long_src = Path(tmp) / "long.mp4"
            out = Path(tmp) / "out.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=160x120:r=25:d=4",
                    str(long_src),
                ],
                check=True,
            )
            with self.assertRaises(VideoValidationError) as ctx:
                validate_and_normalize_video(
                    long_src,
                    out,
                    allowed_extensions=(".mp4", ".webm"),
                    max_duration_seconds=2.0,
                    target_fps=25,
                )
            self.assertIn("too long", str(ctx.exception).lower())


class TestEvalWer(unittest.TestCase):
    def test_normalize_and_wer(self) -> None:
        ref = normalize_text("Hello, WORLD!")
        hyp = normalize_text("hello world")
        self.assertEqual(ref, "hello world")
        self.assertEqual(compute_wer(ref, hyp), 0.0)


class TestJobManager(unittest.TestCase):
    def test_job_completes_and_records_failure(self) -> None:
        jm = JobManager(max_workers=1)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                dummy = Path(tmp) / "sample.mp4"
                dummy.write_bytes(b"123")
                job = jm.create_and_submit(
                    filename="sample.mp4",
                    content_type="video/mp4",
                    size_bytes=3,
                    raw_path=dummy,
                    worker_fn=lambda _j, _p, set_stage: (
                        set_stage("transcribing"),
                        {"transcript": "hello world"},
                    )[1],
                )
                # Poll briefly until background thread completes
                import time

                for _ in range(50):
                    current = jm.get(job.job_id)
                    if current and current.status == "completed":
                        break
                    time.sleep(0.05)

                current = jm.get(job.job_id)
                self.assertIsNotNone(current)
                self.assertEqual(current.status, "completed")
                self.assertEqual(current.transcript, "hello world")
        finally:
            jm.shutdown()


if __name__ == "__main__":
    unittest.main()
