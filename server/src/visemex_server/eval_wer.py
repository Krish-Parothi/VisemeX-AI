"""Word Error Rate (WER) & Character Error Rate (CER) evaluation utility."""

import argparse
import csv
import json
from pathlib import Path
import re
import time

from jiwer import cer as compute_cer
from jiwer import wer as compute_wer

from visemex_server.config import load_settings
from visemex_server.video_utils import validate_and_normalize_video
from visemex_server.vsr.engine import VisemeEngine


def normalize_text(text: str) -> str:
    """Normalize transcript text (lowercase, strip punctuation, collapse whitespace)."""
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def load_manifest(manifest_path: Path) -> list[tuple[Path, str]]:
    """Load (video_path, reference_text) pairs from CSV or JSONL."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    items: list[tuple[Path, str]] = []
    if manifest_path.suffix.lower() == ".jsonl":
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            video_path = Path(row["video_path"])
            if not video_path.is_absolute():
                video_path = (manifest_path.parent / video_path).resolve()
            items.append((video_path, str(row["reference"])))
        return items

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_path = row.get("video_path") or row.get("path") or ""
            ref = row.get("reference") or row.get("transcript") or ""
            if not raw_path or not ref:
                continue
            video_path = Path(raw_path)
            if not video_path.is_absolute():
                video_path = (manifest_path.parent / video_path).resolve()
            items.append((video_path, ref))
    return items


def evaluate_manifest(manifest_path: Path, output_json: Path | None = None) -> dict:
    """Run Auto-AVSR inference over a test manifest and report corpus WER & CER."""
    samples = load_manifest(manifest_path)
    if not samples:
        raise ValueError(f"No valid (video_path, reference) rows found in {manifest_path}")

    settings = load_settings()
    settings.tmp_dir.mkdir(parents=True, exist_ok=True)
    engine = VisemeEngine(settings)
    engine.load()

    refs: list[str] = []
    hyps: list[str] = []
    results: list[dict] = []

    for idx, (video_path, reference) in enumerate(samples, start=1):
        norm_video = settings.tmp_dir / f"eval_{idx}_{video_path.stem}.mp4"
        t0 = time.perf_counter()
        try:
            validate_and_normalize_video(
                video_path,
                norm_video,
                allowed_extensions=settings.allowed_extensions,
                max_duration_seconds=max(settings.max_video_seconds, 60.0),
                target_fps=settings.target_fps,
            )
            prediction = engine.predict(norm_video)
            raw_hyp = prediction.transcript
            confidence = prediction.confidence
            error_msg = None
        except Exception as exc:
            raw_hyp = ""
            confidence = 0.0
            error_msg = str(exc)
        finally:
            norm_video.unlink(missing_ok=True)

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        norm_ref = normalize_text(reference)
        norm_hyp = normalize_text(raw_hyp)
        sample_wer = float(compute_wer(norm_ref, norm_hyp)) if norm_ref else 0.0

        refs.append(norm_ref)
        hyps.append(norm_hyp)
        record = {
            "video": str(video_path),
            "reference": norm_ref,
            "hypothesis": norm_hyp,
            "wer": round(sample_wer, 4),
            "confidence": confidence,
            "latency_ms": elapsed_ms,
            "error": error_msg,
        }
        results.append(record)
        print(
            f"[{idx}/{len(samples)}] WER={sample_wer:.2%} | "
            f"REF='{norm_ref}' | HYP='{norm_hyp}' ({elapsed_ms}ms)"
        )

    corpus_wer = float(compute_wer(refs, hyps))
    corpus_cer = float(compute_cer(refs, hyps))
    summary = {
        "samples": len(samples),
        "corpus_wer": round(corpus_wer, 4),
        "corpus_cer": round(corpus_cer, 4),
        "results": results,
    }
    print(f"\nCorpus WER: {corpus_wer:.2%} | Corpus CER: {corpus_cer:.2%}")

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved detailed evaluation report to {output_json}")
    return summary


def main() -> None:
    """CLI entry point for WER evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate VisemeX-AI Auto-AVSR WER on a CSV/JSONL test set."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to CSV (video_path,reference) or JSONL test manifest.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path for detailed per-sample scores.",
    )
    args = parser.parse_args()
    evaluate_manifest(args.manifest, args.output)


if __name__ == "__main__":
    main()
