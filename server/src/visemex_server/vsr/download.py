"""Download and verify Auto-AVSR inference files and VSR weights."""

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import snapshot_download

VSR_ALLOW_PATTERNS = [
    "configs/LRS3_V_WER19.1.ini",
    "benchmarks/LRS3/models/LRS3_V_WER19.1/model.json",
    "benchmarks/LRS3/models/LRS3_V_WER19.1/model.pth",
    "espnet/**/*.py",
    "pipelines/model.py",
    "pipelines/data/transforms.py",
    "pipelines/detectors/mediapipe/*.py",
    "pipelines/detectors/mediapipe/20words_mean_face.npy",
    "pipelines/metrics/measures.py",
    "pipelines/tokens/unigram5000_units.txt",
]


def ensure_auto_avsr_assets(
    target_dir: Path,
    *,
    repo_id: str = "mpc001/auto_avsr",
    auto_download: bool = True,
) -> Path:
    """Ensure the Auto-AVSR VSR checkpoint and runtime modules exist locally."""
    model_weights = (
        target_dir / "benchmarks" / "LRS3" / "models" / "LRS3_V_WER19.1" / "model.pth"
    )
    model_conf = (
        target_dir / "benchmarks" / "LRS3" / "models" / "LRS3_V_WER19.1" / "model.json"
    )
    ini_conf = target_dir / "configs" / "LRS3_V_WER19.1.ini"

    if model_weights.is_file() and model_conf.is_file() and ini_conf.is_file():
        return target_dir

    if not auto_download:
        raise FileNotFoundError(
            f"Auto-AVSR weights not found under {target_dir}. "
            "Set VISEMEX_AUTO_DOWNLOAD=true or download benchmarks/LRS3/models/LRS3_V_WER19.1."
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="space",
        local_dir=str(target_dir),
        allow_patterns=VSR_ALLOW_PATTERNS,
    )

    if not model_weights.is_file():
        raise FileNotFoundError(f"Missing downloaded checkpoint: {model_weights}")
    return target_dir
