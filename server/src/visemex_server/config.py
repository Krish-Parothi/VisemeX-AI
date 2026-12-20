"""Configuration helpers for VisemeX-AI backend."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

SERVER_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(SERVER_ROOT / ".env")


def _parse_origins(raw: str) -> list[str]:
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    cors_origins: list[str]
    models_dir: Path
    tmp_dir: Path
    hf_repo_id: str
    model_config_relpath: str
    device: str
    target_fps: int
    max_upload_mb: int
    max_video_seconds: float
    allowed_extensions: tuple[str, ...]
    auto_download_model: bool
    llm_api_url: str | None
    llm_api_key: str | None
    llm_model: str

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def auto_avsr_dir(self) -> Path:
        return self.models_dir / "auto_avsr"


def load_settings() -> Settings:
    """Build Settings instance from environment with sensible defaults."""
    models_dir = Path(os.getenv("VISEMEX_MODELS_DIR", str(SERVER_ROOT / "models")))
    tmp_dir = Path(os.getenv("VISEMEX_TMP_DIR", str(SERVER_ROOT / "tmp")))
    raw_exts = os.getenv("VISEMEX_ALLOWED_EXTENSIONS", ".mp4,.webm")
    allowed_exts = tuple(
        ext.strip().lower() if ext.strip().startswith(".") else f".{ext.strip().lower()}"
        for ext in raw_exts.split(",")
        if ext.strip()
    )

    return Settings(
        cors_origins=_parse_origins(
            os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
        ),
        models_dir=models_dir,
        tmp_dir=tmp_dir,
        hf_repo_id=os.getenv("VISEMEX_HF_REPO_ID", "mpc001/auto_avsr"),
        model_config_relpath=os.getenv(
            "VISEMEX_MODEL_CONFIG", "configs/LRS3_V_WER19.1.ini"
        ),
        device=os.getenv("VISEMEX_DEVICE", "auto"),
        target_fps=int(os.getenv("VISEMEX_TARGET_FPS", "25")),
        max_upload_mb=int(os.getenv("VISEMEX_MAX_UPLOAD_MB", "50")),
        max_video_seconds=float(os.getenv("VISEMEX_MAX_VIDEO_SECONDS", "15.0")),
        allowed_extensions=allowed_exts,
        auto_download_model=os.getenv("VISEMEX_AUTO_DOWNLOAD", "true").lower() == "true",
        llm_api_url=os.getenv("VISEMEX_LLM_API_URL") or None,
        llm_api_key=os.getenv("VISEMEX_LLM_API_KEY") or None,
        llm_model=os.getenv("VISEMEX_LLM_MODEL", "gpt-4o-mini"),
    )
