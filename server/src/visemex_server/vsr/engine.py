"""Startup-loaded Auto-AVSR + MediaPipe lip-reading inference engine."""

import argparse
import base64
from configparser import ConfigParser
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import sys
import threading
from typing import Callable

import mediapipe as mp
import numpy as np
from PIL import Image
import torch
import torchvision

from visemex_server.config import Settings
from visemex_server.video_utils import read_video_rgb
from visemex_server.vsr.download import ensure_auto_avsr_assets
from visemex_server.vsr.llm_postprocess import polish_transcript_with_llm


class FaceNotFoundError(RuntimeError):
    """Raised when no usable face/mouth region is detected in the video."""


@dataclass(frozen=True)
class PredictionResult:
    """Output produced for a single silent video clip."""

    transcript: str
    polished_transcript: str | None
    confidence: float | None
    mouth_preview_data_url: str | None
    frame_count: int
    device: str


def _build_video_transform() -> torch.nn.Sequential:
    return torch.nn.Sequential(
        torchvision.transforms.CenterCrop(88),
        torchvision.transforms.Normalize(0.421, 0.165),
    )


def _preprocess_mouth_frames(mouth_frames: np.ndarray) -> torch.Tensor:
    """Convert [T, 96, 96] grayscale uint8 mouth patches into [1, T, 88, 88] tensor."""
    tensor = torch.from_numpy(mouth_frames).unsqueeze(0).float() / 255.0
    transform = _build_video_transform()
    return transform(tensor)


def _encode_mouth_preview_gif(mouth_frames: np.ndarray, max_frames: int = 40) -> str | None:
    """Create a lightweight animated GIF preview of the 96x96 mouth crop sequence."""
    if len(mouth_frames) == 0:
        return None

    indices = np.linspace(0, len(mouth_frames) - 1, min(len(mouth_frames), max_frames), dtype=int)
    pil_frames = [
        Image.fromarray(mouth_frames[idx]).convert("RGB")
        for idx in indices
    ]

    buf = io.BytesIO()
    pil_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=80,
        loop=0,
    )
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/gif;base64,{encoded}"


def _resolve_device(configured: str) -> str:
    if configured == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if configured.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return configured


class VisemeEngine:
    """Manages startup loading and thread-safe inference for Auto-AVSR + MediaPipe."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = _resolve_device(settings.device)
        self.loaded = False
        self.active_model_label = "Auto-AVSR (LRS3_V_WER19.1)"
        self._infer_lock = threading.Lock()

        self._model = None
        self._beam_search = None
        self._token_list: list[str] = []
        self._parse_hypothesis = None
        self._video_process = None
        self._mp_face_detection = None
        self._short_detector = None
        self._full_detector = None

    def load(self) -> None:
        """Download assets if needed and load Auto-AVSR + MediaPipe once."""
        if self.loaded:
            return

        auto_avsr_dir = ensure_auto_avsr_assets(
            self.settings.auto_avsr_dir,
            repo_id=self.settings.hf_repo_id,
            auto_download=self.settings.auto_download_model,
        )
        if str(auto_avsr_dir) not in sys.path:
            sys.path.insert(0, str(auto_avsr_dir))

        from espnet.asr.asr_utils import parse_hypothesis
        from espnet.nets.batch_beam_search import BatchBeamSearch
        from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
        from espnet.nets.scorers.length_bonus import LengthBonus
        from pipelines.detectors.mediapipe.video_process import VideoProcess

        ini_path = auto_avsr_dir / self.settings.model_config_relpath
        cfg = ConfigParser()
        cfg.read(str(ini_path))

        model_path = auto_avsr_dir / cfg.get("model", "model_path")
        model_conf = auto_avsr_dir / cfg.get("model", "model_conf")
        penalty = cfg.getfloat("decode", "penalty")
        ctc_weight = cfg.getfloat("decode", "ctc_weight")
        lm_weight = cfg.getfloat("decode", "lm_weight")
        beam_size = cfg.getint("decode", "beam_size")

        confs = json.loads(model_conf.read_text(encoding="utf-8"))
        args_dict = confs if isinstance(confs, dict) else confs[2]
        train_args = argparse.Namespace(**args_dict)

        labels_type = getattr(train_args, "labels_type", "char")
        if labels_type == "char":
            token_list = list(train_args.char_list)
        elif labels_type == "unigram5000":
            units_file = auto_avsr_dir / "pipelines" / "tokens" / "unigram5000_units.txt"
            units = [line.split()[0] for line in units_file.read_text(encoding="utf-8").splitlines()]
            token_list = ["<blank>", *units, "<eos>"]
        else:
            raise ValueError(f"Unsupported Auto-AVSR labels_type: {labels_type}")

        odim = len(token_list)
        model = E2E(odim, train_args)
        state_dict = torch.load(str(model_path), map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
        model.to(device=self.device).eval()

        sos = odim - 1
        eos = odim - 1
        scorers = model.scorers()
        scorers["lm"] = None
        scorers["length_bonus"] = LengthBonus(odim)
        weights = {
            "decoder": 1.0 - ctc_weight,
            "ctc": ctc_weight,
            "lm": lm_weight,
            "length_bonus": penalty,
        }
        beam_search = BatchBeamSearch(
            beam_size=beam_size,
            vocab_size=odim,
            weights=weights,
            scorers=scorers,
            sos=sos,
            eos=eos,
            token_list=token_list,
            pre_beam_score_key=None if ctc_weight == 1.0 else "decoder",
        )
        beam_search.to(device=self.device).eval()

        self._mp_face_detection = mp.solutions.face_detection
        self._short_detector = self._mp_face_detection.FaceDetection(
            min_detection_confidence=0.5, model_selection=0
        )
        self._full_detector = self._mp_face_detection.FaceDetection(
            min_detection_confidence=0.5, model_selection=1
        )
        self._video_process = VideoProcess(convert_gray=True)

        self._model = model
        self._beam_search = beam_search
        self._token_list = token_list
        self._parse_hypothesis = parse_hypothesis
        self.loaded = True

    def _detect_landmarks(self, video_frames: np.ndarray) -> list[np.ndarray | None]:
        """Detect 4 MediaPipe facial keypoints per frame, trying full then short range."""
        landmarks = self._run_detector(video_frames, self._full_detector)
        if all(item is None for item in landmarks):
            landmarks = self._run_detector(video_frames, self._short_detector)
        if all(item is None for item in landmarks):
            raise FaceNotFoundError("face not found, face the camera in good light")
        return landmarks

    def _run_detector(self, video_frames: np.ndarray, detector) -> list[np.ndarray | None]:
        face_kp = self._mp_face_detection.FaceKeyPoint
        landmarks: list[np.ndarray | None] = []
        for frame in video_frames:
            results = detector.process(frame)
            if not results.detections:
                landmarks.append(None)
                continue

            ih, iw, _ = frame.shape
            best_points: np.ndarray | None = None
            best_size = -1
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box
                size = int(bbox.width * iw) + int(bbox.height * ih)
                if size > best_size:
                    best_size = size
                    kps = det.location_data.relative_keypoints
                    best_points = np.array(
                        [
                            [int(kps[face_kp(idx).value].x * iw), int(kps[face_kp(idx).value].y * ih)]
                            for idx in range(4)
                        ]
                    )
            landmarks.append(best_points)
        return landmarks

    def _extract_mouth_sequence(self, video_frames: np.ndarray) -> np.ndarray:
        """Detect face landmarks and return aligned [T, 96, 96] grayscale mouth crops."""
        landmarks = self._detect_landmarks(video_frames)
        try:
            mouth_frames = self._video_process(video_frames, landmarks)
        except Exception as exc:
            raise FaceNotFoundError(
                "face not found, face the camera in good light"
            ) from exc

        if mouth_frames is None or len(mouth_frames) == 0:
            raise FaceNotFoundError("face not found, face the camera in good light")
        return mouth_frames

    def predict(
        self,
        video_path: Path,
        *,
        on_stage: Callable[[str], None] | None = None,
    ) -> PredictionResult:
        """Run MediaPipe mouth cropping and Auto-AVSR inference on a 25-fps video."""
        if not self.loaded:
            raise RuntimeError("VisemeEngine is not loaded yet.")

        if on_stage:
            on_stage("detecting_face")
        video_frames = read_video_rgb(video_path)
        with self._infer_lock:
            mouth_frames = self._extract_mouth_sequence(video_frames)

        mouth_preview = _encode_mouth_preview_gif(mouth_frames)
        video_tensor = _preprocess_mouth_frames(mouth_frames)

        if on_stage:
            on_stage("transcribing")
        with self._infer_lock, torch.no_grad():
            enc_feats = self._model.encode(video_tensor.to(self.device))
            nbest_hyps = self._beam_search(enc_feats)

        if not nbest_hyps:
            return PredictionResult(
                transcript="",
                polished_transcript=None,
                confidence=0.0,
                mouth_preview_data_url=mouth_preview,
                frame_count=len(mouth_frames),
                device=self.device,
            )

        best_hyp = nbest_hyps[0].asdict()
        rec_text, _, _, raw_score = self._parse_hypothesis(best_hyp, self._token_list)
        transcript = rec_text.replace("▁", " ").replace("<eos>", "").strip()

        token_count = max(len(best_hyp.get("yseq", [])) - 1, 1)
        avg_log_prob = float(raw_score) / token_count
        confidence = round(max(0.0, min(1.0, math.exp(avg_log_prob))), 4)

        polished = polish_transcript_with_llm(
            transcript,
            api_url=self.settings.llm_api_url,
            api_key=self.settings.llm_api_key,
            model=self.settings.llm_model,
        )

        return PredictionResult(
            transcript=transcript,
            polished_transcript=polished,
            confidence=confidence,
            mouth_preview_data_url=mouth_preview,
            frame_count=len(mouth_frames),
            device=self.device,
        )
