"""Speech-to-text with faster-whisper (Whisper on CTranslate2).

Models are downloaded from Hugging Face on first use into
``<data_dir>/whisper``. Any audio format supported by FFmpeg/PyAV is accepted,
including the WebM/Opus produced by browser microphone recordings.
"""

import logging
import os
import threading
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .base import Segment, Transcription

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
# Whisper computes features for the whole input at once, which needs several
# GB of RAM for long recordings. Transcribe long audio in chunks instead.
CHUNK_SECONDS = 300
# Cut each chunk at the quietest point of this many seconds before its end, so
# that words are not split in half.
SEARCH_SECONDS = 10

MODELS = [
    "tiny",
    "base",
    "small",
    "medium",
    "large-v3",
    "large-v3-turbo",
]


class UnknownModel(ValueError):
    pass


class ModelUnavailable(RuntimeError):
    """The model could not be downloaded or loaded."""


class WhisperEngine:
    def __init__(self, models_dir: Path, default_model: str = "small", device: str = "auto"):
        self.models_dir = models_dir
        self.default_model = default_model
        self.device = device
        self._loaded: dict = {}
        self._lock = threading.Lock()

    def list_models(self) -> list[str]:
        return list(MODELS)

    def _load(self, name: str):
        if name not in MODELS:
            raise UnknownModel(f"Unknown Whisper model '{name}'")
        with self._lock:
            model = self._loaded.get(name)
            if model is None:
                # Windows without Developer Mode cannot create symlinks; the HF
                # cache still works without them, so skip the noisy warning.
                os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
                from faster_whisper import WhisperModel

                # Keep a single model in memory: switching from "medium" to
                # "small" must not leave both loaded.
                self._loaded.clear()
                self.models_dir.mkdir(parents=True, exist_ok=True)
                try:
                    model = WhisperModel(
                        name,
                        device=self.device,
                        compute_type=self._compute_type(),
                        download_root=str(self.models_dir),
                    )
                except Exception as e:
                    raise ModelUnavailable(f"Could not load Whisper model '{name}': {e}") from e
                self._loaded[name] = model
            return model

    def _compute_type(self) -> str:
        # On CPU, int8 weights use ~4x less RAM than float32 and run faster,
        # with practically the same accuracy.
        if self.device == "cpu":
            return "int8"
        if self.device == "auto":
            import ctranslate2

            if ctranslate2.get_cuda_device_count() == 0:
                return "int8"
        return "default"

    def transcribe(
        self,
        audio_path: Path,
        language: Optional[str] = None,
        model: Optional[str] = None,
        translate: bool = False,
        progress: Optional[Callable[[float], None]] = None,
    ) -> Transcription:
        from faster_whisper.audio import decode_audio

        audio = decode_audio(str(audio_path), sampling_rate=SAMPLE_RATE)
        name = model or self.default_model
        try:
            return self._run(self._load(name), audio, language, translate, progress)
        except RuntimeError as e:
            # With device="auto" CTranslate2 picks the GPU whenever an NVIDIA
            # driver is present, but fails mid-transcription if the CUDA
            # libraries (cuBLAS/cuDNN) are missing. Fall back to the CPU.
            if self.device == "cpu" or not any(
                k in str(e).lower() for k in ("cuda", "cublas", "cudnn")
            ):
                raise
            logger.warning("GPU transcription failed (%s); falling back to CPU", e)
            with self._lock:
                self.device = "cpu"
                self._loaded.clear()
            return self._run(self._load(name), audio, language, translate, progress)

    @staticmethod
    def _run(
        whisper,
        audio: np.ndarray,
        language: Optional[str],
        translate: bool,
        progress: Optional[Callable[[float], None]] = None,
    ) -> Transcription:
        result: list[Segment] = []
        probability = 1.0
        total = max(len(audio), 1)
        for start, end in chunk_bounds(audio):
            segments, info = whisper.transcribe(
                audio[start:end],
                language=language or None,
                task="translate" if translate else "transcribe",
                vad_filter=True,
            )
            if not language:
                # Detect once, on the first chunk, and keep it for the rest.
                language, probability = info.language, info.language_probability
            offset = start / SAMPLE_RATE
            # `segments` is a lazy generator: transcription happens while iterating.
            for s in segments:
                result.append(
                    Segment(start=s.start + offset, end=s.end + offset, text=s.text.strip())
                )
                if progress:
                    progress(min((s.end + offset) * SAMPLE_RATE / total, 1.0))
            if progress:
                progress(end / total)
        return Transcription(
            text=" ".join(s.text for s in result if s.text),
            language=language or "",
            language_probability=probability,
            duration=len(audio) / SAMPLE_RATE,
            segments=result,
        )


def chunk_bounds(
    audio: np.ndarray,
    chunk_seconds: Optional[int] = None,
    search_seconds: Optional[int] = None,
) -> list[tuple[int, int]]:
    """Split audio into chunks of at most `chunk_seconds`, cutting at silences."""
    chunk = (chunk_seconds or CHUNK_SECONDS) * SAMPLE_RATE
    search = (search_seconds or SEARCH_SECONDS) * SAMPLE_RATE
    frame = SAMPLE_RATE // 50  # 20 ms
    bounds = []
    start = 0
    while len(audio) - start > chunk:
        window = audio[start + chunk - search : start + chunk]
        frames = window[: len(window) // frame * frame].reshape(-1, frame)
        quietest = int(np.argmin((frames**2).mean(axis=1)))
        end = start + chunk - search + quietest * frame + frame // 2
        bounds.append((start, end))
        start = end
    bounds.append((start, len(audio)))
    return bounds
