import io
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import soundfile as sf
import torch
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from inference import Denoiser

logger = logging.getLogger("uvicorn.error")


def get_env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


def get_env_list(name: str, default: list[str]) -> list[str]:
    raw_value = os.getenv(name)
    if not raw_value:
        return default
    return [item.strip() for item in raw_value.split(",") if item.strip()]


# Runtime configuration
MODEL_PATH = os.getenv("MODEL_PATH") or "complex_checkpoints/dcunet_epoch_120.pth"
TORCH_DEVICE = os.getenv("TORCH_DEVICE") or "cpu"
TARGET_SAMPLE_RATE = get_env_int("TARGET_SAMPLE_RATE", 16000)
N_FFT = get_env_int("N_FFT", 512)
HOP_LENGTH = get_env_int("HOP_LENGTH", 256)
CORS_ALLOW_ORIGINS = get_env_list("CORS_ALLOW_ORIGINS", ["*"])
MAX_UPLOAD_MB = get_env_int("MAX_UPLOAD_MB", 20)
MAX_AUDIO_SECONDS = get_env_int("MAX_AUDIO_SECONDS", 600)
MAX_CONCURRENT_INFERENCES = get_env_int("MAX_CONCURRENT_INFERENCES", 1)

AUDIO_EXTENSIONS = (".wav", ".mp3", ".ogg", ".flac")

denoiser: Denoiser | None = None
# Each inference already uses every core, so extra requests wait instead of adding memory.
inference_slots = threading.BoundedSemaphore(MAX_CONCURRENT_INFERENCES)


# Runs once at startup: the model stays in memory for all requests.
@asynccontextmanager
async def lifespan(app: FastAPI):
    global denoiser
    try:
        denoiser = Denoiser(MODEL_PATH, TORCH_DEVICE, TARGET_SAMPLE_RATE, N_FFT, HOP_LENGTH)
        logger.info("Loaded model %s from %s", denoiser.model_version, MODEL_PATH)
    except Exception:
        # Stay up so that /health reports the problem; /denoise answers 503.
        logger.exception("Could not load the model from %s", MODEL_PATH)
    yield
    denoiser = None


app = FastAPI(
    title="Noise Suppression API",
    description="Denoise audio files using Deep Complex U-Net model",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "X-Model-Version", "X-Inference-Seconds"],
)


def read_audio(file: UploadFile) -> tuple[torch.Tensor, int]:
    """Decode an upload to mono, checking the duration before decoding all of it."""
    try:
        with sf.SoundFile(file.file) as audio:
            sample_rate = audio.samplerate
            # Read one frame past the limit instead of trusting the header's length.
            samples = audio.read(
                MAX_AUDIO_SECONDS * sample_rate + 1, dtype="float32", always_2d=True
            )
    except (sf.LibsndfileError, RuntimeError) as error:
        logger.warning("Could not decode upload: %s", error)
        raise HTTPException(400, "The file could not be read as audio.") from error
    if len(samples) == 0:
        raise HTTPException(400, "The file contains no audio.")
    if len(samples) > MAX_AUDIO_SECONDS * sample_rate:
        raise HTTPException(413, f"Audio is longer than {MAX_AUDIO_SECONDS} seconds.")
    return torch.from_numpy(samples.mean(axis=1)), sample_rate


# A plain "def": FastAPI runs it in a worker thread, so the server keeps answering
# /health while the model works.
@app.post("/denoise", response_class=Response, responses={200: {"content": {"audio/wav": {}}}})
def denoise_audio(file: UploadFile = File(...)):
    if denoiser is None:
        raise HTTPException(503, "Model is not loaded on server. Please check server logs.")
    filename = file.filename or ""
    if not filename.lower().endswith(AUDIO_EXTENSIONS):
        raise HTTPException(400, "Only audio files (.wav, .mp3, .ogg, .flac) are supported.")
    if file.size is not None and file.size > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")

    with inference_slots:
        waveform, sample_rate = read_audio(file)
        started = time.perf_counter()
        try:
            cleaned = denoiser.denoise(waveform, sample_rate)
        except Exception as error:
            logger.exception("Denoising failed")
            raise HTTPException(500, "Denoising failed.") from error
        elapsed = time.perf_counter() - started

    output = io.BytesIO()
    sf.write(output, cleaned.numpy(), denoiser.sample_rate, format="WAV")
    # Keep the header ASCII and free of quotes whatever the upload was called.
    stem = "".join(c if c.isascii() and (c.isalnum() or c in "-_.") else "_" for c in Path(filename).stem)
    return Response(
        output.getvalue(),
        media_type="audio/wav",
        headers={
            "Content-Disposition": f'attachment; filename="clean_{stem}.wav"',
            "X-Model-Version": denoiser.model_version,
            "X-Inference-Seconds": f"{elapsed:.3f}",
        },
    )


@app.get("/health")
def health(response: Response):
    if denoiser is None:
        response.status_code = 503
        return {"status": "model_missing"}
    return {"status": "ready", "model_version": denoiser.model_version}


@app.get("/")
def read_root():
    return {
        "message": "Welcome to the Deep Complex U-Net Noise Suppression API",
        "status": "ready" if denoiser is not None else "model_missing",
        "model_version": denoiser.model_version if denoiser is not None else None,
        "config": {
            "model_path": MODEL_PATH,
            "torch_device": TORCH_DEVICE,
            "target_sample_rate": TARGET_SAMPLE_RATE,
            "max_upload_mb": MAX_UPLOAD_MB,
            "max_audio_seconds": MAX_AUDIO_SECONDS,
        },
    }
