"""API tests. They use randomly initialised weights, so no checkpoint is needed."""

import io
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import api  # noqa: E402
from complex_model import DeepComplexUNet  # noqa: E402
from inference import Denoiser  # noqa: E402


@pytest.fixture(scope="session")
def weights(tmp_path_factory):
    path = tmp_path_factory.mktemp("weights") / "random.pth"
    torch.manual_seed(0)
    torch.save({"model_state_dict": DeepComplexUNet().state_dict()}, path)
    return str(path)


@pytest.fixture
def client(weights, monkeypatch):
    monkeypatch.setattr(api, "MODEL_PATH", weights)
    with TestClient(api.app) as client:
        yield client


def audio(samples, rate=16000, channels=1, fmt="WAV"):
    data = np.random.default_rng(0).normal(0, 0.1, (samples, channels))
    buffer = io.BytesIO()
    sf.write(buffer, data, rate, format=fmt)
    return buffer.getvalue()


def post(client, data, name="input.wav"):
    return client.post("/denoise", files={"file": (name, data)})


# 100 is below the model minimum, 3200 is not a multiple of the hop, 200001 needs chunks.
@pytest.mark.parametrize("samples", [1, 100, 3200, 64077, 200001])
def test_keeps_every_sample(client, samples):
    response = post(client, audio(samples))
    assert response.status_code == 200
    cleaned, rate = sf.read(io.BytesIO(response.content))
    assert (len(cleaned), rate) == (samples, 16000)
    assert np.isfinite(cleaned).all()


def test_stereo_44k_is_returned_as_mono_16k(client):
    response = post(client, audio(44100, rate=44100, channels=2))
    cleaned, rate = sf.read(io.BytesIO(response.content))
    assert (cleaned.shape, rate) == ((16000,), 16000)


@pytest.mark.parametrize("name,fmt", [("a.mp3", "MP3"), ("a.flac", "FLAC"), ("a.ogg", "OGG")])
def test_output_is_named_wav(client, name, fmt):
    response = post(client, audio(16000, fmt=fmt), name)
    assert response.status_code == 200
    assert 'filename="clean_a.wav"' in response.headers["content-disposition"]


def test_unusual_filename(client):
    assert post(client, audio(8000), 'støj "1"\n.wav').status_code == 200


def test_rejects_bad_uploads(client, monkeypatch):
    assert post(client, b"not audio").status_code == 400
    assert post(client, audio(0)).status_code == 400
    assert post(client, audio(100), "notes.txt").status_code == 400
    monkeypatch.setattr(api, "MAX_AUDIO_SECONDS", 1)
    assert post(client, audio(16001)).status_code == 413
    monkeypatch.setattr(api, "MAX_UPLOAD_MB", 0)
    assert post(client, audio(100)).status_code == 413


def test_broken_weights_are_not_served(tmp_path, monkeypatch):
    bad = tmp_path / "bad.pth"
    torch.save({"model_state_dict": {}}, bad)
    monkeypatch.setattr(api, "MODEL_PATH", str(bad))
    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 503
        assert post(client, audio(100)).status_code == 503


def test_version_follows_the_weights(client, weights, tmp_path):
    other = tmp_path / "other.pth"
    torch.save({"model_state_dict": DeepComplexUNet().state_dict()}, other)
    current = client.get("/health").json()["model_version"]
    assert post(client, audio(100)).headers["x-model-version"] == current
    assert Denoiser(str(other)).model_version != current


def test_blending_is_transparent(weights):
    """With a model that passes audio through, chunk joins must not change the signal."""
    denoiser = Denoiser(weights, chunk_seconds=1.0, overlap_seconds=0.25)
    denoiser.model = lambda real, imag: (torch.ones_like(real), torch.zeros_like(imag))
    x = torch.randn(50001)
    assert torch.allclose(denoiser.denoise(x, 16000), x, atol=1e-4)
