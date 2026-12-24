"""Load a DCUnet checkpoint and denoise waveforms of any length with bounded memory."""

import hashlib

import torch
import torchaudio

from complex_model import DeepComplexUNet

# Four stride-2 downsamplings need at least 16 STFT frames.
MIN_FRAMES = 16


class Denoiser:
    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 256,
        chunk_seconds: float = 8.0,
        overlap_seconds: float = 1.0,
    ):
        if not 0 < overlap_seconds < chunk_seconds:
            raise ValueError("overlap_seconds must be positive and smaller than chunk_seconds")

        self.device = torch.device(device)
        self.sample_rate = sample_rate
        self.min_samples = MIN_FRAMES * hop_length
        self.chunk = int(chunk_seconds * sample_rate)
        self.overlap = int(overlap_seconds * sample_rate)

        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        self.model = DeepComplexUNet(n_channels=1)
        self.model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
        self.model.to(self.device).eval()

        # Content hash, so a response can always be traced to the exact weights.
        with open(model_path, "rb") as f:
            self.model_version = hashlib.file_digest(f, "sha256").hexdigest()[:12]

        self.stft = torchaudio.transforms.Spectrogram(
            n_fft=n_fft, hop_length=hop_length, power=None, normalized=True
        ).to(self.device)
        self.istft = torchaudio.transforms.InverseSpectrogram(
            n_fft=n_fft, hop_length=hop_length, normalized=True
        ).to(self.device)

    @torch.inference_mode()
    def denoise(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """Take a mono 1-D waveform, return it denoised at self.sample_rate."""
        waveform = waveform.float()
        peak = waveform.abs().max() + 1e-8
        waveform = waveform / peak  # matches the training distribution
        if sample_rate != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sample_rate, self.sample_rate)

        n = waveform.numel()
        if n <= self.chunk:
            return self._denoise_chunk(waveform) * peak

        # Overlapping chunks, blended with linear ramps. The last chunk is shifted
        # back so that it is full length.
        starts = list(range(0, n - self.chunk, self.chunk - self.overlap)) + [n - self.chunk]
        ramp = torch.arange(1, self.overlap + 1) / (self.overlap + 1)
        weight = torch.ones(self.chunk)
        weight[: self.overlap] = ramp
        weight[-self.overlap :] = ramp.flip(0)

        output = torch.zeros(n)
        total = torch.zeros(n)
        for start in starts:
            part = slice(start, start + self.chunk)
            output[part] += self._denoise_chunk(waveform[part]) * weight
            total[part] += weight
        return output / total * peak

    def _denoise_chunk(self, waveform: torch.Tensor) -> torch.Tensor:
        n = waveform.numel()
        if n < self.min_samples:
            waveform = torch.nn.functional.pad(waveform, (0, self.min_samples - n))

        spec = self.stft(waveform.unsqueeze(0).to(self.device))
        scale = spec.abs().max() + 1e-8
        mix = spec / scale
        mask_real, mask_imag = self.model(mix.real.unsqueeze(0), mix.imag.unsqueeze(0))
        clean = torch.complex(mask_real, mask_imag).squeeze(0) * mix * scale
        # Passing the length keeps the samples after the last full hop.
        return self.istft(clean, length=waveform.numel()).squeeze(0).cpu()[:n]
