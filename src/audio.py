"""Audio preprocessing and chunking utilities for Whisper ASR.

Uses Torchaudio to load broadcast audio, convert to 16 kHz mono,
normalize amplitude, and segment long clips into <=30s chunks.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torchaudio

TARGET_SAMPLE_RATE = 16_000
MAX_CHUNK_SECONDS = 30.0


def load_and_resample(
    audio_path: str | Path,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> tuple[torch.Tensor, int]:
    """Load an audio file, convert to mono, and resample to ``target_sr`` (16 kHz).

    Returns:
        Tuple of ``(waveform_1d, sample_rate)`` where ``waveform_1d`` is float32 in [-1, 1].
    """
    try:
        waveform, sr = torchaudio.load(str(audio_path))
    except (ImportError, RuntimeError):
        # torchaudio >= 2.9 delegates decoding to the optional torchcodec package.
        import soundfile as sf

        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        waveform = torch.from_numpy(data.T.copy())
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
    waveform = waveform.squeeze(0).to(torch.float32)

    peak = waveform.abs().max()
    if peak > 0:
        waveform = waveform / peak
    return waveform, target_sr


def chunk_waveform(
    waveform: torch.Tensor,
    sample_rate: int = TARGET_SAMPLE_RATE,
    chunk_seconds: float = MAX_CHUNK_SECONDS,
    overlap_seconds: float = 0.5,
) -> list[torch.Tensor]:
    """Split a 1D waveform into <=30s chunks for Whisper inference."""
    if waveform.ndim != 1:
        waveform = waveform.squeeze()
    chunk_samples = int(chunk_seconds * sample_rate)
    overlap_samples = int(overlap_seconds * sample_rate)
    if waveform.numel() <= chunk_samples:
        return [waveform]

    step = max(1, chunk_samples - overlap_samples)
    chunks: list[torch.Tensor] = []
    for start in range(0, waveform.numel(), step):
        end = min(start + chunk_samples, waveform.numel())
        chunks.append(waveform[start:end])
        if end == waveform.numel():
            break
    return chunks
