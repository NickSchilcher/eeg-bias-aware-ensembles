"""Batch D time-frequency CNNs (self-contained torch; TF transform computed inside the net).

  STFTNet    log-magnitude STFT (torch.stft) -> small 2-D CNN over the (freq x time) image
  MorletNet  fixed Morlet complex-wavelet conv bank -> log scalogram -> small 2-D CNN

Both take raw (N, C, T) and build a (N, C, F, T') image internally, so they slot into the same
TorchMember honest-epoch training loop as the Batch C nets. An AdaptiveAvgPool before the head
makes the flatten dimension independent of the exact TF grid. torch imported at module top ->
imported lazily only when a TF member is built.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _small_cnn(in_ch, n_classes, drop):
    """Shared tiny 2-D CNN head operating on a (in_ch, F, T') image."""
    return nn.Sequential(
        nn.Conv2d(in_ch, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ELU(),
        nn.MaxPool2d(2), nn.Dropout(drop),
        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ELU(),
        nn.AdaptiveAvgPool2d((1, 1)),
    )


class STFTNet(nn.Module):
    def __init__(self, n_chans, n_classes, n_samples, n_fft=64, hop=16, drop=0.25):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("win", torch.hann_window(n_fft))
        self.cnn = _small_cnn(n_chans, n_classes, drop)
        self.head = nn.Linear(32, n_classes)

    def forward(self, x):
        N, C, T = x.shape
        xs = x.reshape(N * C, T)
        spec = torch.stft(xs, n_fft=self.n_fft, hop_length=self.hop,
                          window=self.win.to(x.device), center=True, return_complex=True)
        mag = torch.log(spec.abs() + 1e-6)                 # (N*C, Fbin, Tf)
        img = mag.reshape(N, C, mag.shape[-2], mag.shape[-1])
        return self.head(self.cnn(img).flatten(1))


def _morlet_bank(freqs, sfreq, kernel_T, n_cycles):
    """Return (n_freqs, kernel_T) real & imag Morlet kernels (unit-energy)."""
    t = (np.arange(kernel_T) - kernel_T // 2) / sfreq
    real = np.empty((len(freqs), kernel_T), dtype=np.float32)
    imag = np.empty((len(freqs), kernel_T), dtype=np.float32)
    for i, f in enumerate(freqs):
        sigma = n_cycles / (2 * np.pi * f)
        gauss = np.exp(-(t ** 2) / (2 * sigma ** 2))
        wav = gauss * np.exp(2j * np.pi * f * t)
        wav /= np.sqrt(np.sum(np.abs(wav) ** 2)) + 1e-12
        real[i], imag[i] = wav.real, wav.imag
    return real, imag


class MorletNet(nn.Module):
    def __init__(self, n_chans, n_classes, n_samples, sfreq=250.0, n_freqs=16,
                 fmin=6.0, fmax=38.0, kernel_T=192, n_cycles=5, pool_T=96, drop=0.25):
        super().__init__()
        freqs = np.logspace(np.log10(fmin), np.log10(fmax), n_freqs)
        real, imag = _morlet_bank(freqs, sfreq, kernel_T, n_cycles)
        self.register_buffer("wr", torch.tensor(real).unsqueeze(1))   # (F,1,kernel_T)
        self.register_buffer("wi", torch.tensor(imag).unsqueeze(1))
        self.pad = kernel_T // 2
        self.pool_T = pool_T
        self.cnn = _small_cnn(n_chans, n_classes, drop)
        self.head = nn.Linear(32, n_classes)

    def forward(self, x):
        N, C, T = x.shape
        xs = x.reshape(N * C, 1, T)
        re = F.conv1d(xs, self.wr, padding=self.pad)       # (N*C, F, T~)
        im = F.conv1d(xs, self.wi, padding=self.pad)
        mag = torch.log(torch.sqrt(re ** 2 + im ** 2) + 1e-6)
        mag = F.adaptive_avg_pool1d(mag, self.pool_T)       # shrink time -> cheap image
        img = mag.reshape(N, C, mag.shape[1], self.pool_T)
        return self.head(self.cnn(img).flatten(1))


def make_stft(n_chans, n_classes, n_samples):
    return STFTNet(n_chans, n_classes, n_samples)


def make_morlet(n_chans, n_classes, n_samples):
    return MorletNet(n_chans, n_classes, n_samples)
