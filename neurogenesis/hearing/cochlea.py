"""What the inner ear reports: how loud each pitch is, every hundredth of a second."""

from __future__ import annotations

from math import gcd
from typing import Optional

import numpy as np
from scipy.fft import rfft
from scipy.signal import resample_poly

RATE = 48_000            # samples per second of the recordings
BANDS = 40               # places along the cochlea, from low to high pitch
MOMENTS = 100            # one second in steps of 10 ms
_STEP, _WINDOW, _N_FFT = RATE // 100, RATE // 40, 1536


def _places() -> np.ndarray:
    """How much each place answers to each frequency (evenly spaced on the mel scale, like the ear's)."""
    top, low = (2595 * np.log10(1 + f / 700) for f in (7600, 60))
    edges = 700 * (10 ** (np.linspace(low, top, BANDS + 2) / 2595) - 1)
    f = np.arange(_N_FFT // 2 + 1) * RATE / _N_FFT
    rise = (f - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    fall = (edges[2:, None] - f) / (edges[2:] - edges[1:-1])[:, None]
    return np.maximum(0, np.minimum(rise, fall)).T.astype(np.float32)


_PLACES = _places()
_HANN = np.hanning(_WINDOW).astype(np.float32)


def cochlea(wave: np.ndarray, rate: int = RATE, moments: Optional[int] = MOMENTS) -> np.ndarray:
    """
    Log loudness, (moments, BANDS), of the first second of a recording with values in -1..1, or of
    all of it with `moments=None`.
    """
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if rate != RATE:
        g = gcd(RATE, rate)
        wave = resample_poly(wave, RATE // g, rate // g).astype(np.float32)
    if moments is None:
        moments = max(1, len(wave) // _STEP)
    half = _WINDOW // 2
    need = moments * _STEP + half + _STEP // 4
    wave = np.pad(wave[:need - half], (half, 0))
    wave = np.pad(wave, (0, max(0, need - len(wave), _WINDOW + (moments - 1) * _STEP - len(wave))))
    frames = np.lib.stride_tricks.sliding_window_view(wave, _WINDOW)[::_STEP][:moments]
    power = np.abs(rfft(frames * _HANN, _N_FFT)) ** 2 / 9
    return np.log(power @ _PLACES + 1e-7).astype(np.float32)
