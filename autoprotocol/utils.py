"""Small helpers shared by the steps of the protocol."""
from __future__ import annotations

import numpy as np


def windows(x, n):
    """(..., samples) -> (..., windows, n), complete windows only."""
    nw = x.shape[-1] // n
    return x[..., : nw * n].reshape(x.shape[:-1] + (nw, n))


def runs(mask):
    """[(start, end)] of the runs of True in a boolean array; end is exclusive."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]] + 1
    return list(zip(starts.tolist(), ends.tolist()))


def longest_run(mask):
    """Length of the longest run of True, in elements."""
    r = runs(mask)
    return max((b - a for a, b in r), default=0)


def tukey(n, left=True, right=True, taper=0.2):
    """Tukey window of n samples, as the previous protocol builds it
    (prtc_tukey.m): cosine tapers of `taper`/2 of the length at each end. Where
    an end of the window is an end of the recording (left or right False) there
    is no taper, the window is 1 there."""
    if n <= 1:
        return np.ones(n)
    t = np.linspace(0.0, 1.0, n)
    per = taper / 2.0
    tl = int(np.floor(per * (n - 1))) + 1          # length of a taper, in samples
    th = n - tl + 1                                 # first sample of the right taper, as in the MATLAB code
    w = np.ones(n)
    if left:
        w[:tl] = (1 + np.cos(np.pi / per * (t[:tl] - per))) / 2
    if right:
        w[th - 1:] = (1 + np.cos(np.pi / per * (t[th - 1:] - 1 + per))) / 2
    return w


def ramp(n, rising=True):
    """Half-cosine ramp of n samples: 0 to 1 (rising) or 1 to 0."""
    if n <= 0:
        return np.ones(0)
    return (1 - np.cos(np.pi * np.arange(1, n + 1) / (n + 1))) / 2 if rising else (1 + np.cos(np.pi * np.arange(1, n + 1) / (n + 1))) / 2


def median_mad(x, axis=None):
    """Median and robust spread (1.4826 * median absolute deviation)."""
    x = np.asarray(x, dtype=float)
    med = np.median(x, axis=axis, keepdims=True)
    mad = 1.4826 * np.median(np.abs(x - med), axis=axis, keepdims=True)
    if axis is None:
        return float(med), float(mad)
    return np.squeeze(med, axis=axis), np.squeeze(mad, axis=axis)


def format_seconds(seconds):
    return "%.1f s" % seconds
