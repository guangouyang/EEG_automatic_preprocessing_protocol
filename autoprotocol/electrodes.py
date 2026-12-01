"""Step 2: problematic electrodes.

An electrode is problematic when, for a long part of the recording, it does not
carry EEG.  Three signs, each judged in windows of one second and each
required to last:

* flat:      the signal is constant (all zero, or a constant offset);
* unrelated: what the neighbouring electrodes predict (from the quietest part
             of the recording) does not explain the electrode's signal: a
             disconnected or badly attached electrode picks up its own noise;
  noisy:     the same, together with much more power than the neighbours;
* white:     the spectrum does not fall with frequency as an EEG spectrum does
             (white-noise-like), compared with the other electrodes in the same
             window.

Windows dominated by eye activity are left out of the judgement: eye movements
are a property of the participant, not of the electrode.  Electrodes with brief
transient artifacts are not problematic by this definition; the transient steps
deal with them.

The features are computed after the signal common to all electrodes has been
removed with a median across electrodes, so that a recording reference that
carries a large signal does not dominate.
"""
from __future__ import annotations

import numpy as np

from .utils import longest_run, windows


def neighbour_indices(pos, n_neighbours):
    """The n nearest electrodes of every electrode (3-D positions)."""
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    np.fill_diagonal(dist, np.inf)
    return np.argsort(dist, axis=1)[:, :n_neighbours]


def _window_corr(a, b):
    """Correlation between two signals, (windows, n), inside every window."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1) + 1e-30)


def _spectrum_ratio(x, sfreq):
    """(windows) log10 of the power at 25-40 Hz over the power at 3-8 Hz, in each
    window of one electrode (one spectrum per window, 1-Hz bins)."""
    f = np.fft.rfftfreq(x.shape[1], 1.0 / sfreq)
    p = np.abs(np.fft.rfft(x * np.hanning(x.shape[1]), axis=1)) ** 2
    low = p[:, (f >= 3) & (f <= 8)].mean(axis=1)
    high = p[:, (f >= 25) & (f <= 40)].mean(axis=1)
    return np.log10((high + 1e-30) / (low + 1e-30))


def electrode_features(X, sfreq, pos, names, s):
    """Per-electrode features of X (electrodes x samples, µV).

    Returns a dict of arrays over electrodes: the seconds each electrode is
    flat, the fraction of the judged windows in which it is unrelated to its
    neighbours, noisy, or white-noise-like, and, for the record, the median
    correlation with the neighbours' prediction and the median log10 power
    relative to the neighbours; the mask of the windows that were judged; and
    the window-wise quantities for figures.
    """
    n_ch = X.shape[0]
    n = int(round(sfreq * s.seg_s))
    Xm = X - np.median(X, axis=0, keepdims=True)
    W = windows(Xm, n)                                               # (electrodes, windows, n)
    nw = W.shape[1]
    V = W.var(axis=2)
    near = neighbour_indices(pos, s.n_neighbours)
    flat = np.ptp(windows(X, n), axis=2) < s.flat_range_uv           # on the original signal

    # windows dominated by eye activity: the two frontopolar electrodes move together
    # (a blink) or in opposition (an eye movement), at a high amplitude
    fp = [names.index(c) for c in s.ocular_channels]
    fp_power = V[fp].sum(axis=0)
    together = np.abs(_window_corr(W[fp[0]], W[fp[1]]))
    ocular = (together >= 0.8) & (fp_power >= 4 * np.median(fp_power))
    judged = ~ocular

    ratio = np.stack([_spectrum_ratio(W[c], sfreq) for c in range(n_ch)])
    white = ratio - np.median(ratio, axis=0)[None, :] > s.white_ratio

    features = dict(flat_s=flat.sum(axis=1) * s.seg_s, judged_fraction=float(judged.mean()))
    r_all = np.zeros((n_ch, nw))
    rel_all = np.zeros((n_ch, nw))
    for c in range(n_ch):
        j = near[c]
        rel_all[c] = np.log10(V[c] / (np.median(V[j], axis=0) + 1e-30))
        quiet = V[c] <= np.quantile(V[c], s.fit_quiet_frac)                # the quietest part of the windows
        idx = np.concatenate([np.arange(k * n, (k + 1) * n) for k in np.flatnonzero(quiet)])
        block = Xm[np.r_[c, j][:, None], idx[None, :]]                # (1 + neighbours, samples)
        cov = block @ block.T / block.shape[1]
        lam = 1e-3 * np.trace(cov[1:, 1:]) / len(j)
        w = np.linalg.solve(cov[1:, 1:] + lam * np.eye(len(j)), cov[1:, 0])
        r_all[c] = _window_corr(W[c], windows(w @ Xm[j], n))
    features["unrelated"] = (r_all < s.uncorrelated_r)[:, judged].mean(axis=1)
    features["noisy"] = ((rel_all > s.noisy_power) & (r_all < s.noisy_r))[:, judged].mean(axis=1)
    features["white"] = white[:, judged].mean(axis=1)
    features["r_median"] = np.median(r_all[:, judged], axis=1)
    features["rel_median"] = np.median(rel_all[:, judged], axis=1)
    features["longest_unrelated_s"] = np.array([longest_run(r < s.uncorrelated_r) for r in r_all]) * s.seg_s
    return features, judged, dict(V=V, r=r_all, rel=rel_all, ratio=ratio, ocular=ocular)


def classify(features, names, s):
    """Problematic electrodes (name -> reasons) and the table of all electrodes."""
    bad, table = {}, []
    for c, name in enumerate(names):
        reasons, row_note = [], ""
        if features["flat_s"][c] >= s.flat_min_s:
            reasons.append("flat for %.0f s" % features["flat_s"][c])
        if features["unrelated"][c] >= s.uncorrelated_min_frac:
            reasons.append("unrelated to its neighbours in %.0f %% of the recording" % (100 * features["unrelated"][c]))
        if features["noisy"][c] >= s.noisy_min_frac:
            reasons.append("noisy in %.0f %% of the recording" % (100 * features["noisy"][c]))
        if features["white"][c] >= s.white_min_frac:
            # a frontopolar electrode with muscle in it still carries the blinks; it is interpolated only
            # when it carries no EEG (flat, unrelated, or dominated by noise), or when the user says so
            if name in s.ocular_channels and not s.interpolate_white_ocular and not reasons:
                row_note = "kept although white-noise-like"
            else:
                reasons.append("white-noise-like spectrum in %.0f %% of the recording" % (100 * features["white"][c]))
        row = dict(electrode=name, **{k: float(v[c]) for k, v in features.items() if k != "judged_fraction"},
                   problematic=bool(reasons), reasons="; ".join(reasons), note=row_note)
        table.append(row)
        if reasons:
            bad[name] = reasons
    return bad, table


def detect(X, sfreq, pos, names, s):
    """Problematic electrodes (dict name -> reasons), the table of all electrodes,
    and the window-wise features for figures."""
    features, judged, raw = electrode_features(X, sfreq, pos, names, s)
    bad, table = classify(features, names, s)
    return bad, table, dict(features=features, judged=judged, judged_fraction=float(judged.mean()), **raw)
