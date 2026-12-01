"""Step 4: ICA, with the ocular components chosen by ICLabel.

Extended infomax (Picard; the decomposition of the previous protocol, EEGLAB's
runica with 'extended', 1) is fitted to the whole recording after step 3, in
which the large transients are gone and the blinks remain, so that no stretch
has to be chosen by eye.  ICLabel gives every component a probability for seven
classes; the components whose eye probability exceeds `eye_prob` are removed,
and nothing else (the reasons are given in the previous protocol).

One automatic fallback stands in for the operator's choice of a stretch with
clear blinks: when no component reaches the probability, the ICA is fitted
again on the stretch of `ica_fallback_window_s` seconds with the most ocular
events (found in step 3), and that decomposition is applied to the whole
recording.

Recorded per recording: the components with their probabilities, the number of
iterations and whether the ICA converged, and how much of the eye activity was
removed (the 99th percentile of the frontopolar amplitude before and after,
and the energy inside the ocular topographies of the ocular events before and
after).
"""
from __future__ import annotations

import warnings

import numpy as np

ICLABEL_CLASSES = ("brain", "muscle", "eye", "heart", "line noise", "channel noise", "other")
EYE = 2


def raw_from(X, sfreq, info):
    """An MNE Raw holding X (electrodes x samples, µV) with the channels of `info`."""
    import mne

    return mne.io.RawArray(np.ascontiguousarray(X, dtype=np.float64) * 1e-6, info.copy(), verbose="ERROR")


def fit_ica(raw, s):
    """Extended-infomax ICA on raw: the ICA and whether it converged."""
    import mne

    ica = mne.preprocessing.ICA(n_components=None, method="picard", fit_params=dict(extended=True),
                                random_state=s.ica_random_state, max_iter=s.ica_max_iter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ica.fit(raw)
    converged = not any("converge" in str(w.message).lower() for w in caught)
    return ica, converged


def label(ica, raw):
    """ICLabel probabilities (components x classes, in the order of ICLABEL_CLASSES)."""
    from mne_icalabel.iclabel import iclabel_label_components

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(iclabel_label_components(raw, ica, inplace=False))


def frontopolar_amplitude(X, indices):
    """99th percentile of the absolute amplitude of the given electrodes, µV."""
    return float(np.percentile(np.abs(X[indices]), 99))


def best_window(count, width):
    """Start of the stretch of `width` segments in which the sum of the per-segment
    counts `count` is largest."""
    if len(count) <= width:
        return 0
    sums = np.convolve(count, np.ones(width, dtype=int), mode="valid")
    return int(np.argmax(sums))


def run(X, sfreq, info, s, ocular_events=(), ocular=None):
    """The ICA step on X (electrodes x samples, µV).

    ocular_events: the segments (of s.seg_s seconds) that step 3 found to be
    ocular events; ocular: the basis of the ocular topographies from step 3 (both
    are used for the fallback and for the measures).
    Returns the cleaned data, the record of the step, the ICA object, and the
    decomposition in EEGLAB's terms (see `matrices`) for the output file.
    """
    raw = raw_from(X, sfreq, info)
    fp = [info["ch_names"].index(c) for c in s.ocular_channels]
    n = int(round(sfreq * s.seg_s))
    record = dict(fallback=None)
    if ocular is not None:
        record["ocular_events_energy_before"] = ocular_events_energy(X, ocular, ocular_events, n)
    record["frontopolar_p99_before"] = frontopolar_amplitude(X, fp)

    ica, converged = fit_ica(raw, s)
    proba = label(ica, raw)
    eye = proba[:, EYE] > s.eye_prob
    iterations = int(ica.n_iter_)
    if not eye.any() and len(ocular_events):
        # as the operator chose a stretch with clear blinks: the stretch with the most ocular events
        count = np.bincount(np.asarray(ocular_events, dtype=int), minlength=X.shape[1] // n)
        width = int(round(s.ica_fallback_window_s / s.seg_s))
        k = best_window(count, width)
        a, b = k * n, min(X.shape[1], (k + width) * n)
        raw_win = raw.copy().crop(tmin=a / sfreq, tmax=(b - 1) / sfreq)
        ica_win, converged_win = fit_ica(raw_win, s)
        proba_win = label(ica_win, raw_win)
        eye_win = proba_win[:, EYE] > s.eye_prob
        record["fallback"] = dict(start_s=float(a / sfreq), end_s=float(b / sfreq), ocular_events=int(count[k:k + width].sum()),
                                  eye_components=int(eye_win.sum()), converged=bool(converged_win), used=bool(eye_win.any()))
        if eye_win.any():
            ica, proba, eye, converged, iterations = ica_win, proba_win, eye_win, converged_win, int(ica_win.n_iter_)
    clean = ica.apply(raw.copy(), exclude=[int(k) for k in np.flatnonzero(eye)])
    Xc = clean.get_data() * 1e6
    Xc -= Xc.mean(axis=0, keepdims=True)                       # the average reference, to machine precision
    mats = matrices(ica, np.flatnonzero(eye), proba)
    record["weights_check"] = check_matrices(mats, X, Xc, ica.get_sources(raw).get_data())
    record.update(
        components=int(proba.shape[0]), iterations=iterations, converged=bool(converged),
        eye_components=[int(k) for k in np.flatnonzero(eye)],
        eye_probabilities=[round(float(p), 4) for p in proba[eye, EYE]],
        classes=[ICLABEL_CLASSES[int(p.argmax())] for p in proba],
        probabilities=np.round(proba, 4).tolist(),
        frontopolar_p99_after=frontopolar_amplitude(Xc, fp),
        energy_removed=float(1.0 - np.sum((Xc - Xc.mean(axis=0)) ** 2) / np.sum((X - X.mean(axis=0)) ** 2)),
    )
    if ocular is not None:
        record["ocular_events_energy_after"] = ocular_events_energy(Xc, ocular, ocular_events, n)
    return Xc, record, ica, mats


def matrices(ica, removed, proba):
    """The decomposition in EEGLAB's terms, for the output file.

    icaweights (components x electrodes) gives the sources of the data the ICA was
    fitted to, in µV as the output file holds them: sources = icaweights * data
    (a million times MNE's sources, which is of no consequence, as icawinv carries
    the same factor); icawinv (electrodes x components) gives the data back:
    data = icawinv * sources.  `removed` are the 0-based indices of the components
    removed here (1-based in the file).  MNE scales every electrode by a whitener
    and removes the mean before its PCA; the whitener is folded into the matrices.
    """
    import mne_icalabel

    n = ica.n_components_
    whitener = np.asarray(ica.pre_whitener_).ravel()
    pca = ica.pca_components_[:n]
    return dict(
        icaweights=(ica.unmixing_matrix_ @ pca) / whitener[None, :],
        icawinv=whitener[:, None] * (pca.T @ ica.mixing_matrix_),
        removed=[int(k) + 1 for k in removed],
        classes=list(ICLABEL_CLASSES), probabilities=np.asarray(proba, dtype=float),
        version="mne-icalabel %s" % getattr(mne_icalabel, "__version__", "?"),
    )


def check_matrices(mats, X, Xc, sources):
    """Whether the stored matrices reproduce what MNE did, on the data X (µV) and its
    cleaned version Xc. MNE's `sources` are those of the data in volts; the stored
    weights apply to µV, so they give the sources times a million.  Returns the
    largest errors."""
    weights, inverse = mats["icaweights"], mats["icawinv"]
    own = weights @ X
    offset = own.mean(axis=1, keepdims=True)                  # MNE removes the mean of the data before the ICA
    own = own - offset
    removed = [k - 1 for k in mats["removed"]]
    rebuilt = X - inverse[:, removed] @ own[removed] if removed else X.copy()
    sd = 1e6 * sources.std(axis=1)
    return dict(
        sources_error_over_sd=float((np.abs(own - 1e6 * sources).max(axis=1) / sd).max()),
        clean_error_uv=float(np.abs(rebuilt - Xc).max()),
        clean_error_over_signal=float(np.abs(rebuilt - Xc).max() / Xc.std()),
        source_offset_over_sd=float((np.abs(offset[:, 0]) / sd).max()),
    )


def ocular_events_energy(X, ocular, events, n):
    """Median over the ocular events of the energy they have inside the ocular
    topographies, µV²; None without events."""
    events = np.asarray(events, dtype=int)
    if not len(events):
        return None
    V = ocular @ (ocular.T @ X)
    e = np.stack([V[:, k * n:(k + 1) * n].var(axis=1).mean() for k in events])
    return float(np.median(e))
