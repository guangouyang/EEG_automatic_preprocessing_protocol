"""Steps 3 and 5: transient artifacts, found segment by segment and removed
cluster by cluster with PCA.

The recording is cut into segments of one second.  The energy of a segment is
the variance of all electrodes together (their mean variance).  A segment whose
energy is an outlier carries a transient artifact; so does a segment in which a
single electrode has far more energy than the others (a pop or a spike on one
electrode does not raise the energy of the scalp much).  Flagged segments form
clusters.  In every cluster the principal components of the signal are computed
and the ones with the largest variance are removed, one after the other, until
no segment of the cluster is an outlier any more (in the previous protocol the
components were removed until the window's amplitude was back to normal); the
correction is faded in and out with cosine ramps beyond the ends of the cluster.

Step 3 runs before the ICA.  Eye blinks and eye movements are to be left for
the ICA, so the energy of a segment is taken outside the two ocular
topographies, and a segment whose energy lies almost entirely in them is an
ocular event, not an artifact.  The components removed from a cluster are taken
from the data outside the ocular topographies, so that eye activity is not what
gets removed; what an artifact has inside them is left as well, unless it is
larger than the participant's own large blinks, in which case its leading
components are removed there too.  Step 5 runs after the ICA and uses the
energy itself.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .utils import ramp, runs, windows


def electrode_energies(Y, n):
    """(electrodes, segments) variance of every electrode in every segment, µV²."""
    return windows(Y, n).var(axis=2)


def segment_energy(Y, n):
    """(segments) the energy of a segment: the variance of all electrodes together."""
    return electrode_energies(Y, n).mean(axis=0)


def focal_ratio(V):
    """(segments) the largest electrode energy over the median electrode energy
    of the segment. It is a few in ordinary EEG and large when one electrode
    carries a pop or a spike."""
    return V.max(axis=0) / (np.median(V, axis=0) + 1e-30)


def ocular_basis(Y, channels, names):
    """(electrodes, 2) orthonormal basis of the ocular topographies: the
    regression of every electrode on the sum of the two frontopolar electrodes
    (blink-like) and on their difference (horizontal eye movement-like)."""
    i, j = names.index(channels[0]), names.index(channels[1])
    H = np.stack([Y[i] + Y[j], Y[i] - Y[j]])
    B = np.linalg.solve(H @ H.T, H @ Y.T).T
    return np.linalg.qr(B)[0]


def _gamma_shape(ratio):
    """Shape parameter of a gamma distribution whose 90th percentile is `ratio`
    times its median. The ratio is 44.7 for a shape near 0 and falls to 1 as
    the shape grows; it is found by bisection on the logarithm of the shape."""
    lo, hi = np.log(1e-3), np.log(1e7)
    for _ in range(100):
        k = np.exp((lo + hi) / 2)
        if stats.gamma.ppf(0.9, k) / stats.gamma.ppf(0.5, k) > ratio:
            lo = np.log(k)
        else:
            hi = np.log(k)
    return float(np.exp((lo + hi) / 2))


def _fit_gamma(E):
    """Gamma distribution fitted to energies by matching their median and their
    90th percentile: shape and scale."""
    q50, q90 = np.percentile(E, [50, 90])
    shape = _gamma_shape(q90 / q50)
    return shape, q50 / stats.gamma.ppf(0.5, shape)


def energy_threshold(E, alpha=0.01, min_ratio=4.0, rule="gamma"):
    """Energy above which a segment is an outlier.
    E are the segment energies of a recording, all positive. Energy is skewed
    and cannot be negative, so a Gaussian is not a good model for it. Two rules:
    "gamma": a gamma distribution is fitted to the bulk of the energies by
    matching their median and their 90th percentile, repeating the fit on the
    segments below the threshold so that artifacts do not shape it. The
    threshold is its (1 - alpha/N) quantile, N being the number of segments: a
    recording without artifacts has at most `alpha` false alarms to expect. The
    energy of a segment of stationary Gaussian signals is chi-square, a special
    case of the gamma; the fitted shape is smaller than that because the EEG's
    amplitude itself fluctuates.
    "lognormal": the median of the log energies plus a robust number of their
    spreads, with the same quantile of a normal distribution fitted to the log.

    With both, the threshold is at least `min_ratio` times the median energy, so
    that in a very even recording the rule does not fire on mere fluctuations.
    Returns the threshold and a dict describing the fit.
    """
    E = np.asarray(E, dtype=float)
    E = E[np.isfinite(E) & (E > 0)]
    n = len(E)
    med = float(np.median(E))
    z = float(stats.norm.ppf(1 - alpha / n))
    if rule == "lognormal":
        log_e = np.log(E)
        m = float(np.median(log_e))
        mad = float(1.4826 * np.median(np.abs(log_e - m)))
        thr, info = float(np.exp(m + z * mad)), dict(spread_log=mad)
    elif rule == "gamma":
        keep = np.ones(n, dtype=bool)
        shape = scale = thr = None
        for _ in range(20):
            shape, scale = _fit_gamma(E[keep])
            thr = float(scale * stats.gamma.ppf(1 - alpha / n, shape))
            below = E <= thr
            if below.sum() < 10 or np.array_equal(below, keep):
                break
            keep = below
        info = dict(gamma_shape=shape, gamma_scale=scale)
    else:
        raise ValueError("unknown outlier rule %r (gamma or lognormal)" % rule)
    floor = min_ratio * med
    final = max(thr, floor)
    return final, dict(threshold=final, median_energy=med, multiple_of_median=final / med, rule=rule,
                       fitted_threshold=thr, floor=floor, segments=int(n), quantile_z=z, **info)


def _normal(V, threshold, focal):
    """(segments) True where the segments are not outliers: mean energy at most
    `threshold` and, when `focal` is given, no electrode with more than `focal`
    times the median electrode energy."""
    ok = V.mean(axis=0) <= threshold
    if focal:
        ok &= focal_ratio(V) <= focal
    return ok


def merge(runs_of_segments, max_gap):
    """Runs of flagged segments, joined when they are at most `max_gap` segments apart."""
    merged = []
    for a, b in runs_of_segments:
        if merged and a - merged[-1][1] <= max_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def correct_clusters(Y, clusters, basis, n, threshold, pad, max_pcs, sfreq, focal=None):
    """Correction that removes the leading principal components of every cluster.

    Y: the data that get corrected (electrodes x samples); only their shape is used.
    basis: the data the components are computed from, removed from, and judged
    (Y itself; or Y outside the ocular topographies; or Y inside them).
    n: samples per segment. threshold: the energy a flagged segment may have at most.
    focal: the largest ratio of electrode energies a flagged segment may have at most.
    pad: samples over which the correction fades out beyond each end of a cluster.

    Returns the correction (electrodes x samples, to be subtracted from Y) and
    one record per cluster.
    """
    C = np.zeros_like(Y)
    records = []
    n_t = Y.shape[1]
    for s0, s1 in clusters:
        a, b = s0 * n, s1 * n                                  # the flagged part, in samples
        lo, hi = max(0, a - pad), min(n_t, b + pad)
        w = np.ones(hi - lo)
        if lo < a:
            w[: a - lo] = ramp(a - lo, rising=True)
        if hi > b:
            w[b - lo:] = ramp(hi - b, rising=False)
        block = basis[:, lo:hi]                                # the components are taken from it and removed from it
        U, S, _ = np.linalg.svd(block, full_matrices=False)
        first, last = a - lo, b - lo
        limit = min(max_pcs, U.shape[1])
        k_used, ok = limit, False
        for k in range(1, limit + 1):
            trial = block - U[:, :k] @ (U[:, :k].T @ block)
            if np.all(_normal(electrode_energies(trial[:, first:last], n), threshold, focal)):
                k_used, ok = k, True
                break
        removed = U[:, :k_used] @ (U[:, :k_used].T @ block)
        C[:, lo:hi] += removed * w
        V0 = electrode_energies(block[:, first:last], n)
        V1 = electrode_energies((block - removed)[:, first:last], n)
        records.append(dict(start_s=s0 * n / sfreq, end_s=s1 * n / sfreq, n_segments=int(s1 - s0),
                           pcs_removed=int(k_used), normal=bool(ok),
                           energy_before=float(V0.mean(axis=0).max()), energy_after=float(V1.mean(axis=0).max()),
                           focal_before=float(focal_ratio(V0).max()), focal_after=float(focal_ratio(V1).max()),
                           pc1_share=float(S[0] ** 2 / np.sum(S ** 2))))
    return C, records


def transient_step(Y, sfreq, s, ocular=None):
    """One transient-removal step on Y (electrodes x samples, µV).

    ocular: the basis of the ocular topographies in step 3, None in step 5.
    Returns the cleaned data and the record of the step.
    """
    n = int(round(sfreq * s.seg_s))
    E_total = windows(Y, n).var(axis=2).mean(axis=0)
    Yo = Y - ocular @ (ocular.T @ Y) if ocular is not None else Y
    V = electrode_energies(Yo, n)
    E, R = V.mean(axis=0), focal_ratio(V)
    threshold, info = energy_threshold(E, s.outlier_alpha, s.outlier_min_ratio, s.outlier_rule)
    median = info["median_energy"]
    outlier = E > threshold
    focal = R > s.focal_ratio if s.focal_ratio else np.zeros(len(E), dtype=bool)
    flagged = outlier | focal
    record = dict(threshold=info, segments_total=int(len(E)), ocular_events=[],
                  segments_outliers=int(outlier.sum()), segments_focal_only=int((focal & ~outlier).sum()),
                  focal_electrodes=[[int(k), int(np.argmax(V[:, k]))] for k in np.flatnonzero(focal)],
                  focal_highest=float(R.max()))
    if ocular is not None:
        share = (E_total - E) / (E_total + 1e-30)                 # the ocular share of a segment's energy
        event = (share >= s.ocular_share) & (E_total > threshold)  # a blink or an eye movement
        flagged &= ~event
        # What an artifact has in the ocular topographies is left alone, so that eye activity is
        # left whole, but only up to the energy of this participant's own large blinks: beyond
        # that it is the artifact, not a blink. Measured against the median energy of the recording.
        E_in = windows(ocular @ (ocular.T @ Y), n).var(axis=2).mean(axis=0)
        limit = float(np.percentile(E_in[event], s.ocular_limit_quantile * 100)) if event.any() else threshold
        record["ocular"] = dict(
            events=int(event.sum()), seconds=float(event.sum() * n / sfreq), share_of_time=float(event.mean()),
            energy_of_events_over_median=float(np.median(E_total[event]) / median) if event.any() else None,
            highest_energy_over_median=float(E_total.max() / median),
            flagged_before_protection=int((outlier | focal).sum()),
            events_with_excess=int((event & outlier).sum()),
            excess_of_events_over_median=float(np.median(E[event & outlier]) / median) if (event & outlier).any() else None,
            ocular_part_of_flagged_over_median_total=float(np.median(E_in[flagged]) / np.median(E_total)) if flagged.any() else None,
            ocular_part_of_flagged_max_over_median_total=float(E_in[flagged].max() / np.median(E_total)) if flagged.any() else None,
            limit_over_median_total=float(limit / np.median(E_total)))
        record["ocular_events"] = np.flatnonzero(event).tolist()
    gap = int(round(s.max_gap_s / s.seg_s))
    clusters = merge(runs(flagged), gap)
    pad = int(round(s.pad_s * sfreq))
    C, record["clusters"] = correct_clusters(Y, clusters, Yo, n, threshold, pad, s.max_pcs, sfreq, s.focal_ratio)
    record["ocular_capped"] = []
    if ocular is not None and clusters:
        in_ocular = ocular @ (ocular.T @ Y)
        to_cap = [c for c in clusters if E_in[c[0]:c[1]].max() > limit]
        if to_cap:
            C_cap, record["ocular_capped"] = correct_clusters(in_ocular, to_cap, in_ocular, n, limit, pad, 2, sfreq)
            C += C_cap
    cleaned = Y - C
    judged = cleaned - ocular @ (ocular.T @ cleaned) if ocular is not None else cleaned
    V_after = electrode_energies(judged, n)
    still = ~_normal(V_after, threshold, s.focal_ratio)                # ocular events exempt from the step may be among them
    record.update(
        clusters_repaired=len(clusters), segments_flagged=int(flagged.sum()),
        seconds_flagged=float(flagged.sum() * n / sfreq),
        segments_flagged_still_above=int((flagged & still).sum()), segments_still_above_total=int(still.sum()),
        highest_after_over_median=float(V_after.mean(axis=0).max() / median),
        clusters_still_above=[c for c in record["clusters"] if not c["normal"]],
    )
    return cleaned, record
