"""Figures of the quality control: the ICA report of a recording and its overview."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

ORANGE, BLUE, GREY, DARK = "#d0772a", "#2457a6", "0.6", "#123a6b"
OCULAR_SHOW = ("Fp1", "Fp2", "F7", "F8", "Fz", "Pz")


def ica_report(ica, proba, eye, info, path, title, eye_prob):
    """Scalp maps of all components with their ICLabel class and eye probability;
    the removed ones in red."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mne.viz import plot_topomap

    from .ica import ICLABEL_CLASSES

    n = proba.shape[0]
    ncol = 8
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.1 * ncol, 2.3 * nrow), squeeze=False)
    patterns = ica.get_components()
    for k in range(n):
        ax = axes[k // ncol, k % ncol]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plot_topomap(patterns[:, k], info, axes=ax, show=False, sensors=False, sphere="eeglab", res=64)
        ax.set_title("#%d %s %.0f%%\neye %.0f%%%s" % (
            k, ICLABEL_CLASSES[int(np.argmax(proba[k]))], 100 * proba[k].max(), 100 * proba[k, 2],
            "  REMOVED" if k in eye else ""), fontsize=8, color="red" if k in eye else "black")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("%s: ICA components (ICLabel; red = removed, eye probability > %.0f%%)" % (title, 100 * eye_prob), fontsize=11)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=60)
    plt.close(fig)


def _row(fig, gs, row, Xa, Xb, a, b, names, chans, colours, labels, sfreq):
    """Six electrodes, one axis each, with the data before (Xa) and after (Xb) a step."""
    t = (a + np.arange(b - a)) / sfreq
    for col, ch in enumerate(chans):
        ax = fig.add_subplot(gs[row, col])
        j = names.index(ch)
        ax.plot(t, Xa[j, a:b], color=colours[0], lw=0.7, label=labels[0])
        ax.plot(t, Xb[j, a:b], color=colours[1], lw=0.7, label=labels[1])
        lim = max(1.05 * max(np.abs(Xa[j, a:b]).max(), np.abs(Xb[j, a:b]).max()), 5.0)
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(-lim, lim)
        ax.set_title("%s  (±%.0f µV)" % (ch, lim), fontsize=9)
        ax.tick_params(labelsize=7)
        if col == 0:
            ax.legend(fontsize=7, frameon=False, loc="upper left")


def _top_electrodes(X, a, b, k):
    return list(np.argsort(-np.sqrt((X[:, a:b] ** 2).mean(axis=1)))[:k])


def overview_figure(path, name, names, X1, X2, X3, X4, sfreq, E, rec3, rec4, rec5, s, bad=()):
    """One figure per recording: the segment energy after steps 2, 3 and 5; the largest
    cluster of step 3, the largest ocular event across the ICA, and the largest cluster
    of step 5, each before and after its step (the six electrodes with the most energy).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import textwrap

    seg = int(round(sfreq * s.seg_s))
    fig = plt.figure(figsize=(19, 15))
    gs = fig.add_gridspec(4, 6, height_ratios=[1.25, 1, 1, 1], hspace=0.62, wspace=0.28, left=0.04, right=0.99, top=0.90, bottom=0.03)

    ax = fig.add_subplot(gs[0, :])
    t = (np.arange(len(E["after_step2"])) + 0.5) * s.seg_s
    ax.semilogy(t, E["after_step2"], color=GREY, lw=0.6, label="after step 2: interpolated, average-referenced")
    ax.semilogy(t, E["after_step3"], color=ORANGE, lw=0.6, label="after step 3: first transient removal")
    ax.semilogy(t, E["after_step5"], color=BLUE, lw=0.8, label="after step 5: final")
    ax.axhline(rec3["threshold"]["threshold"], color=ORANGE, ls="--", lw=0.8)
    ax.axhline(rec5["threshold"]["threshold"], color=BLUE, ls="--", lw=0.8)
    low = np.median(E["after_step2"]) / 4
    for rec, colour in ((rec3, ORANGE), (rec5, BLUE)):
        for c in rec["clusters"]:
            ax.axvspan(c["start_s"], c["end_s"], ymin=0, ymax=0.06, color=colour, lw=0)
    ax.set_ylim(low, max(E["after_step2"].max(), E["after_step3"].max(), E["after_step5"].max()) * 3)
    ax.set_xlabel("s", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=3)
    o = rec3.get("ocular", {})
    fig.suptitle(textwrap.fill("%s: energy of every second (µV²; bars along the bottom = corrected clusters, orange step 3, blue step 5). "
                 "Thresholds: step 3 %.1f × median, step 5 %.1f × median. Step 3: %d segments in %d clusters, %d PCs, %d still above; "
                 "%d ocular events (%.0f %% of the time) protected. Step 4: %d eye components %s, frontopolar 99th percentile %.0f → %.0f µV. "
                 "Step 5: %d segments in %d clusters, %d PCs, %d still above. Problematic electrodes interpolated: %s." % (
                     name, rec3["threshold"]["multiple_of_median"], rec5["threshold"]["multiple_of_median"],
                     rec3["segments_flagged"], rec3["clusters_repaired"], sum(c["pcs_removed"] for c in rec3["clusters"]),
                     rec3["segments_flagged_still_above"], o.get("events", 0), 100 * o.get("share_of_time", 0.0),
                     len(rec4["eye_components"]), rec4["eye_components"], rec4["frontopolar_p99_before"], rec4["frontopolar_p99_after"],
                     rec5["segments_flagged"], rec5["clusters_repaired"], sum(c["pcs_removed"] for c in rec5["clusters"]),
                     rec5["segments_flagged_still_above"], ", ".join(bad) or "none"), 200), fontsize=9.5, va="top", y=0.995)

    labels = ("before", "after")
    if rec3["clusters"]:
        c = max(rec3["clusters"], key=lambda c: c["energy_before"])
        a, b = max(0, int((c["start_s"] - 2.5) * sfreq)), min(X1.shape[1], int((c["end_s"] + 2.5) * sfreq))
        chans = [names[j] for j in _top_electrodes(X1, a, b, 6)]
        _row(fig, gs, 1, X1, X2, a, b, names, chans, (GREY, ORANGE), labels, sfreq)
        title3 = "Largest cluster of step 3: %s–%s s, %d PCs, energy %.0f → %.0f µV²" % (c["start_s"], c["end_s"], c["pcs_removed"], c["energy_before"], c["energy_after"])
    else:
        title3 = "Step 3 found nothing to correct"
        for col in range(6):
            fig.add_subplot(gs[1, col]).axis("off")
    events = rec3.get("ocular_events", [])
    if events:
        k = events[int(np.argmax(E["after_step2"][events]))]
        a, b = max(0, int((k - 2) * seg)), min(X1.shape[1], int((k + 3) * seg))
        chans = [c for c in OCULAR_SHOW if c in names]
        _row(fig, gs, 2, X2, X3, a, b, names, chans, (GREY, DARK), labels, sfreq)
        title4 = "Largest ocular event, across the ICA: %d–%d s (energy of the ocular events %.0f → %.0f µV²; Fp 99th percentile %.0f → %.0f µV)" % (
            k, k + 1, rec4["ocular_events_energy_before"] or 0, rec4["ocular_events_energy_after"] or 0,
            rec4["frontopolar_p99_before"], rec4["frontopolar_p99_after"])
    else:
        title4 = "No ocular event found"
        for col in range(6):
            fig.add_subplot(gs[2, col]).axis("off")
    if rec5["clusters"]:
        c = max(rec5["clusters"], key=lambda c: c["energy_before"])
        a, b = max(0, int((c["start_s"] - 2.5) * sfreq)), min(X1.shape[1], int((c["end_s"] + 2.5) * sfreq))
        chans = [names[j] for j in _top_electrodes(X3, a, b, 6)]
        _row(fig, gs, 3, X3, X4, a, b, names, chans, (GREY, BLUE), labels, sfreq)
        title5 = "Largest cluster of step 5: %s–%s s, %d PCs, energy %.0f → %.0f µV²" % (c["start_s"], c["end_s"], c["pcs_removed"], c["energy_before"], c["energy_after"])
    else:
        title5 = "Step 5 found nothing to correct"
        for col in range(6):
            fig.add_subplot(gs[3, col]).axis("off")
    axes = fig.axes[1:]
    for row, title in ((1, title3), (2, title4), (3, title5)):
        first = axes[(row - 1) * 6].get_position()
        fig.text(0.5, first.y1 + 0.028, title, ha="center", va="bottom", fontsize=10, fontweight="bold")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=75)
    plt.close(fig)
