"""Grand-average ERPs of the face data after the automatic protocol and after the
three earlier practices of the previous protocol, made as in the previous
protocol (its get_ERP_func.m): epochs from -500 to 1500 ms, the mean of the
500 to 4 ms before the stimulus subtracted as baseline, every trial kept, the
mean over the trials of a recording, then the mean over the recordings.

Conditions: S 22 happy face, S 21 non-happy face (S 23 is not used).

    python -m autoprotocol.erp --sets <three_practices/sets> --auto auto_cleaned --out figures_auto
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import warnings

import numpy as np

CONDITIONS = {"happy": "S 22", "non-happy": "S 21"}
PRE_MS, POST_MS = 500, 1500
PRACTICES = {  # the three practices: folder in --sets and the name of a recording's file
    "lsk": ("lsk", "OKface_{code}_{session}.set"),
    "lyz": ("lyz", "cleanedface_{code}_{session}.set"),
    "oyg": ("oyg", "face_{code}_{session}.set"),
}
AUTO = "automatic"
STYLE = {  # colour and line width of every way of preprocessing: as Figure 10 of the previous protocol
    "lsk": ("#f0a0a0", "#a8c4f0", 1.0), "lyz": ("#d86060", "#6a90e0", 1.0), "oyg": ("#b03030", "#3050b0", 1.0),
    AUTO: ("#e8262a", "#1f4fd8", 2.2),
}
LABELS = {"lsk": "researcher 1", "lyz": "researcher 2", "oyg": "researcher 3", AUTO: "automatic protocol"}
CODES = "001 003 004 005 006 008 010 015 017 018 019 020 021 022 024 025 027 028 032 034".split()
SHOW_CHANNELS = ("Fz", "Cz", "Pz", "Oz", "P7", "P8", "P3", "P4", "C3", "C4", "T7", "T8")


def load_recording(path):
    """(electrodes x samples in µV, event samples by condition, channel names, sampling rate)
    of an EEGLAB file, average-referenced, as get_ERP_func.m does before epoching."""
    import mne

    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    raw.set_eeg_reference("average", projection=False, verbose=False)
    sfreq = raw.info["sfreq"]
    descriptions = np.array([str(d).strip() for d in raw.annotations.description])
    events = {cond: np.round(raw.annotations.onset[descriptions == marker] * sfreq).astype(int) for cond, marker in CONDITIONS.items()}
    return raw.get_data() * 1e6, events, raw.ch_names, sfreq


def erp(X, samples, sfreq):
    """(electrodes, times) mean over the trials at the given stimulus samples."""
    pre, post = int(round(PRE_MS / 1000 * sfreq)), int(round(POST_MS / 1000 * sfreq))
    keep = [s for s in samples if s - pre >= 0 and s + post + 1 <= X.shape[1]]
    epochs = np.stack([X[:, s - pre:s + post + 1] for s in keep])           # trials x electrodes x times
    epochs -= epochs[:, :, :pre].mean(axis=2, keepdims=True)                 # baseline: -500 to -4 ms
    return epochs.mean(axis=0), len(keep)


def times(sfreq):
    return (np.arange(int(round((PRE_MS + POST_MS) / 1000 * sfreq)) + 1) - int(round(PRE_MS / 1000 * sfreq))) / sfreq * 1000


def collect(sets_dir, auto_dir, codes, sessions=(1, 2), auto_suffix="_auto"):
    """Every recording's ERP for every way of preprocessing.

    Returns channel names, times, erps[(way, condition)] = (recordings, electrodes, times) with
    the recordings in the order (code, session), trials[(way, condition)] the number of trials
    per recording, the missing files, and the names of the recordings."""
    ways = dict(PRACTICES)
    erps, trials, missing, names, t, recordings = {}, {}, [], None, None, []
    for way in list(ways) + [AUTO]:
        for cond, marker in CONDITIONS.items():
            rows, n_trials = [], []
            for code in codes:
                for session in sessions:
                    if way == "lsk" and cond == "happy":
                        recordings.append("%s_%d" % (code, session))
                    if way == AUTO:
                        path = Path(auto_dir) / ("face_%s_%d%s.set" % (code, session, auto_suffix))
                    else:
                        path = Path(sets_dir) / ways[way][0] / ways[way][1].format(code=code, session=session)
                    if not path.exists():
                        missing.append(str(path))
                        continue
                    X, events, names_, sfreq = load_recording(path)
                    if names is None:
                        names, t = names_, times(sfreq)
                    if names_ != names:
                        raise ValueError("channels of %s differ from the others" % path)
                    erp_r, n = erp(X, events[cond], sfreq)
                    rows.append(erp_r)
                    n_trials.append(n)
            erps[(way, cond)] = np.stack(rows) if rows else np.zeros((0, len(names), len(t)))
            trials[(way, cond)] = n_trials
    return names, t, erps, trials, missing, recordings


def plot_grand_average(path, names, t, erps, channel="Pz"):
    """Figure 10 of the previous protocol with a fourth way of preprocessing added (left),
    and the difference between the conditions for all four (right)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    j = names.index(channel)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for cond, key in (("non-happy", 0), ("happy", 1)):
        for way in ("lsk", "lyz", "oyg", AUTO):
            colour = STYLE[way][key]
            axes[0].plot(t, erps[(way, cond)][:, j, :].mean(axis=0), color=colour, lw=STYLE[way][2], label="%s face, %s" % (cond, LABELS[way]))
    for way in ("lsk", "lyz", "oyg", AUTO):
        diff = (erps[(way, "non-happy")] - erps[(way, "happy")])[:, j, :].mean(axis=0)
        axes[1].plot(t, diff, color="0.2" if way == AUTO else "0.6", lw=STYLE[way][2], ls="-" if way == AUTO else "--", label=LABELS[way])
    for ax, title in zip(axes, ("Grand-average ERP at %s (n = %d recordings)" % (channel, len(erps[(AUTO, "happy")])), "Non-happy minus happy, %s" % channel)):
        ax.axhline(0, color="0.5", lw=0.6)
        ax.axvline(0, color="0.5", lw=0.6)
        ax.set_xlim(t[0], t[-1])
        ax.set_xlabel("Time after stimulus presentation (ms)")
        ax.set_ylabel("Potential (µV)")
        ax.set_title(title, fontsize=10)
    values = np.concatenate([erps[k][:, j, :].mean(axis=0) for k in erps if len(erps[k])])   # one y axis for both panels
    lo, hi = values.min(), values.max()
    pad = 0.1 * (hi - lo)
    for ax in axes:
        ax.set_ylim(lo - pad, hi + pad)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8.5, frameon=False, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(str(path) + "." + ext, dpi=200)
    plt.close(fig)


def plot_by_pipeline(path, names, t, erps, channel="Pz"):
    """One panel per way of preprocessing, the two conditions in each, the same y axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    j = names.index(channel)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
    for ax, way in zip(axes, ("lsk", "lyz", "oyg", AUTO)):
        for cond, key in (("non-happy", 0), ("happy", 1)):
            ax.plot(t, erps[(way, cond)][:, j, :].mean(axis=0), color=STYLE[AUTO][key], lw=1.8, label=cond)
        ax.axhline(0, color="0.5", lw=0.6)
        ax.axvline(0, color="0.5", lw=0.6)
        ax.set_xlim(t[0], t[-1])
        ax.set_xlabel("Time after stimulus presentation (ms)")
        ax.set_title("%s (%d recordings)" % (LABELS[way], len(erps[(way, "happy")])), fontsize=10)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    axes[0].set_ylabel("Potential (µV), %s" % channel)
    fig.tight_layout()
    fig.savefig(str(path) + ".png", dpi=160)
    plt.close(fig)


def plot_channels(path, names, t, erps, channels=SHOW_CHANNELS):
    """Grand averages at several electrodes, the two conditions, every way as a line style."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    channels = [c for c in channels if c in names]
    ncol = 4
    nrow = int(np.ceil(len(channels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow), squeeze=False, sharex=True)
    styles = {"lsk": ":", "lyz": "--", "oyg": "-.", AUTO: "-"}
    for ax, ch in zip(axes.ravel(), channels):
        j = names.index(ch)
        for cond, key in (("non-happy", 0), ("happy", 1)):
            for way in ("lsk", "lyz", "oyg", AUTO):
                ax.plot(t, erps[(way, cond)][:, j, :].mean(axis=0), color=STYLE[AUTO][key], lw=2.0 if way == AUTO else 1.0, ls=styles[way],
                        label="%s, %s" % (cond, LABELS[way]) if ch == channels[0] else None)
        ax.axhline(0, color="0.5", lw=0.6)
        ax.axvline(0, color="0.5", lw=0.6)
        ax.set_title(ch, fontsize=10)
        ax.set_xlim(t[0], t[-1])
    for ax in axes[-1]:
        ax.set_xlabel("Time (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("µV")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8.5, frameon=False, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(str(path) + ".png", dpi=130)
    plt.close(fig)


def write_tables(path_base, names, t, erps, recordings):
    """The grand averages (µV) of every way, condition and channel in a CSV file, and every
    recording's ERP (µV, float32) in one npz: erps[condition, way, recording, channel, time]."""
    with open(str(path_base) + "_grand_average.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["way", "condition", "channel", "recordings"] + ["%.0f ms" % x for x in t])
        for (way, cond), arr in erps.items():
            if len(arr):
                g = arr.mean(axis=0)
                for j, ch in enumerate(names):
                    w.writerow([way, cond, ch, len(arr)] + ["%.5f" % v for v in g[j]])
    ways = [w for w in ("lsk", "lyz", "oyg", AUTO) if len(erps[(w, "happy")])]
    conds = list(CONDITIONS)
    np.savez_compressed(str(path_base) + "_per_recording.npz",
                        erps=np.stack([np.stack([erps[(w, c)] for w in ways]) for c in conds]).astype(np.float32),
                        ways=np.array(ways), conditions=np.array(conds), channels=np.array(names), times_ms=t, recordings=np.array(recordings))


def measures(names, t, erps, channel="Pz"):
    """Numbers of the grand average at one channel, for the report."""
    j = names.index(channel)
    rows = {}
    for (way, cond), arr in erps.items():
        g = arr[:, j, :].mean(axis=0)
        win = lambda a, b: (t >= a) & (t <= b)
        rows[(way, cond)] = dict(
            n1_uv=float(g[win(100, 250)].min()), n1_ms=float(t[win(100, 250)][g[win(100, 250)].argmin()]),
            p3_uv=float(g[win(250, 650)].max()), p3_ms=float(t[win(250, 650)][g[win(250, 650)].argmax()]),
            late_uv=float(g[win(900, 1400)].mean()), sd_participants_p3_uv=float(arr[:, j, :][:, win(250, 650)].max(axis=1).std(ddof=1)))
    return rows


def difference_map(path_base, names, erps, t, tmin, tmax, way=AUTO):
    """Scalp map of the mean difference (non-happy minus happy) from tmin to tmax ms, grand
    average over the recordings, after one way of preprocessing.  Returns the per-electrode
    values (µV), their SD over recordings, and the paired t values.  A CSV and a PNG/PDF are
    written to `path_base`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne
    from mne.viz import plot_topomap

    win = (t >= tmin) & (t <= tmax)
    d = (erps[(way, "non-happy")] - erps[(way, "happy")])[:, :, win].mean(axis=2)   # recordings x electrodes
    mean, sd = d.mean(axis=0), d.std(axis=0, ddof=1)
    tval = mean / (sd / np.sqrt(len(d)))
    info = mne.create_info(names, 250.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="raise")
    lim = float(np.abs(mean).max())
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plot_topomap(mean, info, axes=ax, show=False, sensors=True, sphere="eeglab", res=64, vlim=(-lim, lim),
                     contours=6, cmap="RdBu_r", names=names)
    ax.set_title("%s, %d recordings\nnon-happy minus happy, %d–%d ms" % (LABELS[way], len(d), tmin, tmax), fontsize=10)
    cbar = fig.colorbar(ax.images[0], ax=ax, shrink=0.8, format="%.1f")
    cbar.set_label("µV")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(str(path_base) + "." + ext, dpi=200)
    plt.close(fig)
    with open(str(path_base) + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["electrode", "mean_uv", "sd_over_recordings_uv", "paired_t", "non_happy_uv", "happy_uv"])
        for j, ch in enumerate(names):
            w.writerow([ch, "%.4f" % mean[j], "%.4f" % sd[j], "%.3f" % tval[j],
                        "%.4f" % erps[(way, "non-happy")][:, j, win].mean(), "%.4f" % erps[(way, "happy")][:, j, win].mean()])
    return mean, sd, tval


def main(argv=None):
    parser = argparse.ArgumentParser(prog="autoprotocol.erp", description="Grand-average ERPs after the automatic protocol and after the three practices")
    parser.add_argument("--sets", required=True, help="folder with the three practices (lsk, lyz, oyg)")
    parser.add_argument("--auto", default="auto_cleaned", help="folder with the files of the automatic protocol")
    parser.add_argument("--out", default="figures_auto")
    parser.add_argument("--codes", nargs="*", default=CODES)
    parser.add_argument("--sessions", nargs="*", type=int, default=[1, 2])
    parser.add_argument("--suffix", default="_auto")
    parser.add_argument("--difference-map", nargs=2, type=float, metavar=("FROM_MS", "TO_MS"),
                        help="also a scalp map of the difference non-happy minus happy over this window")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names, t, erps, trials, missing, recordings = collect(args.sets, args.auto, args.codes, args.sessions, args.suffix)
    if missing:
        print("missing files:", *missing, sep="\n  ")
    plot_grand_average(out / "erp_grand_average_Pz", names, t, erps)
    plot_by_pipeline(out / "erp_by_pipeline_Pz", names, t, erps)
    plot_channels(out / "erp_grand_average_channels", names, t, erps)
    write_tables(out / "erp", names, t, erps, recordings)
    rows = measures(names, t, erps)
    print("recordings per way:", {k[0]: len(v) for k, v in erps.items() if k[1] == "happy"})
    print("trials per recording (mean):", {k: round(float(np.mean(v)), 1) for k, v in trials.items()})
    print("%-12s %-9s | %7s %6s | %7s %6s | %7s | %s" % ("way", "cond", "N1 µV", "ms", "P3 µV", "ms", "late µV", "r with automatic"))
    j = names.index("Pz")
    for (way, cond), m in rows.items():
        g = erps[(way, cond)][:, j, :].mean(axis=0)
        r = float(np.corrcoef(g, erps[(AUTO, cond)][:, j, :].mean(axis=0))[0, 1])
        print("%-12s %-9s | %7.2f %6.0f | %7.2f %6.0f | %7.2f | %.4f" % (way, cond, m["n1_uv"], m["n1_ms"], m["p3_uv"], m["p3_ms"], m["late_uv"], r))
    with open(out / "erp_measures.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["way", "condition", "N1_uv", "N1_ms", "P3_uv", "P3_ms", "late_900_1400_uv", "sd_participants_P3_uv"])
        for (way, cond), m in rows.items():
                w.writerow([way, cond] + ["%.4f" % m[k] for k in ("n1_uv", "n1_ms", "p3_uv", "p3_ms", "late_uv", "sd_participants_p3_uv")])
    if args.difference_map:
        a, b = (int(x) for x in args.difference_map)
        mean, sd, tval = difference_map(out / ("erp_difference_%d_%dms" % (a, b)), names, erps, t, a, b)
        for j in np.argsort(-np.abs(mean))[:6]:
            print("%-4s %+.2f µV (sd %.2f, t = %.1f over recordings)" % (names[j], mean[j], sd[j], tval[j]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
