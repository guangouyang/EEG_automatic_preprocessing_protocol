"""Metrics for comparing ways of preprocessing the same recordings.

Split-half reliability of the conditional effect (the difference between the
ERPs of two conditions): the trials of every condition are split, by their
order, into odd- and even-numbered ones; the effect is computed for each half;
the sessions of a participant are combined; and the two halves are correlated
across the participants.  A way of preprocessing that preserves the signal
gives halves that agree; one that adds noise or removes signal gives halves
that disagree.

    python -m autoprotocol.metrics --sets <three_practices/sets> --auto auto_cleaned --out figures_auto/metrics
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .erp import AUTO, CODES, CONDITIONS, LABELS, PRACTICES, PRE_MS, POST_MS, times

HALVES = ("odd", "even")
EFFECT = ("non-happy", "happy")                         # the effect is non-happy minus happy


def trial_epochs(X, samples, sfreq):
    """(trials, electrodes, times) baseline-corrected epochs of the given stimuli, in their
    order; the epoching of the previous protocol (erp.erp)."""
    pre, post = int(round(PRE_MS / 1000 * sfreq)), int(round(POST_MS / 1000 * sfreq))
    keep = [s for s in samples if s - pre >= 0 and s + post + 1 <= X.shape[1]]
    epochs = np.stack([X[:, s - pre:s + post + 1] for s in keep])           # trials x electrodes x times
    return epochs - epochs[:, :, :pre].mean(axis=2, keepdims=True)


def load_way_file(way, code, session, sets_dir, auto_dir, auto_suffix):
    import mne

    if way == AUTO:
        path = Path(auto_dir) / ("face_%s_%d%s.set" % (code, session, auto_suffix))
    else:
        path = Path(sets_dir) / PRACTICES[way][0] / PRACTICES[way][1].format(code=code, session=session)
    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    raw.set_eeg_reference("average", projection=False, verbose=False)
    sfreq = raw.info["sfreq"]
    descriptions = np.array([str(d).strip() for d in raw.annotations.description])
    events = {cond: np.round(raw.annotations.onset[descriptions == marker] * sfreq).astype(int) for cond, marker in CONDITIONS.items()}
    return raw.get_data() * 1e6, events, raw.ch_names, sfreq


def split_half_effects(codes, sessions, sets_dir, auto_dir, tmin, tmax, channel="Pz", auto_suffix="_auto", parity="within condition"):
    """The conditional effect of every participant, way and half.

    parity, how the trials are numbered:
    "within condition": the trials of each condition in their order, in each session;
    "all stimuli":     every stimulus of the two conditions in its order, so that the split
                       follows the fixed sequence of the task;
    "flipped":         as "within condition", but with the halves swapped in the even sessions,
                       so that any difference between the sessions does not fall on one half.

    Returns (rows, t): rows, one per participant, way and half, with the effect in µV and the
    number of trials; t the times of the epochs in ms.
    """
    rows, t = [], None
    for code in codes:
        for way in list(PRACTICES) + [AUTO]:
            sums = {h: np.zeros(2) for h in HALVES}            # summed over the sessions: [effect x trials, trials]
            n_trials = {h: 0 for h in HALVES}
            for session in sessions:
                X, events, names, sfreq = load_way_file(way, code, session, sets_dir, auto_dir, auto_suffix)
                t = times(sfreq) if t is None else t
                j = names.index(channel)
                swap = parity == "flipped" and session % 2 == 0
                win = (t >= tmin) & (t <= tmax)
                all_samples = np.sort(np.concatenate([events[cond] for cond in EFFECT]))
                means, index = {}, {}
                for cond in CONDITIONS:
                    epochs = trial_epochs(X, events[cond], sfreq)
                    assert len(epochs) == len(events[cond])                       # every stimulus has its whole epoch
                    means[cond] = epochs[:, j, :][:, win].mean(axis=1)             # (trials,) window mean per trial
                    index[cond] = np.searchsorted(all_samples, events[cond]) if parity == "all stimuli" else np.arange(len(epochs))
                for k, half in enumerate(HALVES):                 # k = 0: odd-numbered trials (1st, 3rd, ...), k = 1: even
                    sel = {cond: (index[cond] % 2) == k for cond in CONDITIONS}
                    effect = float(means[EFFECT[0]][sel[EFFECT[0]]].mean() - means[EFFECT[1]][sel[EFFECT[1]]].mean())
                    n = sum(int(sel[cond].sum()) for cond in CONDITIONS)
                    h = HALVES[1 - k] if swap else half
                    sums[h] += [effect * n, n]
                    n_trials[h] += n
            for half in HALVES:
                rows.append(dict(code=code, way=way, half=half, effect_uv=sums[half][0] / sums[half][1], trials=n_trials[half],
                                 way_label=LABELS[way]))
    return rows, t


def reliability(even, odd):
    """Pearson correlation between the halves, its 95 % confidence interval (Fisher's z),
    and the Spearman-Brown estimate for the whole set of trials."""
    n = len(even)
    r = float(np.corrcoef(even, odd)[0, 1])
    z, se = np.arctanh(r), 1.0 / np.sqrt(n - 3)
    return dict(n=n, r=r, r_low=float(np.tanh(z - 1.96 * se)), r_high=float(np.tanh(z + 1.96 * se)),
                spearman_brown=2 * r / (1 + r))


def paired_bootstrap(effects, ways, n_draws=10000, seed=20261201):
    """For every way against the automatic protocol: the 95 % interval of the difference
    between the two reliabilities when the participants are resampled (the same participants
    for every way).  effects: dict way -> (even, odd) arrays over the participants."""
    rng = np.random.default_rng(seed)
    n = len(effects[ways[0]][0])
    out = {}
    for way in ways:
        if way == AUTO:
            continue
        diffs = np.empty(n_draws)
        for d in range(n_draws):
            idx = rng.integers(0, n, n)
            r_auto = np.corrcoef(effects[AUTO][0][idx], effects[AUTO][1][idx])[0, 1]
            r_way = np.corrcoef(effects[way][0][idx], effects[way][1][idx])[0, 1]
            diffs[d] = r_auto - r_way
        p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
        out[way] = dict(diff_low=float(np.percentile(diffs, 2.5)), diff_high=float(np.percentile(diffs, 97.5)), p=float(min(p, 1.0)))
    return out


def plot(path_base, effects, labels, stats, window):
    """Odd against even effect for every way, one panel each, the participants as points."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ways = list(effects)
    fig, axes = plt.subplots(1, len(ways), figsize=(4.4 * len(ways), 5.4), sharex=True, sharey=True)
    all_values = np.concatenate([np.concatenate(v) for v in effects.values()])
    lo, hi = all_values.min(), all_values.max()
    pad = 0.08 * (hi - lo)
    for ax, way in zip(axes, ways):
        odd, even = effects[way][0], effects[way][1]
        ax.axhline(0, color="0.75", lw=0.6)
        ax.axvline(0, color="0.75", lw=0.6)
        ax.scatter(even, odd, s=28, color="#2457a6", edgecolor="white", linewidth=0.5, zorder=3)
        lims = (lo - pad, hi + pad)
        ax.plot(lims, lims, color="0.4", lw=0.7, ls="--")
        ax.set_xlim(*lims)
        ax.set_ylim(*lims)
        s = stats[way]
        ax.set_title("%s\nr = %.2f  [%.2f, %.2f],  n = %d" % (labels[way], s["r"], s["r_low"], s["r_high"], s["n"]), fontsize=10)
        ax.set_xlabel("effect, even-numbered trials (µV)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("effect, odd-numbered trials (µV)")
    fig.suptitle("Split-half reliability of the conditional effect (non-happy minus happy), %s" % window, fontsize=11, y=0.985)
    fig.tight_layout(rect=(0, 0.01, 1, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(str(path_base) + "." + ext, dpi=180, bbox_inches="tight")
    plt.close(fig)


def participant_effects(codes, sessions, sets_dir, auto_dir, tmin, tmax, channel="Pz", auto_suffix="_auto"):
    """The conditional effect of every participant and way, with the two sessions pooled.

    Per participant, way and condition the window mean at `channel` of every single trial
    (µV). From the pooled trials: the difference non-happy minus happy, its standard error
    and 95 % interval from the single trials, Cohen's d (the difference over the pooled
    standard deviation of the trials) and the t value; and the difference of each session.
    Returns the rows and the per-condition trial values (participant, way, condition)."""
    from scipy import stats

    rows, trials = [], {}
    for code in codes:
        for way in list(PRACTICES) + [AUTO]:
            values = {cond: [] for cond in CONDITIONS}
            per_session = []
            for session in sessions:
                X, events, names, sfreq = load_way_file(way, code, session, sets_dir, auto_dir, auto_suffix)
                win = ((times(sfreq) >= tmin) & (times(sfreq) <= tmax))
                j = names.index(channel)
                means = {}
                for cond in CONDITIONS:
                    epochs = trial_epochs(X, events[cond], sfreq)
                    assert len(epochs) == len(events[cond])
                    means[cond] = epochs[:, j, :][:, win].mean(axis=1)
                    values[cond].append(means[cond])
                per_session.append(float(means[EFFECT[0]].mean() - means[EFFECT[1]].mean()))
            a, b = (np.concatenate(values[cond]) for cond in EFFECT)
            n1, n2 = len(a), len(b)
            sp2 = ((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2)
            diff = float(a.mean() - b.mean())
            se = float(np.sqrt(sp2 * (1.0 / n1 + 1.0 / n2)))
            crit = float(stats.t.ppf(0.975, n1 + n2 - 2))
            rows.append(dict(code=code, way=way, way_label=LABELS[way], n_non_happy=n1, n_happy=n2,
                             mean_non_happy_uv=float(a.mean()), mean_happy_uv=float(b.mean()), diff_uv=diff,
                             sd_non_happy_uv=float(a.std(ddof=1)), sd_happy_uv=float(b.std(ddof=1)), cohens_d=diff / np.sqrt(sp2),
                             se_uv=se, ci_low_uv=diff - crit * se, ci_high_uv=diff + crit * se, t_value=diff / se,
                             diff_session1_uv=per_session[0], diff_session2_uv=per_session[-1]))
            trials[(code, way)] = (a, b)
    return rows, trials


def heterogeneity(rows):
    """Whether the participants' effects differ more than their trial noise explains.

    Every participant's effect is taken with its sampling variance from the single trials
    (a random-effects view of the participants). Q is the standard test of heterogeneity
    (chi-square with k - 1 degrees of freedom under the hypothesis that all participants have
    the same effect); I² the share of the spread that is not trial noise; tau the standard
    deviation of the true effects across participants (DerSimonian-Laird)."""
    from scipy import stats

    d = np.array([r["diff_uv"] for r in rows])
    v = np.array([r["se_uv"] ** 2 for r in rows])
    w = 1.0 / v
    mean_w = float((w * d).sum() / w.sum())
    q = float((w * (d - mean_w) ** 2).sum())
    k = len(d)
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    return dict(k=k, mean_uv=float(d.mean()), sd_uv=float(d.std(ddof=1)), mean_se_uv=float(np.sqrt(v.mean())),
                q=q, q_p=float(stats.chi2.sf(q, k - 1)), i2=float(max(0.0, (q - (k - 1)) / q)) if q > 0 else 0.0,
                tau_uv=float(np.sqrt(tau2)))


def effect_size_summary(rows, codes):
    """Per way: the mean effect over the participants, the share of participants whose interval
    excludes zero, the heterogeneity of the effects, and the correlation between the sessions."""
    ways = list(PRACTICES) + [AUTO]
    summary, table = {}, {}
    for way in ways:
        r = [x for x in rows if x["way"] == way]
        table[way] = {x["code"]: x for x in r}
        d = np.array([table[way][c]["diff_uv"] for c in codes])
        s1 = np.array([table[way][c]["diff_session1_uv"] for c in codes])
        s2 = np.array([table[way][c]["diff_session2_uv"] for c in codes])
        s = heterogeneity(r)
        s.update(mean_d=float(np.mean([x["cohens_d"] for x in r])), mean_t=float(np.mean([x["t_value"] for x in r])),
                 share_ci_excluding_zero=float(np.mean([(x["ci_low_uv"] > 0) or (x["ci_high_uv"] < 0) for x in r])),
                 min_uv=float(d.min()), max_uv=float(d.max()),
                 session_r=float(np.corrcoef(s1, s2)[0, 1]))
        summary[way] = s
    for way in ways:                                             # the participants' effects against the automatic protocol's
        a = np.array([table[AUTO][c]["diff_uv"] for c in codes])
        d = np.array([table[way][c]["diff_uv"] for c in codes])
        summary[way]["r_with_automatic"] = float(np.corrcoef(a, d)[0, 1])
    return summary, table


def plot_effect_sizes(path_base, summary, table, codes, window):
    """Top: every participant's effect with its 95 % interval, one panel per way, the
    participants ordered by the automatic protocol's effect.  Bottom: the effect of session 1
    against session 2 for every participant."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ways = list(PRACTICES) + [AUTO]
    order = sorted(codes, key=lambda c: table[AUTO][c]["diff_uv"])
    fig, axes = plt.subplots(2, len(ways), figsize=(4.0 * len(ways), 10.4), gridspec_kw=dict(height_ratios=[2.1, 1.3]))
    lo = min(x["ci_low_uv"] for x in table[AUTO].values())
    hi = max(x["ci_high_uv"] for x in table[AUTO].values())
    allv = np.concatenate([[table[w][c][k] for w in ways for c in codes] for k in ("diff_session1_uv", "diff_session2_uv")])
    for col, way in enumerate(ways):
        ax = axes[0, col]
        for i, c in enumerate(order):
            x = table[way][c]
            colour = "#2457a6" if (x["ci_low_uv"] > 0 or x["ci_high_uv"] < 0) else "0.62"
            ax.plot([x["ci_low_uv"], x["ci_high_uv"]], [i, i], color=colour, lw=1.3)
            ax.plot(x["diff_uv"], i, "o", color=colour, ms=4.5)
        s = summary[way]
        ax.axvline(0, color="0.5", lw=0.6)
        ax.axvline(s["mean_uv"], color="#c8391b", lw=0.9, ls="--")
        ax.set_xlim(min(lo, -0.5), max(hi, 0.5))
        ax.set_ylim(-0.7, len(codes) - 0.3)
        ax.set_yticks(range(len(codes)))
        ax.set_yticklabels(order, fontsize=7.5)
        if col:
            ax.tick_params(labelleft=False)
        ax.set_title("%s\nmean %.2f µV, tau %.2f µV, Q p = %.3f" % (LABELS[way], s["mean_uv"], s["tau_uv"], s["q_p"]), fontsize=9.5)
        ax.set_xlabel("non-happy minus happy, %s (µV)" % window)
        ax = axes[1, col]
        ax.axhline(0, color="0.85", lw=0.6)
        ax.axvline(0, color="0.85", lw=0.6)
        s1 = [table[way][c]["diff_session1_uv"] for c in codes]
        s2 = [table[way][c]["diff_session2_uv"] for c in codes]
        ax.scatter(s1, s2, s=24, color="#2457a6", edgecolor="white", linewidth=0.5, zorder=3)
        lim = (allv.min() - 0.5, allv.max() + 0.5)
        ax.plot(lim, lim, color="0.4", lw=0.7, ls="--")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        ax.set_title("session 1 against session 2: r = %.2f" % s["session_r"], fontsize=9.5)
        ax.set_xlabel("effect of session 1 (µV)")
        if col == 0:
            ax.set_ylabel("effect of session 2 (µV)")
    fig.suptitle("Conditional effect of every participant (two sessions pooled), %s; blue: 95 %% interval excludes zero" % window,
                 fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=2.6)
    for ext in ("png", "pdf"):
        fig.savefig(str(path_base) + "." + ext, dpi=170, bbox_inches="tight")
    plt.close(fig)


def trial_table(codes, sessions, sets_dir, auto_dir, tmin, tmax, channel="Pz", auto_suffix="_auto"):
    """Every single trial of every way: the window mean at `channel` (µV), the condition, the
    participant, the session and the onset of the stimulus.  Returns {way: list of rows}."""
    table = {way: [] for way in list(PRACTICES) + [AUTO]}
    for code in codes:
        for way in table:
            for session in sessions:
                X, events, names, sfreq = load_way_file(way, code, session, sets_dir, auto_dir, auto_suffix)
                win = (times(sfreq) >= tmin) & (times(sfreq) <= tmax)
                j = names.index(channel)
                for cond in CONDITIONS:
                    epochs = trial_epochs(X, events[cond], sfreq)
                    assert len(epochs) == len(events[cond])
                    for s, value in zip(events[cond], epochs[:, j, :][:, win].mean(axis=1)):
                        table[way].append(dict(way=way, code=code, session=session, session_id="%s_%d" % (code, session),
                                               condition=int(cond == EFFECT[0]), condition_name=cond, onset_s=s / sfreq,
                                               y_uv=float(value)))
    return table


LMM_MODELS = {                         # the random effects of the three models, in order of complexity
    1: "random intercept for participant and for session within participant",
    2: "as 1, plus a random slope of condition for participant",
    3: "as 2, plus a random slope of condition for session (the maximal model)",
}


def fit_lmm(frame, model):
    """One mixed model of the trial values (y_uv ~ condition) with statsmodels.

    condition is 1 for non-happy and 0 for happy, so its coefficient is non-happy minus
    happy.  Estimated by restricted maximum likelihood.  Returns the result and whether it
    converged, after trying several optimisers."""
    from statsmodels.regression.mixed_linear_model import MixedLM

    vc = {"session": "0 + C(session_id)"}
    re = "1"                                               # the random intercept of the participant (given explicitly, see vc)
    if model >= 2:
        re = "~condition"
    if model >= 3:
        vc["session_slope"] = "0 + C(session_id):condition"
    fitted = MixedLM.from_formula("y_uv ~ condition", groups="code", re_formula=re, vc_formula=vc, data=frame)
    result, converged = None, False
    for method in ("powell", "bfgs", "lbfgs", "nm"):
        try:
            result = fitted.fit(reml=True, method=method)
        except Exception:                                    # an optimiser that fails outright
            continue
        if result.converged:
            converged = True
            break
    return result, converged



def lmm_results(table, ways):
    """Fit the three models for every way.  Returns {way: {model: dict}} with the fixed effect,
    the variance components (as standard deviations) and the diagnostics."""
    from scipy import stats

    out = {}
    for way in ways:
        out[way] = {}
        frame = _pandas_frame(table[way])
        key = frame["session_id"].astype(str) + "|" + frame["onset_s"].round(5).astype(str)
        order = np.argsort(key.to_numpy(), kind="stable")              # sessions in order, trials in order within a session
        sessions = frame["session_id"].to_numpy()[order]
        for model in (1, 2, 3):
            res, converged = fit_lmm(frame, model)
            vcomp = dict(zip(list(res.model.exog_vc.names), np.maximum(np.asarray(res.vcomp), 0.0)))
            cov = np.atleast_2d(np.asarray(res.cov_re))
            resid = np.asarray(res.resid)[order]
            lag1 = [np.corrcoef(r[:-1], r[1:])[0, 1] for s in np.unique(sessions) for r in [resid[sessions == s]] if len(r) > 2]
            est, se = float(res.params["condition"]), float(res.bse["condition"])
            out[way][model] = dict(
                converged=converged, estimate_uv=est, se_uv=se, ci_low_uv=est - 1.96 * se, ci_high_uv=est + 1.96 * se,
                z=float(est / se), p=float(2 * stats.norm.sf(abs(est / se))), loglik=float(res.llf),
                sd_residual_uv=float(np.sqrt(res.scale)), sd_participant_uv=float(np.sqrt(cov[0, 0])),
                sd_participant_slope_uv=float(np.sqrt(cov[1, 1])) if cov.shape[0] > 1 else 0.0,
                sd_session_uv=float(np.sqrt(vcomp.get("session", 0.0))),
                sd_session_slope_uv=float(np.sqrt(vcomp.get("session_slope", 0.0))),
                lag1_residual_r=float(np.nanmean(lag1)), residual_skew=float(stats.skew(resid)),
                residual_kurtosis=float(stats.kurtosis(resid)), n_trials=int(len(frame)),
            )
    return out


def _pandas_frame(rows):
    import pandas as pd

    return pd.DataFrame(rows)


def plot_lmm(path_base, results, model, labels, window):
    """Left: the fixed effect of condition with its 95 % interval for every way.  Right: the
    standard deviations of the random effects and of the residuals."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ways = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw=dict(width_ratios=[1, 1.45]))
    ax = axes[0]
    for i, way in enumerate(ways):
        r = results[way][model]
        ax.plot([r["ci_low_uv"], r["ci_high_uv"]], [i, i], color="#2457a6", lw=2)
        ax.plot(r["estimate_uv"], i, "o", color="#2457a6", ms=6)
        ax.text(r["ci_high_uv"] + 0.05, i, "%.2f ± %.2f  (z = %.1f)" % (r["estimate_uv"], r["se_uv"], r["z"]), va="center", fontsize=9)
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_yticks(range(len(ways)))
    ax.set_yticklabels([labels[w] for w in ways])
    ax.set_ylim(-0.6, len(ways) - 0.4)
    ax.set_title("Condition effect (non-happy minus happy), %s\nestimate with 95 %% interval" % window, fontsize=10)
    ax.set_xlabel("µV")
    ax = axes[1]
    keys = ("sd_participant_uv", "sd_participant_slope_uv", "sd_session_uv", "sd_session_slope_uv", "sd_residual_uv")
    names = ["participant\nintercept", "participant\ncondition slope", "session\nintercept", "session\ncondition slope", "residual\n(trial)"]
    x = np.arange(len(keys))
    width = 0.8 / len(ways)
    for k, way in enumerate(ways):
        ax.bar(x + (k - (len(ways) - 1) / 2) * width, [results[way][model][key] for key in keys], width, label=labels[way])
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("standard deviation (µV)")
    ax.set_title("Standard deviations of the random effects", fontsize=10)
    ax.legend(fontsize=8.5, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(str(path_base) + "." + ext, dpi=170, bbox_inches="tight")
    plt.close(fig)


def run_lmm(args, out):
    """Metric 3: the condition effect from a linear mixed model of the single trials."""
    from scipy import stats

    tmin, tmax = args.window
    ways = list(PRACTICES) + [AUTO]
    table = trial_table(args.codes, args.sessions, args.sets, args.auto, tmin, tmax, args.channel, args.suffix)
    results = lmm_results(table, ways)
    tag = "lmm_%d_%dms_%s" % (tmin, tmax, args.channel)
    converged_models = [m for m in (1, 2, 3) if all(results[w][m]["converged"] for w in ways)]
    model = max(converged_models) if converged_models else 1
    print("Linear mixed model of the single trials (%s, %d-%d ms): %d trials per way (participants x sessions); fitted by REML" % (
        args.channel, tmin, tmax, results[ways[0]][1]["n_trials"]))
    print("Model %d reported: %s%s" % (model, LMM_MODELS[model], "" if model == 3 else " (a more complex one did not converge for every way)"))
    print("%-20s | %-24s | %6s %9s | %9s | %8s | %7s %7s | %7s | %6s | %s" % (
        "way", "non-happy - happy µV", "SE", "z", "p", "resid sd", "partic", "slope", "session", "lag-1 r", "paired t over participants"))
    for way in ways:
        r = results[way][model]
        effects = []
        for code in sorted({x["code"] for x in table[way]}):
            y1 = [x["y_uv"] for x in table[way] if x["code"] == code and x["condition"] == 1]
            y0 = [x["y_uv"] for x in table[way] if x["code"] == code and x["condition"] == 0]
            effects.append(np.mean(y1) - np.mean(y0))
        effects = np.array(effects)
        t, p_t = stats.ttest_1samp(effects, 0)
        r.update(paired_t=float(t), paired_p=float(p_t), paired_mean_uv=float(effects.mean()))
        print("%-20s | %+.2f [%+.2f, %+.2f] | %6.3f %9.1f | %9.1e | %8.2f | %7.2f %7.2f | %7.2f | %6.3f | t(%d) = %.2f, p = %.1e" % (
            LABELS[way], r["estimate_uv"], r["ci_low_uv"], r["ci_high_uv"], r["se_uv"], r["z"], r["p"], r["sd_residual_uv"],
            r["sd_participant_uv"], r["sd_participant_slope_uv"], r["sd_session_uv"], r["lag1_residual_r"], len(effects) - 1, t, p_t))
    fields = ["estimate_uv", "se_uv", "ci_low_uv", "ci_high_uv", "z", "p", "sd_residual_uv", "sd_participant_uv", "sd_participant_slope_uv",
              "sd_session_uv", "sd_session_slope_uv", "lag1_residual_r", "residual_skew", "residual_kurtosis", "loglik", "converged", "n_trials"]
    with open(out / (tag + "_models.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["way", "model", "random_effects"] + fields)
        for way in ways:
            for m in (1, 2, 3):
                r = results[way][m]
                w.writerow([LABELS[way], m, LMM_MODELS[m]] + [r[k] if isinstance(r[k], (bool, int)) else "%.5g" % r[k] for k in fields])
    keys = ("se_uv", "ci_low_uv", "ci_high_uv", "z", "p", "paired_t", "paired_p", "sd_residual_uv", "sd_participant_uv",
            "sd_participant_slope_uv", "sd_session_uv", "sd_session_slope_uv", "lag1_residual_r", "residual_skew", "residual_kurtosis")
    with open(out / (tag + "_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["way", "model_reported", "random_effects", "estimate_nonhappy_minus_happy_uv", "estimate_happy_minus_nonhappy_uv"] + list(keys)
                   + ["tmin_ms", "tmax_ms", "channel"])
        for way in ways:
            r = results[way][model]
            w.writerow([LABELS[way], model, LMM_MODELS[model], "%.5g" % r["estimate_uv"], "%.5g" % -r["estimate_uv"]]
                       + ["%.5g" % r[k] for k in keys] + [tmin, tmax, args.channel])
    for m in (1, 2, 3):
        print("  model %d: estimate ± SE: %s | z: %s | residual sd: %s | converged for every way: %s" % (
            m, ", ".join("%.2f ± %.2f" % (results[w][m]["estimate_uv"], results[w][m]["se_uv"]) for w in ways),
            ", ".join("%.1f" % results[w][m]["z"] for w in ways), ", ".join("%.2f" % results[w][m]["sd_residual_uv"] for w in ways),
            all(results[w][m]["converged"] for w in ways)))
    plot_lmm(out / tag, results, model, {way: LABELS[way] for way in ways}, "%d–%d ms, %s" % (tmin, tmax, args.channel))
    print("written to", out / tag)
    return 0



def stability_rows(codes, sessions, sets_dir, auto_dir, tmin, tmax, channel="Pz", auto_suffix="_auto"):
    """Cross-trial stability of the ERP of every participant, way and condition.

    For every participant, way and condition the trials are split, within each session, into
    odd- and even-numbered ones (the sessions pooled); the ERP waveform over the window (µV,
    at `channel`) of one half is correlated with that of the other half across the time
    points.  Spearman-Brown (2r / (1 + r)) estimates the stability of the average of all
    trials.  The correlation between the ERPs of the two sessions is a second, independent
    stability measure.  Also recorded: the SD of the ERP over the window, the SD of the single
    trials, and their ratio (the signal-to-noise ratio of the average: variance of the ERP
    over time over the mean trial variance divided by the number of trials)."""
    rows = []
    for code in codes:
        for way in list(PRACTICES) + [AUTO]:
            acc = {cond: dict(sums=np.zeros((2, 0)), counts=[0, 0], sessions=[], squares=np.zeros(0), n=0) for cond in CONDITIONS}
            for session in sessions:
                X, events, names, sfreq = load_way_file(way, code, session, sets_dir, auto_dir, auto_suffix)
                win = (times(sfreq) >= tmin) & (times(sfreq) <= tmax)
                j = names.index(channel)
                for cond in CONDITIONS:
                    ep = trial_epochs(X, events[cond], sfreq)[:, j, :][:, win]          # trials x time points
                    a = acc[cond]
                    if a["sums"].shape[1] != ep.shape[1]:
                        a["sums"] = np.zeros((2, ep.shape[1]))
                        a["squares"] = np.zeros(ep.shape[1])
                    a["sums"][0] += ep[0::2].sum(axis=0)
                    a["sums"][1] += ep[1::2].sum(axis=0)
                    a["counts"][0] += len(ep[0::2])
                    a["counts"][1] += len(ep[1::2])
                    a["sessions"].append(ep.mean(axis=0))
                    a["squares"] += ((ep - ep.mean(axis=0)) ** 2).sum(axis=0)          # within the session
                    a["n"] += len(ep)
            for cond in CONDITIONS:
                a = acc[cond]
                odd, even = a["sums"][0] / a["counts"][0], a["sums"][1] / a["counts"][1]
                full = (a["sums"][0] + a["sums"][1]) / a["n"]
                r = float(np.corrcoef(odd, even)[0, 1])
                trial_var = a["squares"] / (a["n"] - len(sessions))
                rows.append(dict(code=code, way=way, way_label=LABELS[way], condition=cond, n_trials=a["n"],
                                 r_odd_even=r, spearman_brown=2 * r / (1 + r),
                                 r_session1_session2=float(np.corrcoef(a["sessions"][0], a["sessions"][-1])[0, 1]),
                                 erp_sd_uv=float(full.std()), trial_sd_uv=float(np.sqrt(trial_var.mean())),
                                 snr=float(full.var() / (trial_var / a["n"]).mean())))
    return rows


def stability_summary(rows, codes, n_draws=10000, seed=20261201):
    """Per way and condition: the median and mean stability over the participants, the share of
    participants above 0.8, and, against the automatic protocol, the mean difference of the
    per-participant stability with its 95 % interval when the participants are resampled."""
    rng = np.random.default_rng(seed)
    ways = list(PRACTICES) + [AUTO]
    out = {}
    for cond in CONDITIONS:
        r = {way: np.array([x["r_odd_even"] for c in codes for x in rows if x["way"] == way and x["condition"] == cond and x["code"] == c])
             for way in ways}
        assert all(len(v) == len(codes) for v in r.values())
        draws = rng.integers(0, len(codes), (n_draws, len(codes)))
        for way in ways:
            diff = r[AUTO] - r[way]
            boot = diff[draws].mean(axis=1)
            others = [x for x in rows if x["way"] == way and x["condition"] == cond]
            out[(way, cond)] = dict(
                n=len(codes), median_r=float(np.median(r[way])), mean_r=float(r[way].mean()), min_r=float(r[way].min()),
                max_r=float(r[way].max()), share_above_0_8=float(np.mean(r[way] >= 0.8)),
                mean_spearman_brown=float(np.mean([x["spearman_brown"] for x in others])),
                median_session_r=float(np.median([x["r_session1_session2"] for x in others])),
                median_snr=float(np.median([x["snr"] for x in others])),
                diff_mean=float(diff.mean()), diff_low=float(np.percentile(boot, 2.5)), diff_high=float(np.percentile(boot, 97.5)))
    return out


def plot_stability(path_base, rows, summary, codes, window):
    """The split-half stability of every participant, one panel per condition, the participants
    ordered by the automatic protocol's value; below, the session-to-session correlation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ways = list(PRACTICES) + [AUTO]
    colours = {way: c for way, c in zip(ways, ("#e08a8a", "#c05555", "#8b1a1a", "#2457a6"))}
    table = {(x["way"], x["condition"], x["code"]): x for x in rows}
    fig, axes = plt.subplots(2, len(CONDITIONS), figsize=(13, 8.4), sharex="col", sharey="row")
    for col, cond in enumerate(CONDITIONS):
        order = sorted(codes, key=lambda c: table[(AUTO, cond, c)]["r_odd_even"])
        for row, key in enumerate(("r_odd_even", "r_session1_session2")):
            ax = axes[row, col]
            for k, way in enumerate(ways):
                values = [table[(way, cond, c)][key] for c in order]
                ax.plot(np.arange(len(codes)) + (k - 1.5) * 0.17, values, "o", ms=5, color=colours[way], label=LABELS[way])
            ax.axhline(0, color="0.6", lw=0.6)
            ax.axhline(0.8, color="0.75", lw=0.6, ls="--")
            ax.set_xticks(range(len(codes)))
            ax.set_xticklabels(order, fontsize=7.5, rotation=90)
            ax.set_xlim(-0.7, len(codes) - 0.3)
            medians = ", ".join("%s %.2f" % (LABELS[w].replace("researcher ", "R").replace("automatic protocol", "auto"), summary[(w, cond)]["median_r" if key == "r_odd_even" else "median_session_r"]) for w in ways)
            ax.set_title("%s faces: %s\nmedian: %s" % (cond, "odd against even trials" if key == "r_odd_even" else "session 1 against session 2", medians), fontsize=9.5)
            if col == 0:
                ax.set_ylabel("correlation over the window")
    axes[0, 0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Cross-trial stability of the ERP of every participant, %s" % window, fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(str(path_base) + "." + ext, dpi=170, bbox_inches="tight")
    plt.close(fig)


def run_stability(args, out):
    """Metric 4: the cross-trial stability of the ERP of every participant and condition."""
    tmin, tmax = args.window
    ways = list(PRACTICES) + [AUTO]
    rows = stability_rows(args.codes, args.sessions, args.sets, args.auto, tmin, tmax, args.channel, args.suffix)
    codes = sorted({x["code"] for x in rows})
    summary = stability_summary(rows, codes)
    tag = "stability_%d_%dms_%s" % (tmin, tmax, args.channel)
    with open(out / (tag + "_participants.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Cross-trial stability of the ERP (split half, odd against even trials, sessions pooled): %s, %d-%d ms, %d participants" % (
        args.channel, tmin, tmax, len(codes)))
    print("%-9s %-20s | %6s %6s %6s %6s | %5s | %5s | %6s | %6s | %s" % (
        "cond", "way", "median", "mean", "min", "max", "S-B", "r>=.8", "sess r", "SNR", "automatic minus it: mean [95 %]"))
    for cond in CONDITIONS:
        for way in ways:
            s = summary[(way, cond)]
            extra = "" if way == AUTO else "%+.3f [%+.3f, %+.3f]" % (s["diff_mean"], s["diff_low"], s["diff_high"])
            print("%-9s %-20s | %6.2f %6.2f %6.2f %6.2f | %5.2f | %4.0f%% | %6.2f | %6.1f | %s" % (
                cond, LABELS[way], s["median_r"], s["mean_r"], s["min_r"], s["max_r"], s["mean_spearman_brown"], 100 * s["share_above_0_8"],
                s["median_session_r"], s["median_snr"], extra))
    with open(out / (tag + "_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "way", "n_participants", "median_r_odd_even", "mean_r_odd_even", "min_r", "max_r", "mean_spearman_brown",
                    "share_r_above_0_8", "median_session_r", "median_snr", "r_automatic_minus_r", "diff_low_95", "diff_high_95",
                    "tmin_ms", "tmax_ms", "channel"])
        for cond in CONDITIONS:
            for way in ways:
                s = summary[(way, cond)]
                w.writerow([cond, LABELS[way], s["n"]] + ["%.4f" % s[k] for k in (
                    "median_r", "mean_r", "min_r", "max_r", "mean_spearman_brown", "share_above_0_8", "median_session_r", "median_snr",
                    "diff_mean", "diff_low", "diff_high")] + [tmin, tmax, args.channel])
    plot_stability(out / tag, rows, summary, codes, "%d–%d ms, %s" % (tmin, tmax, args.channel))
    print("written to", out / tag)
    return 0



GFP_BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 40))        # Hz, for the band-limited GFP
BAND_KEYS = tuple("gfp_sd_%d_%d_hz" % band for band in GFP_BANDS)


def _gfp(ep):
    """Global field power of (trials x electrodes x time) or (electrodes x time): trials x time
    or time; the root mean square over the electrodes after the mean over them is removed."""
    return np.sqrt(((ep - ep.mean(axis=-2, keepdims=True)) ** 2).mean(axis=-2))


def variability_rows(codes, sessions, sets_dir, auto_dir, tmin, tmax, auto_suffix="_auto"):
    """Cross-trial variability of every participant, way and condition, from the global field
    power (GFP) of every trial.

    GFP(t) is the root mean square over the electrodes of the average-referenced data at time
    t (the scalp field's strength, independent of its polarity).  Per participant, way and
    condition the trials of the sessions are pooled (variances within sessions, weighted by
    their degrees of freedom) and, over the window, are averaged:
    gfp_trial_sd   the SD across trials of the single-trial GFP (the variability asked for);
    gfp_mean       the mean over trials of the single-trial GFP;
    gfp_cv         gfp_trial_sd over gfp_mean (the variability relative to the field's size);
    trial_sd_rms   the root mean square over electrodes of the SD across trials of every
                   electrode (the single-trial noise, before any cancellation between
                   electrodes);
    gfp_erp        the GFP of the average waveform (the evoked response);
    snr            gfp_erp over trial_sd_rms (the evoked response against the single-trial
                   noise, per trial);
    gfp_sd_a_b_hz  the SD across trials of the GFP of the trials band-passed in a-b Hz
                   (fourth-order Butterworth, zero phase, applied to the whole epoch before
                   the window is cut out)."""
    from scipy import signal

    rows = []
    for code in codes:
        for way in list(PRACTICES) + [AUTO]:
            acc = {}
            for session in sessions:
                X, events, names, sfreq = load_way_file(way, code, session, sets_dir, auto_dir, auto_suffix)
                win = (times(sfreq) >= tmin) & (times(sfreq) <= tmax)
                X = X - X.mean(axis=0, keepdims=True)                   # the average reference, for the GFP
                filters = [signal.butter(4, [a / (sfreq / 2), b / (sfreq / 2)], btype="band", output="sos") for a, b in GFP_BANDS]
                for cond in CONDITIONS:
                    ep = trial_epochs(X, events[cond], sfreq)                  # trials x electrodes x time, the whole epoch
                    a = acc.setdefault(cond, dict(bands=[dict(sum=0, sumsq=0) for _ in filters], n=0, df=0))
                    n_t = int(win.sum())
                    if np.ndim(a.get("sum_g", 0)) == 0:
                        a.update(sum_g=np.zeros(n_t), sumsq_g=np.zeros(n_t), sum_ep=np.zeros((ep.shape[1], n_t)), sumsq_ep=np.zeros((ep.shape[1], n_t)))
                        for b in a["bands"]:
                            b.update(sum=np.zeros(n_t), sumsq=np.zeros(n_t))
                    gfp = _gfp(ep)[:, win]
                    epw = ep[:, :, win]
                    a["sum_g"] += gfp.sum(axis=0)
                    a["sumsq_g"] += (gfp ** 2).sum(axis=0)
                    a["sum_ep"] += epw.sum(axis=0)
                    a["sumsq_ep"] += (epw ** 2).sum(axis=0)
                    for b, sos in zip(a["bands"], filters):
                        g = _gfp(signal.sosfiltfilt(sos, ep, axis=2))[:, win]
                        b["sum"] += g.sum(axis=0)
                        b["sumsq"] += (g ** 2).sum(axis=0)
                    a["n"] += len(ep)
                    a["df"] += len(ep) - 1
            for cond, a in acc.items():
                n = a["n"]
                var_g = (a["sumsq_g"] - a["sum_g"] ** 2 / n) / a["df"]
                var_ep = (a["sumsq_ep"] - a["sum_ep"] ** 2 / n) / a["df"]               # electrodes x time
                erp = a["sum_ep"] / n
                trial_sd, gfp_mean = np.sqrt(np.maximum(var_g, 0)), a["sum_g"] / n
                trial_sd_rms, gfp_erp = np.sqrt(var_ep.mean(axis=0)), _gfp(erp)
                row = dict(code=code, way=way, way_label=LABELS[way], condition=cond, n_trials=n, n_time_points=len(trial_sd),
                           gfp_trial_sd_uv=float(trial_sd.mean()), gfp_mean_uv=float(gfp_mean.mean()),
                           gfp_cv=float(trial_sd.mean() / gfp_mean.mean()), trial_sd_rms_uv=float(trial_sd_rms.mean()),
                           gfp_erp_uv=float(gfp_erp.mean()), snr=float(gfp_erp.mean() / trial_sd_rms.mean()))
                for key, b in zip(BAND_KEYS, a["bands"]):
                    row[key] = float(np.sqrt(np.maximum((b["sumsq"] - b["sum"] ** 2 / n) / a["df"], 0)).mean())
                rows.append(row)
    return rows


VARIABILITY_MEASURES = ("gfp_trial_sd_uv", "gfp_cv", "gfp_mean_uv", "trial_sd_rms_uv", "gfp_erp_uv", "snr")
MEASURE_LABELS = dict(gfp_trial_sd_uv="SD across trials of the GFP (µV)", gfp_cv="that SD over the mean GFP",
                      gfp_mean_uv="mean GFP of single trials (µV)", trial_sd_rms_uv="RMS over electrodes of the trial SD (µV)",
                      gfp_erp_uv="GFP of the average waveform (µV)", snr="GFP of the average over the trial SD")
MEASURE_LABELS.update({key: "SD across trials of the GFP, %d–%d Hz (µV)" % band for key, band in zip(BAND_KEYS, GFP_BANDS)})


def variability_summary(rows, codes, measures, n_draws=10000, seed=20261201):
    """Per way, condition and measure: the mean and median over the participants, and against
    the automatic protocol the ratio of the means with its 95 % interval when the participants
    are resampled."""
    rng = np.random.default_rng(seed)
    ways = list(PRACTICES) + [AUTO]
    out = {}
    for cond in CONDITIONS:
        values = {way: {m: np.array([x[m] for c in codes for x in rows if x["way"] == way and x["condition"] == cond and x["code"] == c])
                        for m in measures} for way in ways}
        assert all(len(v) == len(codes) for w in values for v in values[w].values())
        draws = rng.integers(0, len(codes), (n_draws, len(codes)))
        for way in ways:
            s = dict(n=len(codes))
            for m in measures:
                v = values[way][m]
                boot = values[AUTO][m][draws].mean(axis=1) / v[draws].mean(axis=1)
                s[m] = dict(mean=float(v.mean()), median=float(np.median(v)), ratio_to_automatic=float(values[AUTO][m].mean() / v.mean()),
                            ratio_low=float(np.percentile(boot, 2.5)), ratio_high=float(np.percentile(boot, 97.5)))
                if way == AUTO:                                # also against the mean of the three researchers
                    ref = np.mean([values[w][m][draws].mean(axis=1) for w in PRACTICES], axis=0)
                    s[m].update(over_researchers=float(v.mean() / np.mean([values[w][m].mean() for w in PRACTICES])),
                                over_researchers_low=float(np.percentile(v[draws].mean(axis=1) / ref, 2.5)),
                                over_researchers_high=float(np.percentile(v[draws].mean(axis=1) / ref, 97.5)))
            out[(way, cond)] = s
    return out


def _print_summary(summary, ways, measures):
    for m in measures:
        print(MEASURE_LABELS[m] + ":")
        print("  %-9s %-20s | %7s %7s | %s" % ("cond", "way", "mean", "median", "automatic over it: ratio of means [95 %]"))
        for cond in CONDITIONS:
            for way in ways:
                s = summary[(way, cond)][m]
                extra = "" if way == AUTO else "%.3f [%.3f, %.3f]" % (s["ratio_to_automatic"], s["ratio_low"], s["ratio_high"])
                print("  %-9s %-20s | %7.3f %7.3f | %s" % (cond, LABELS[way], s["mean"], s["median"], extra))


def plot_variability(path_base, rows, summary, codes, window):
    """Every participant's value, the ways side by side, for the SD across trials of the GFP,
    its size relative to the mean GFP, and the evoked response against the trial noise."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ways = list(PRACTICES) + [AUTO]
    measures = ("gfp_trial_sd_uv", "gfp_cv", "snr")
    table = {(x["way"], x["condition"], x["code"]): x for x in rows}
    fig, axes = plt.subplots(len(CONDITIONS), len(measures), figsize=(15, 9), sharex="col")
    for row, cond in enumerate(CONDITIONS):
        for col, m in enumerate(measures):
            ax = axes[row, col]
            for c in codes:
                ax.plot(range(len(ways)), [table[(w, cond, c)][m] for w in ways], "-", color="0.75", lw=0.6, zorder=1)
            for k, (way, colour) in enumerate(zip(ways, ("#e08a8a", "#c05555", "#8b1a1a", "#2457a6"))):
                v = np.array([table[(way, cond, c)][m] for c in codes])
                ax.plot(np.full(len(codes), k) + np.linspace(-0.15, 0.15, len(codes)), v, "o", ms=4, color=colour, zorder=2)
                ax.plot([k - 0.28, k + 0.28], [v.mean()] * 2, "_", color="black", ms=16, mew=2.2, zorder=3)
            ax.set_xticks(range(len(ways)))
            ax.set_xticklabels(["R1", "R2", "R3", "automatic"], fontsize=9)
            ax.set_xlim(-0.5, len(ways) - 0.5)
            ax.set_title("%s: %s\nmeans: %s" % (cond, MEASURE_LABELS[m], ", ".join(
                "%.2f" % summary[(w, cond)][m]["mean"] for w in ways)), fontsize=9.5)
            if col == 0:
                ax.set_ylabel(cond + " faces")
    fig.suptitle("Cross-trial variability of the global field power, every participant (grey: one participant), %s; "
                 "the black bars are the means" % window, fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    for ext in ("png", "pdf"):
        fig.savefig(str(path_base) + "." + ext, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_bands(path_base, rows, summary, codes, window):
    """The SD across trials of the band-limited GFP: the mean over the participants for every
    way and band, and the automatic protocol as a fraction of the researchers' mean."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ways = list(PRACTICES) + [AUTO]
    fig, axes = plt.subplots(2, len(CONDITIONS), figsize=(13.5, 8.6), sharex="col", gridspec_kw=dict(height_ratios=[1.25, 1]))
    x = np.arange(len(GFP_BANDS))
    width = 0.8 / len(ways)
    for col, cond in enumerate(CONDITIONS):
        ax = axes[0, col]
        for k, (way, colour) in enumerate(zip(ways, ("#e08a8a", "#c05555", "#8b1a1a", "#2457a6"))):
            ax.bar(x + (k - 1.5) * width, [summary[(way, cond)][m]["mean"] for m in BAND_KEYS], width, color=colour, label=LABELS[way])
        ax.set_xticks(x)
        ax.set_xticklabels(["%d–%d Hz" % band for band in GFP_BANDS])
        ax.set_ylabel("SD across trials of the GFP (µV)\nmean over the participants")
        ax.set_title("%s faces, %s" % (cond, window), fontsize=10)
        ax.legend(fontsize=8.5, frameon=False)
        ax = axes[1, col]
        researchers = np.mean([[summary[(w, cond)][m]["mean"] for m in BAND_KEYS] for w in PRACTICES], axis=0)
        for k, (way, colour) in enumerate(zip(ways, ("#e08a8a", "#c05555", "#8b1a1a", "#2457a6"))):
            means = np.array([summary[(way, cond)][m]["mean"] for m in BAND_KEYS]) / researchers
            low = np.array([summary[(way, cond)][m]["over_researchers_low"] for m in BAND_KEYS]) if way == AUTO else means
            high = np.array([summary[(way, cond)][m]["over_researchers_high"] for m in BAND_KEYS]) if way == AUTO else means
            ax.bar(x + (k - 1.5) * width, means, width, color=colour)
            if way == AUTO:
                ax.errorbar(x + 1.5 * width, means, yerr=[means - low, high - means], fmt="none", ecolor="black", lw=1, capsize=3)
        ax.axhline(1.0, color="0.3", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(["%d–%d Hz" % band for band in GFP_BANDS])
        ax.set_ylim(0, 1.3)
        ax.set_ylabel("as a fraction of the researchers'\nmean (bars: 95 % interval)")
        ax.set_title("%s faces: each way against the mean of the three researchers" % cond, fontsize=10)
    fig.suptitle("Cross-trial variability of the global field power by frequency band", fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(str(path_base) + "." + ext, dpi=160, bbox_inches="tight")
    plt.close(fig)


def power_by_band(codes, sessions, sets_dir, auto_dir, auto_suffix="_auto"):
    """Power spectrum of the cleaned continuous data of every way (average reference), summed
    over frequency bands and regions, to show where the ways differ in power: the mean over
    the recordings of the Welch spectrum of every electrode.  Returns (frequencies, bands,
    regions, power, spectra) with power[way] an array (regions + 1, bands) and spectra[way]
    the summed spectra (electrodes x frequencies)."""
    from scipy import signal

    ways = list(PRACTICES) + [AUTO]
    regions = dict(frontal=["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"], temporal=["T7", "T8", "FT9", "FT10", "TP9", "TP10"],
                   central=["C3", "Cz", "C4", "CP5", "CP1", "CP2", "CP6"], parietal=["P3", "Pz", "P4", "P7", "P8"], occipital=["O1", "Oz", "O2"])
    bands = [(1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 40), (1, 40)]
    total = {}
    for code in codes:
        for way in ways:
            for session in sessions:
                X, events, names, sfreq = load_way_file(way, code, session, sets_dir, auto_dir, auto_suffix)
                f, p = signal.welch(X, fs=sfreq, nperseg=int(2 * sfreq), axis=1)            # electrodes x frequencies
                total[way] = total.get(way, 0) + p / (len(codes) * len(sessions))
    rows = list(regions) + ["all"]
    power = {}
    for way in ways:
        power[way] = np.array([[total[way][[names.index(c) for c in (regions[r] if r in regions else names)]][:, (f >= a) & (f < b)].sum(axis=1).mean()
                                for a, b in bands] for r in rows])
    return f, bands, rows, power, total


def plot_power(path_base, f, bands, rows, power, spectra, labels):
    """Left: the spectrum over all electrodes for every way.  Right: the automatic protocol's
    power as a fraction of each researcher's, by region and band."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ways = list(PRACTICES) + [AUTO]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1, 1.3]))
    ax = axes[0]
    for way, colour in zip(ways, ("#e08a8a", "#c05555", "#8b1a1a", "#2457a6")):
        ax.semilogy(f, spectra[way].mean(axis=0), color=colour, lw=1.4 if way == AUTO else 1.0, label=labels[way])
    ax.set_xlim(1, 45)
    ax.set_xlabel("Hz")
    ax.set_ylabel("µV²/Hz, mean over electrodes and recordings")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(fontsize=9, frameon=False)
    ax.set_title("Power spectrum of the cleaned data", fontsize=10)
    ax = axes[1]
    n_bands = len(bands)
    x = np.arange(len(rows))
    width = 0.8 / n_bands
    for k, (a, b) in enumerate(bands):
        ratio = [power[AUTO][r, k] / np.mean([power[w][r, k] for w in PRACTICES]) for r in range(len(rows))]
        ax.bar(x + (k - (n_bands - 1) / 2) * width, ratio, width, label="%d–%d Hz" % (a, b))
    ax.axhline(1.0, color="0.4", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(rows)
    ax.set_ylim(0.3, 1.12)
    ax.set_ylabel("automatic protocol / mean of the researchers")
    ax.set_title("Power of the automatic protocol as a fraction of the researchers'", fontsize=10)
    ax.legend(fontsize=8, ncol=2, frameon=False, loc="lower left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(str(path_base) + "." + ext, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_variability(args, out):
    """Metric 5: the cross-trial variability of the global field power, per condition, with the
    power spectrum of the cleaned data that explains it."""
    tmin, tmax = args.window
    ways = list(PRACTICES) + [AUTO]
    measures = VARIABILITY_MEASURES + BAND_KEYS
    rows = variability_rows(args.codes, args.sessions, args.sets, args.auto, tmin, tmax, args.suffix)
    codes = sorted({x["code"] for x in rows})
    summary = variability_summary(rows, codes, measures)
    tag = "variability_%d_%dms" % (tmin, tmax)
    with open(out / (tag + "_participants.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Cross-trial variability of the global field power (32 electrodes, average reference), %d-%d ms, %d participants, "
          "sessions pooled within conditions" % (tmin, tmax, len(codes)))
    _print_summary(summary, ways, measures)
    with open(out / (tag + "_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = ("mean", "median", "ratio_to_automatic", "ratio_low", "ratio_high", "over_researchers", "over_researchers_low", "over_researchers_high")
        w.writerow(["condition", "way", "n_participants"] + ["%s_%s" % (m, k) for m in measures for k in keys] + ["tmin_ms", "tmax_ms"])
        for cond in CONDITIONS:
            for way in ways:                                 # the last three columns exist for the automatic protocol only
                s = summary[(way, cond)]
                w.writerow([cond, LABELS[way], s["n"]] + ["%.5g" % s[m][k] if k in s[m] else "" for m in measures for k in keys] + [tmin, tmax])
    plot_variability(out / tag, rows, summary, codes, "%d–%d ms" % (tmin, tmax))
    plot_bands(str(out / tag) + "_bands", rows, summary, codes, "%d–%d ms" % (tmin, tmax))
    f, bands, regions, power, spectra = power_by_band(args.codes, args.sessions, args.sets, args.auto, args.suffix)
    with open(out / (tag + "_spectrum.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["region", "band_hz"] + [LABELS[x] + " power uv2" for x in ways] + ["automatic_over_researchers_mean"])
        for r, region in enumerate(regions):
            for k, (a, b) in enumerate(bands):
                wr.writerow([region, "%d-%d" % (a, b)] + ["%.4f" % power[x][r, k] for x in ways]
                            + ["%.3f" % (power[AUTO][r, k] / np.mean([power[x][r, k] for x in PRACTICES]))])
    plot_power(str(out / tag) + "_spectrum", f, bands, regions, power, spectra, {x: LABELS[x] for x in ways})
    print("written to", out / tag)
    return 0



def run_split_half(args, out):
    tmin, tmax = args.window
    rows, _ = split_half_effects(args.codes, args.sessions, args.sets, args.auto, tmin, tmax, args.channel, args.suffix, args.parity)
    tag = "split_half_%s_%d_%dms_%s" % ({"within condition": "within", "all stimuli": "allstim", "flipped": "flipped"}[args.parity], tmin, tmax, args.channel)
    with open(out / (tag + "_effects.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ways = list(PRACTICES) + [AUTO]
    codes = sorted({r["code"] for r in rows})
    effects = {way: (np.array([r["effect_uv"] for r in rows if r["way"] == way and r["half"] == "odd"]),
                     np.array([r["effect_uv"] for r in rows if r["way"] == way and r["half"] == "even"])) for way in ways}
    for way in ways:                                   # the same order of participants in every array
        assert len(effects[way][0]) == len(codes)
    stats = {way: reliability(effects[way][1], effects[way][0]) for way in ways}
    boot = paired_bootstrap(effects, ways)
    print("Split-half reliability of the conditional effect (non-happy minus happy): %s, %d-%d ms, %d participants, "
          "two sessions combined, trials numbered %s" % (args.channel, tmin, tmax, len(codes), args.parity))
    print("%-20s | %6s %-16s | %6s | %8s %8s | %s" % ("way", "r", "95% interval", "S-B", "mean µV", "sd µV", "automatic minus it: 95% interval, p"))
    for way in ways:
        s, b = stats[way], boot.get(way)
        mean_effect = 0.5 * (effects[way][0] + effects[way][1])
        extra = "%+.2f [%+.2f, %+.2f], p = %.2f" % (stats[AUTO]["r"] - s["r"], b["diff_low"], b["diff_high"], b["p"]) if b else ""
        print("%-20s | %6.2f [%.2f, %.2f]   | %6.2f | %8.2f %8.2f | %s" % (
            LABELS[way], s["r"], s["r_low"], s["r_high"], s["spearman_brown"], mean_effect.mean(), mean_effect.std(ddof=1), extra))
    with open(out / (tag + "_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["way", "n_participants", "r", "r_low_95", "r_high_95", "spearman_brown", "mean_effect_uv", "sd_effect_uv",
                    "r_automatic_minus_r", "diff_low_95", "diff_high_95", "p_boot", "parity", "tmin_ms", "tmax_ms", "channel"])
        for way in ways:
            s, b = stats[way], boot.get(way, {})
            mean_effect = 0.5 * (effects[way][0] + effects[way][1])
            w.writerow([LABELS[way], s["n"], "%.4f" % s["r"], "%.4f" % s["r_low"], "%.4f" % s["r_high"], "%.4f" % s["spearman_brown"],
                        "%.4f" % mean_effect.mean(), "%.4f" % mean_effect.std(ddof=1), "%.4f" % (stats[AUTO]["r"] - s["r"]),
                        "%.4f" % b["diff_low"] if b else "", "%.4f" % b["diff_high"] if b else "", "%.4f" % b["p"] if b else "",
                        args.parity, tmin, tmax, args.channel])
    plot(out / tag, {way: effects[way] for way in ways}, {way: LABELS[way] for way in ways}, stats, "%d–%d ms, %s" % (tmin, tmax, args.channel))
    print("written to", out / tag)
    return 0


def run_effect_sizes(args, out):
    """Metric 2: the effect size of every participant, and whether the participants differ."""
    tmin, tmax = args.window
    rows, _ = participant_effects(args.codes, args.sessions, args.sets, args.auto, tmin, tmax, args.channel, args.suffix)
    tag = "effect_sizes_%d_%dms_%s" % (tmin, tmax, args.channel)
    with open(out / (tag + "_participants.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    codes = sorted({r["code"] for r in rows})
    summary, table = effect_size_summary(rows, codes)
    ways = list(PRACTICES) + [AUTO]
    print("Effect size of every participant (non-happy minus happy, two sessions pooled): %s, %d-%d ms, %d participants" % (
        args.channel, tmin, tmax, len(codes)))
    print("%-20s | %7s %6s | %6s %6s | %5s | %6s | %8s %6s | %5s | %s" % (
        "way", "mean µV", "sd", "d", "t", "CI≠0", "tau", "Q(df %d)" % (len(codes) - 1), "p", "I²", "session r"))
    for way in ways:
        s = summary[way]
        print("%-20s | %7.2f %6.2f | %6.2f %6.2f | %4.0f%% | %6.2f | %8.1f %6.3f | %4.0f%% | %.2f" % (
            LABELS[way], s["mean_uv"], s["sd_uv"], s["mean_d"], s["mean_t"], 100 * s["share_ci_excluding_zero"], s["tau_uv"], s["q"],
            s["q_p"], 100 * s["i2"], s["session_r"]))
    with open(out / (tag + "_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["way", "n_participants", "mean_effect_uv", "sd_effect_uv", "min_uv", "max_uv", "mean_cohens_d", "mean_t",
                    "share_ci_excluding_zero", "heterogeneity_q", "q_df", "q_p", "i2", "tau_uv", "mean_sampling_se_uv",
                    "session_r", "r_with_automatic", "tmin_ms", "tmax_ms", "channel"])
        keys = ("mean_uv", "sd_uv", "min_uv", "max_uv", "mean_d", "mean_t", "share_ci_excluding_zero", "q")
        for way in ways:
            s = summary[way]
            w.writerow([LABELS[way], s["k"]] + ["%.4f" % s[k] for k in keys] + [s["k"] - 1]
                        + ["%.4f" % s[k] for k in ("q_p", "i2", "tau_uv", "mean_se_uv", "session_r", "r_with_automatic")]
                        + [tmin, tmax, args.channel])
    ordered = sorted(codes, key=lambda c: table[AUTO][c]["diff_uv"])
    print("participants ordered by the automatic protocol's effect (µV [95 % interval], Cohen's d, t | the researchers' effects):")
    for c in ordered:
        x = table[AUTO][c]
        print("  %s  %+.2f [%+.2f, %+.2f]  d = %+.2f  t = %+.1f   | %s" % (
            c, x["diff_uv"], x["ci_low_uv"], x["ci_high_uv"], x["cohens_d"], x["t_value"],
            ", ".join("%+.2f" % table[w][c]["diff_uv"] for w in PRACTICES)))
    plot_effect_sizes(out / tag, summary, table, codes, "%d–%d ms, %s" % (tmin, tmax, args.channel))
    print("written to", out / tag)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="autoprotocol.metrics", description="Metrics that compare ways of preprocessing")
    parser.add_argument("--sets", required=True, help="folder with the three practices (lsk, lyz, oyg)")
    parser.add_argument("--auto", default="auto_cleaned", help="folder with the files of the automatic protocol")
    parser.add_argument("--out", default="figures_auto/metrics")
    parser.add_argument("--codes", nargs="*", default=CODES)
    parser.add_argument("--sessions", nargs="*", type=int, default=[1, 2])
    parser.add_argument("--suffix", default="_auto")
    parser.add_argument("--window", nargs=2, type=float, default=[400.0, 600.0], metavar=("FROM_MS", "TO_MS"))
    parser.add_argument("--channel", default="Pz")
    parser.add_argument("--metric", nargs="+", choices=["split-half", "effect-sizes", "lmm", "stability", "variability"], default=["split-half"],
                        help="split-half: the reliability of the effect across the participants (entry 50); "
                             "effect-sizes: the effect size of every participant and whether the participants differ (entry 51); "
                             "lmm: the condition effect from a linear mixed model of the single trials (entry 52); "
                             "stability: the cross-trial stability of each condition's ERP within every participant (entry 53); "
                             "variability: the cross-trial variability of the global field power, per condition (entry 54)")
    parser.add_argument("--parity", choices=["within condition", "all stimuli", "flipped"], default="within condition",
                        help="split-half only: how trials are numbered")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for metric in args.metric:
        {"split-half": run_split_half, "effect-sizes": run_effect_sizes, "lmm": run_lmm, "stability": run_stability, "variability": run_variability}[metric](args, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
