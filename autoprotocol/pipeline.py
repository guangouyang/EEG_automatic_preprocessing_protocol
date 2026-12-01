"""The automatic protocol, one recording after another.

1. notch and band-pass                        io.step1_filter
2. problematic electrodes, interpolated       electrodes.detect
   average reference
3. first transient removal, ocular artifacts
   protected                                  transients.transient_step
4. ICA, ocular components removed             ica.run
5. second transient removal                   transients.transient_step
6. EEGLAB file                                io.save_eeglab

The average reference is applied after step 2 and before step 3, and not at
step 4 as in the list of the previous protocol.  The reason is the recording
reference: with it, most electrodes carry nearly the same large signal, and the
energy of the scalp, the correlation between electrodes and the ocular
topographies do not mean what they should.  The previous protocol says that the
average reference is to be applied after the bad electrodes have been handled,
which is what is done here.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from . import ica as ica_mod
from .electrodes import detect
from .io import load_raw, save_eeglab, step1_filter
from .transients import ocular_basis, segment_energy, transient_step

STEP_FIELDS = {  # what the tables show of a transient step
    "threshold_over_median": lambda r: r["threshold"]["multiple_of_median"],
    "gamma_shape": lambda r: r["threshold"].get("gamma_shape"),
    "segments_flagged": lambda r: r["segments_flagged"],
    "segments_focal_only": lambda r: r["segments_focal_only"],
    "seconds_flagged": lambda r: r["seconds_flagged"],
    "clusters": lambda r: r["clusters_repaired"],
    "pcs_removed": lambda r: sum(c["pcs_removed"] for c in r["clusters"]),
    "pcs_max": lambda r: max([c["pcs_removed"] for c in r["clusters"]], default=0),
    "clusters_at_pc_limit": lambda r: r["clusters_at_pc_limit"],
    "flagged_still_above": lambda r: r["segments_flagged_still_above"],
    "highest_after_over_median": lambda r: r["highest_after_over_median"],
}


def _jsonable(x):
    """A dict that json can write: numpy scalars and arrays become Python ones."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def preprocess(vhdr, s, cache_dir=None, set_path=None, qc_dir=None, figures=True):
    """All steps on one recording.

    vhdr: the BrainVision header. set_path: where the EEGLAB file is written
    (None: not written). qc_dir: where the record, the ICA report and the
    overview figure of this recording are written (None: nothing written).
    Returns the record of the recording, with the record of every step.
    """
    import mne
    from threadpoolctl import threadpool_limits

    mne.set_log_level("ERROR")
    threadpool_limits(limits=1)                             # the ICA is fastest with one BLAS thread per worker
    vhdr = Path(vhdr)
    name = vhdr.stem
    t0 = time.time()
    raw, line_freq = step1_filter(load_raw(vhdr, cache_dir), s)
    names, sfreq = raw.ch_names, raw.info["sfreq"]
    pos = np.stack([c["loc"][:3] for c in raw.info["chs"]])
    X0 = raw.get_data() * 1e6
    t1 = time.time()

    # step 2
    bad, table, feats = detect(X0, sfreq, pos, names, s)
    raw.info["bads"] = list(bad)
    raw.interpolate_bads(reset_bads=True, mode="accurate", method="spline", verbose=False)
    t2 = time.time()
    # average reference
    raw.set_eeg_reference("average", projection=False, verbose=False)
    X1 = raw.get_data() * 1e6

    # step 3
    G = ocular_basis(X1, s.ocular_channels, names)
    X2, rec3 = transient_step(X1, sfreq, s, ocular=G)
    t3 = time.time()

    # step 4
    X3, rec4, ica, mats = ica_mod.run(X2, sfreq, raw.info, s, ocular_events=rec3["ocular_events"], ocular=G)
    t4 = time.time()

    # step 5
    X4, rec5 = transient_step(X3, sfreq, s)
    t5 = time.time()

    # step 6
    n = int(round(sfreq * s.seg_s))
    for rec in (rec3, rec5):
        rec["focal_electrode_names"] = [names[c] for _, c in rec["focal_electrodes"]]
        rec["clusters_at_pc_limit"] = int(sum(c["pcs_removed"] >= s.max_pcs for c in rec["clusters"]))
        rec["seconds_at_pc_limit"] = float(sum(c["n_segments"] for c in rec["clusters"] if c["pcs_removed"] >= s.max_pcs) * s.seg_s)
    E = dict(after_step2=segment_energy(X1, n), after_step3=segment_energy(X2, n), after_step5=segment_energy(X4, n))
    record = dict(
        recording=name, source=str(vhdr), samples=int(X4.shape[1]), seconds=float(X4.shape[1] / sfreq), sfreq=float(sfreq),
        line_freq_notched=line_freq, bad_electrodes=bad, judged_fraction=feats["judged_fraction"],
        electrodes=table, step3=rec3, step4=rec4, step5=rec5,
        energy=dict((k, dict(median=float(np.median(v)), p99=float(np.percentile(v, 99)), max=float(v.max()))) for k, v in E.items()),
        timings=dict(filter=float(t1 - t0), electrodes=float(t2 - t1), transient1=float(t3 - t2), ica=float(t4 - t3),
                     transient2=float(t5 - t4), total=float(t5 - t0)),
        settings=s.as_dict(),
    )
    if set_path is not None:
        clean = raw.copy()
        clean._data = np.ascontiguousarray(X4 * 1e-6)
        save_eeglab(clean, set_path, ref="average", ica=dict(mats, provenance=provenance(record, mats, t0)))
        record["output"] = str(set_path)
    if qc_dir is not None:
        qc_dir = Path(qc_dir)
        qc_dir.mkdir(parents=True, exist_ok=True)
        if figures:
            from .qc import ica_report, overview_figure
            ica_report(ica, np.asarray(rec4["probabilities"]), rec4["eye_components"], raw.info, qc_dir / "ica" / (name + ".png"), name, s.eye_prob)
            overview_figure(qc_dir / "overview" / (name + ".png"), name, names, X1, X2, X3, X4, sfreq, E, rec3, rec4, rec5, s, bad)
        (qc_dir / "records").mkdir(parents=True, exist_ok=True)
        (qc_dir / "records" / (name + ".json")).write_text(json.dumps(_jsonable(record), indent=1), encoding="utf-8")
    return record


def provenance(record, mats, started):
    """A JSON summary of the run, stored with the ICA in the output file
    (etc.preprocessing_json)."""
    import platform

    import mne

    s3, s4, s5 = record["step3"], record["step4"], record["step5"]
    return json.dumps(dict(
        protocol="automatic version of Ouyang and Li 2025 (STAR Protocols 6, 103682), package autoprotocol",
        recording=record["recording"], written=time.strftime("%Y-%m-%d %H:%M", time.localtime(started)),
        software=dict(python=platform.python_version(), mne=mne.__version__, numpy=np.__version__),
        settings=record["settings"], reference="average",
        steps=dict(
            interpolated_electrodes=record["bad_electrodes"],
            transient_removal_1=dict(rule=s3["threshold"]["rule"], threshold_over_median=s3["threshold"]["multiple_of_median"],
                                     segments_flagged=s3["segments_flagged"], clusters=s3["clusters_repaired"],
                                     pcs_removed=sum(c["pcs_removed"] for c in s3["clusters"]),
                                     ocular_events_protected=s3.get("ocular", {}).get("events", 0)),
            ica=dict(method="extended infomax (Picard)", fitted_on="the whole recording after the first transient removal",
                     components=s4["components"], iterations=s4["iterations"], converged=s4["converged"],
                     fallback=s4["fallback"], classes=mats["classes"],
                     removed_components_1based=mats["removed"], eye_probabilities=s4["eye_probabilities"],
                     rule="ICLabel eye probability > %s" % record["settings"]["eye_prob"]),
            transient_removal_2=dict(threshold_over_median=s5["threshold"]["multiple_of_median"], segments_flagged=s5["segments_flagged"],
                                     clusters=s5["clusters_repaired"], pcs_removed=sum(c["pcs_removed"] for c in s5["clusters"])),
        ),
    ))


def _one(args):
    vhdr, s, cache_dir, set_path, qc_dir, figures = args
    record = preprocess(vhdr, s, cache_dir, set_path, qc_dir, figures)
    return _jsonable(record)


def run_all(vhdrs, s, out_dir=None, qc_dir="qc_auto", cache_dir=None, workers=1, suffix="_auto", figures=True):
    """All recordings, in parallel; then the tables of the quality control."""
    from concurrent.futures import ProcessPoolExecutor

    qc_dir = Path(qc_dir)
    qc_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for vhdr in vhdrs:
        set_path = Path(out_dir) / (Path(vhdr).stem + suffix + ".set") if out_dir else None
        jobs.append((str(vhdr), s.as_dict(), cache_dir, str(set_path) if set_path else None, str(qc_dir), figures))
    records = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for record in ex.map(_from_settings, jobs):
                records.append(record)
                print("%-16s done in %.0f s" % (record["recording"], record["timings"]["total"]), flush=True)
    else:
        for job in jobs:
            record = _from_settings(job)
            records.append(record)
            print("%-16s done in %.0f s" % (record["recording"], record["timings"]["total"]), flush=True)
    if out_dir:
        write_tables(records, qc_dir)
    return records


def _from_settings(job):
    from .settings import Settings

    vhdr, settings, cache_dir, set_path, qc_dir, figures = job
    return _one((vhdr, Settings(**settings), cache_dir, set_path, qc_dir, figures))


def _flat(record, prefix, step):
    row = {}
    for key, get in STEP_FIELDS.items():
        value = get(step)
        row[prefix + key] = "" if value is None else value
    row[prefix + "ocular_events"] = step.get("ocular", {}).get("events", "")
    row[prefix + "ocular_share_of_time"] = step.get("ocular", {}).get("share_of_time", "")
    row[prefix + "ocular_capped_clusters"] = len(step.get("ocular_capped", []))
    row[prefix + "focal_electrodes"] = ",".join(sorted(set(step.get("focal_electrode_names", []))))
    return row


def write_tables(records, qc_dir):
    """qc_dir/recordings.csv, electrodes.csv, clusters_step3.csv, clusters_step5.csv, ica_components.csv."""
    qc_dir = Path(qc_dir)
    qc_dir.mkdir(parents=True, exist_ok=True)
    rows, electrodes, components = [], [], []
    clusters = {3: [], 5: []}
    for r in records:
        s3, s4, s5 = r["step3"], r["step4"], r["step5"]
        row = dict(recording=r["recording"], sfreq=r["sfreq"], line_freq_notched=r["line_freq_notched"],
                   n_bad_electrodes=len(r["bad_electrodes"]), bad_electrodes="; ".join("%s (%s)" % (k, v) for k, v in r["bad_electrodes"].items()),
                   judged_window_fraction=r["judged_fraction"], seconds=r["seconds"], samples=r["samples"],
                   processing_seconds=r["timings"]["total"], ica_seconds=r["timings"]["ica"])
        for key in ("median", "p99", "max"):
            row["energy_%s_after_step2" % key] = r["energy"]["after_step2"][key]
            row["energy_%s_after_step5" % key] = r["energy"]["after_step5"][key]
        row.update(_flat(r, "s3_", s3))
        row.update(dict(
            ica_components=s4["components"], ica_iterations=s4["iterations"], ica_converged=s4["converged"],
            ica_fallback_used=s4["fallback"]["used"] if s4["fallback"] else False,
            ica_fallback_window="%s-%s" % (s4["fallback"]["start_s"], s4["fallback"]["end_s"]) if s4["fallback"] else "",
            eye_components=",".join(str(k) for k in s4["eye_components"]), n_eye_components=len(s4["eye_components"]),
            eye_probabilities=",".join("%.3f" % p for p in s4["eye_probabilities"]),
            eye_probability_0_5_to_threshold=",".join("%d:%.2f" % (k, p[2]) for k, p in enumerate(s4["probabilities"]) if 0.5 <= p[2] <= 0.8),
            frontopolar_p99_before=s4["frontopolar_p99_before"], frontopolar_p99_after=s4["frontopolar_p99_after"],
            ocular_events_energy_before=s4["ocular_events_energy_before"], ocular_events_energy_after=s4["ocular_events_energy_after"],
            energy_removed=s4["energy_removed"],
            weights_sources_error_over_sd=s4["weights_check"]["sources_error_over_sd"], weights_clean_error_uv=s4["weights_check"]["clean_error_uv"],
        ))
        row.update(_flat(r, "s5_", s5))
        rows.append(row)
        for e in r["electrodes"]:
            electrodes.append(dict(recording=r["recording"], **e))
        for k, cls in enumerate(s4["classes"]):
            components.append(dict(recording=r["recording"], component=k, iclabel_class=cls, eye_probability=s4["probabilities"][k][2],
                                   class_probability=max(s4["probabilities"][k]), removed=k in s4["eye_components"]))
        for step, rec in ((3, s3), (5, s5)):
            for c in rec["clusters"]:
                clusters[step].append(dict(recording=r["recording"], **c, ocular_part_capped=any(
                    abs(cc["start_s"] - c["start_s"]) < 1e-6 for cc in rec.get("ocular_capped", []))))
    _write_csv(qc_dir / "recordings.csv", rows)
    _write_csv(qc_dir / "electrodes.csv", electrodes)
    _write_csv(qc_dir / "ica_components.csv", components)
    _write_csv(qc_dir / "clusters_step3.csv", clusters[3])
    _write_csv(qc_dir / "clusters_step5.csv", clusters[5])


def verify_outputs(records, cache_dir):
    """One row per recording: whether the written file has the samples and the markers of the
    raw recording, and finite values."""
    import mne

    def markers(inst):
        return sorted((round(float(o), 4), str(d).strip()) for o, d in zip(inst.annotations.onset, inst.annotations.description))

    rows = []
    for r in records:
        raw = load_raw(r["source"], cache_dir)
        clean = mne.io.read_raw_eeglab(r["output"], preload=True, verbose="ERROR")
        expected = int(round(len(raw.times) * clean.info["sfreq"] / raw.info["sfreq"]))   # after the resampling of step 1
        ica_ok, n_file = ica_in_file(r["output"], r["step4"]["components"])
        row = dict(recording=r["recording"], samples=len(clean.times), samples_expected=expected, raw_samples=len(raw.times), sfreq=clean.info["sfreq"],
                   markers=len(markers(clean)), same_samples=len(clean.times) == expected,
                   same_markers=markers(raw) == markers(clean), finite=bool(np.isfinite(clean.get_data()).all()),
                   max_abs_uv=float(np.abs(clean.get_data()).max() * 1e6), ica_weights_in_file=ica_ok, ica_components_in_file=n_file)
        row["ok"] = bool(row["same_samples"] and row["same_markers"] and row["finite"] and ica_ok)
        rows.append(row)
    return rows


def ica_in_file(set_path, n_components):
    """Whether the file holds the ICA (icaweights, icawinv with the right shapes, icawinv the
    inverse of icaweights, the ICLabel classes) and how many components; (False, 0) if not."""
    from .io import read_eeglab_fields

    try:
        f = read_eeglab_fields(set_path)
        w, a = f["icaweights"], f["icawinv"]
        classes = f["etc"]["ic_classification"][0, 0]["ICLabel"][0, 0]["classifications"][0, 0]
        ok = (w.ndim == 2 and a.shape == w.shape[::-1] and w.shape[0] == n_components
              and np.allclose(np.linalg.pinv(w), a, atol=1e-6) and classes.shape == (n_components, 7))
        return bool(ok), int(w.shape[0]) if w.ndim == 2 else 0
    except Exception:                                        # a field missing: the ICA is not in the file
        return False, 0


def _write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (", ".join("%.4g" % v for v in r[k]) if isinstance(r.get(k), list) else r.get(k, "")) for k in keys})
