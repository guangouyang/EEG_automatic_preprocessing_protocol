"""Summarise the quality control of a run and name the recordings that need a second look.

    python qc_summary.py --qc <qc folder> [--json]

Reads <qc>/recordings.csv (one row per recording) and <qc>/verify.csv.  Prints the totals, a
table per recording, and the recordings to look at with the reason and the figures to open
(<qc>/overview/<recording>.png and <qc>/ica/<recording>.png).  A run is not successful
because it finished: read this before reporting.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path


def read(path):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return 0.0


def yes(text):
    return str(text).strip().lower() in ("true", "1")


def electrode_names(column):
    """The names in "T7 (['...']); F3 (['...'])"."""
    return ", ".join(re.findall(r"([A-Za-z0-9]+) \(\[", column or "")) or "-"


def per_recording(r, verified):
    before, after = number(r.get("frontopolar_p99_before")), number(r.get("frontopolar_p99_after"))
    blink = number(r.get("ocular_events_energy_before"))
    seconds = number(r.get("seconds"))
    ok = verified.get("ok")
    return dict(
        recording=r["recording"], seconds=seconds, processing_seconds=number(r.get("processing_seconds")),
        interpolated=electrode_names(r.get("bad_electrodes", "")), n_interpolated=int(number(r.get("n_bad_electrodes"))),
        eye_components=int(number(r.get("n_eye_components"))), eye_probabilities=r.get("eye_probabilities", ""),
        fallback=yes(r.get("ica_fallback_used")), converged=yes(r.get("ica_converged")),
        frontopolar_p99_before=before, frontopolar_p99_after=after,
        blink_left=(number(r.get("ocular_events_energy_after")) / blink) if blink else 0.0,
        seconds_step3=number(r.get("s3_seconds_flagged")), seconds_step5=number(r.get("s5_seconds_flagged")),
        still_above=int(number(r.get("s3_flagged_still_above"))),
        at_pc_limit=int(number(r.get("s3_clusters_at_pc_limit"))) + int(number(r.get("s5_clusters_at_pc_limit"))),
        verified=yes(ok) if ok is not None else "not checked",
    )


def reasons(e):
    """Why a recording deserves a second look; empty when none of the rules fires."""
    out = []
    if e["fallback"]:
        out.append("the ICA was refitted on a stretch with blinks (no eye component in the whole-recording fit)")
    if not e["converged"]:
        out.append("the ICA did not converge")
    if e["eye_components"] == 0:
        out.append("no eye component found; the blinks are still in the data")
    if e["frontopolar_p99_after"] > 50:
        out.append("large frontal amplitude is left: %.0f µV after the ICA" % e["frontopolar_p99_after"])
    if e["blink_left"] > 0.3:
        out.append("%.0f %% of the blink energy is left" % (100 * e["blink_left"]))
    if e["still_above"]:
        out.append("%d cluster(s) of step 3 could not be brought below the threshold" % e["still_above"])
    if e["at_pc_limit"]:
        out.append("%d cluster(s) lost the maximum of 12 components; check that brain activity was not removed" % e["at_pc_limit"])
    if e["seconds"] and 100 * e["seconds_step5"] / e["seconds"] > 5:
        out.append("step 5 corrected %.0f %% of the recording; look at the traces" % (100 * e["seconds_step5"] / e["seconds"]))
    if e["verified"] is False:
        out.append("the output file did not verify against its raw recording")
    return out


def summarise(qc):
    qc = Path(qc)
    verified = {r["recording"]: r for r in read(qc / "verify.csv")}
    table = [per_recording(r, verified.get(r["recording"], {})) for r in read(qc / "recordings.csv")]
    watch = []
    for e in table:
        why = reasons(e)
        if why:
            watch.append(dict(recording=e["recording"], reasons=why, figures=[
                str(qc / "overview" / (e["recording"] + ".png")), str(qc / "ica" / (e["recording"] + ".png"))]))
    n = max(len(table), 1)

    def median(key):
        return sorted(e[key] for e in table)[n // 2] if table else 0.0

    total_seconds = sum(e["seconds"] for e in table)
    totals = dict(
        recordings=len(table), minutes_of_data=total_seconds / 60, minutes_of_processing=sum(e["processing_seconds"] for e in table) / 60,
        electrodes_interpolated=sum(e["n_interpolated"] for e in table), recordings_with_interpolation=sum(1 for e in table if e["n_interpolated"]),
        eye_components_removed=sum(e["eye_components"] for e in table),
        eye_components_per_recording=sorted(set(e["eye_components"] for e in table)),
        frontopolar_p99_before_median=median("frontopolar_p99_before"), frontopolar_p99_after_median=median("frontopolar_p99_after"),
        blink_energy_left_median=median("blink_left"),
        percent_of_time_corrected=100.0 * sum(e["seconds_step3"] + e["seconds_step5"] for e in table) / max(total_seconds, 1e-9),
        verified=sum(1 for e in table if e["verified"] is True), to_look_at=len(watch),
    )
    return table, totals, watch


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarise the quality control of a run")
    parser.add_argument("--qc", required=True, help="the quality-control folder of the run")
    parser.add_argument("--json", action="store_true", help="print one JSON object instead of text")
    args = parser.parse_args(argv)
    table, totals, watch = summarise(args.qc)
    if not table:
        sys.exit("no recordings.csv in %s" % args.qc)
    if args.json:
        print(json.dumps(dict(totals=totals, recordings=table, to_look_at=watch), indent=1))
        return 0
    print("%d recordings, %.0f minutes of data, processed in %.1f minutes." % (totals["recordings"], totals["minutes_of_data"], totals["minutes_of_processing"]))
    print("%d electrodes interpolated in %d recordings; %d eye components removed (%s per recording)." % (
        totals["electrodes_interpolated"], totals["recordings_with_interpolation"], totals["eye_components_removed"],
        "/".join(str(v) for v in totals["eye_components_per_recording"])))
    print("Frontopolar 99th percentile, median over the recordings: %.0f -> %.0f µV.  Blink energy left after the ICA, median %.0f %%.  "
          "%.1f %% of the time corrected by the two transient steps.  %d of %d output files verified." % (
              totals["frontopolar_p99_before_median"], totals["frontopolar_p99_after_median"], 100 * totals["blink_energy_left_median"],
              totals["percent_of_time_corrected"], totals["verified"], totals["recordings"]))
    print("\n%-16s %-24s %4s %9s %9s %7s %7s %7s  %s" % ("recording", "interpolated", "eye", "Fp before", "Fp after", "blink left", "step 3 s", "step 5 s", "verified"))
    for e in table:
        print("%-16s %-24s %4d %8.0f µV %8.0f µV %6.0f %% %7.0f %7.0f  %s" % (
            e["recording"], e["interpolated"][:24], e["eye_components"], e["frontopolar_p99_before"], e["frontopolar_p99_after"],
            100 * e["blink_left"], e["seconds_step3"], e["seconds_step5"], e["verified"]))
    print("\nFp: frontopolar 99th percentile of the amplitude.  Blink left: share of the ocular events' energy left after the ICA.  "
          "Step 3 s, step 5 s: seconds corrected by the two transient steps.")
    if watch:
        print("\n%d recording(s) to look at:" % len(watch))
        for w in watch:
            print("  %s" % w["recording"])
            for reason in w["reasons"]:
                print("    - %s" % reason)
            print("    figures: %s" % ", ".join(w["figures"]))
    else:
        print("\nNo recording trips the rules of this summary.  That is not the same as clean data: say what the protocol leaves "
              "(sustained muscle and channel noise; distributed bursts are reduced, not removed).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
