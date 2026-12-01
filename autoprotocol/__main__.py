"""Command line of the automatic protocol.

    python -m autoprotocol --raw-dir <folder> --out auto_cleaned --qc qc_auto
    python -m autoprotocol --raw-dir <folder> --files face_001_1 face_001_2
    python -m autoprotocol --raw-dir <folder> --set line_freq=60 --set h_freq=40 --set focal_ratio=None

Every .vhdr in --raw-dir is processed unless --files or --codes names the
recordings.  --set changes a value of autoprotocol.settings.Settings.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .pipeline import _write_csv, run_all, verify_outputs, write_tables
from .settings import Settings
from dataclasses import fields


def parse_value(text, default):
    """A setting given on the command line, in the type of its default."""
    if isinstance(default, tuple):
        return tuple(t.strip() for t in text.split(","))
    if text.strip().lower() in ("none", "off"):
        return None
    if text.strip().lower() in ("true", "false"):
        return text.strip().lower() == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def recordings_in(raw_dir, files, codes, sessions, name_format):
    raw_dir = Path(raw_dir)
    if files:
        return [raw_dir / (f if f.endswith(".vhdr") else f + ".vhdr") for f in files]
    if codes:
        return [raw_dir / name_format.format(code, session) for code in codes for session in sessions]
    return sorted(p for p in raw_dir.glob("*.vhdr") if not p.name.startswith("._"))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="autoprotocol", description="Automatic preprocessing: notch and band-pass, problematic electrodes, "
                                     "transient removal, ICA with ICLabel, transient removal.")
    parser.add_argument("--raw-dir", required=True, help="folder with the BrainVision recordings (.vhdr)")
    parser.add_argument("--out", default="auto_cleaned", help="folder for the EEGLAB files; empty: write none")
    parser.add_argument("--qc", default="qc_auto", help="folder for the tables, records and figures of the quality control")
    parser.add_argument("--files", nargs="*", help="recordings to process, by name (with or without .vhdr)")
    parser.add_argument("--codes", nargs="*", help="participant codes; the names are made with --name-format and --sessions")
    parser.add_argument("--sessions", nargs="*", type=int, default=[1, 2])
    parser.add_argument("--name-format", default="face_{}_{}.vhdr", help="how a code and a session make a file name")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--set", dest="settings", action="append", default=[], metavar="NAME=VALUE",
                        help="change a setting, e.g. --set line_freq=60; see autoprotocol.settings.Settings")
    parser.add_argument("--suffix", default="_auto", help="appended to the name of a recording for its EEGLAB file")
    parser.add_argument("--no-figures", action="store_true", help="no ICA report and overview figure per recording")
    parser.add_argument("--show-settings", action="store_true", help="print every setting with its comment and exit")
    parser.add_argument("--tables-only", action="store_true",
                        help="do not process anything; write the tables and the verification from the saved records in --qc")
    args = parser.parse_args(argv)

    s = Settings()
    if args.show_settings:
        lines = Path(__file__).with_name("settings.py").read_text(encoding="utf-8").splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith("class Settings")) + 1
        end = next(i for i, line in enumerate(lines) if line.startswith("    def as_dict"))
        for line in lines[start:end]:
            if line.strip():
                print(line)
        return 0
    for item in args.settings:
        if "=" not in item:
            parser.error("--set expects NAME=VALUE, got %r" % item)
        key, value = item.split("=", 1)
        if key not in {f.name for f in fields(s)}:
            parser.error("unknown setting %r (python -m autoprotocol --show-settings lists them)" % key)
        s.update(**{key: parse_value(value, getattr(s, key))})

    qc_dir = Path(args.qc)
    cache_dir = qc_dir / "_headers"
    if args.tables_only:
        records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((qc_dir / "records").glob("*.json"))]
        write_tables(records, qc_dir)
        rows = verify_outputs(records, str(cache_dir))
        _write_csv(qc_dir / "verify.csv", rows)
        bad = [r for r in rows if not r["ok"]]
        print("tables written for %d records; verified %d files, %d ok, %d with a problem" % (len(records), len(rows), len(rows) - len(bad), len(bad)))
        return 0
    vhdrs = recordings_in(args.raw_dir, args.files, args.codes, args.sessions, args.name_format)
    missing = [str(v) for v in vhdrs if not v.exists()]
    if missing:
        parser.error("not found: %s" % ", ".join(missing))
    qc_dir.mkdir(parents=True, exist_ok=True)
    print("%d recordings, %d workers, output %s, quality control in %s" % (len(vhdrs), args.workers, args.out or "(none)", qc_dir), flush=True)
    started = time.time()
    records = run_all(vhdrs, s, out_dir=args.out or None, qc_dir=qc_dir, cache_dir=str(cache_dir), workers=args.workers,
                      suffix=args.suffix, figures=not args.no_figures)
    if args.out:
        rows = verify_outputs(records, cache_dir)
        _write_csv(qc_dir / "verify.csv", rows)
        bad = [r for r in rows if not r["ok"]]
        print("verified %d files, %d ok, %d with a problem" % (len(rows), len(rows) - len(bad), len(bad)), flush=True)
    import mne
    import numpy
    import scipy

    info = dict(date=time.strftime("%Y-%m-%d %H:%M"), raw_dir=str(Path(args.raw_dir).resolve()), out_dir=args.out, suffix=args.suffix,
                recordings=[Path(v).stem for v in vhdrs], settings=s.as_dict(),
                versions=dict(python=sys.version.split()[0], mne=mne.__version__, numpy=numpy.__version__, scipy=scipy.__version__),
                minutes=(time.time() - started) / 60)
    for module in ("picard", "mne_icalabel", "eeglabio"):
        try:
            info["versions"][module] = __import__(module).__version__
        except Exception:
            info["versions"][module] = "unknown"
    (qc_dir / "params.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return 0



if __name__ == "__main__":
    sys.exit(main())
