"""Check the environment and the recordings before running the automatic protocol.

    python preflight.py --raw-dir <folder> [--file <recording>] [--check-line]

Reports the Python version, the packages the protocol needs and their versions, the
recordings found in the folder, and, for one recording, what the protocol will see:
channels, sampling rate, duration, whether the two frontopolar electrodes are there, the
markers, and, with --check-line, which mains frequency the spectrum shows.  Ends with the
command to run.  Exits with status 1 when a package is missing or no recording is found.
"""
import argparse
import importlib
import os
import sys
from collections import Counter
from pathlib import Path

REQUIRED = ("mne", "picard", "mne_icalabel", "eeglabio", "threadpoolctl", "numpy", "scipy")
PIP = "pip install mne python-picard mne-icalabel eeglabio threadpoolctl"


def repo_root():
    """The folder that holds the package `autoprotocol` (the repository root)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "autoprotocol" / "__main__.py").exists():
            return parent
    try:                                                         # the package installed with pip
        import autoprotocol

        return Path(autoprotocol.__file__).resolve().parents[1]
    except ImportError:
        return None


def check_packages():
    missing = []
    print("Python %d.%d.%d" % sys.version_info[:3])
    for name in REQUIRED:
        try:
            module = importlib.import_module(name)
            print("  %-14s %s" % (name, getattr(module, "__version__", "installed")))
        except Exception as error:                                # ImportError or a broken installation
            print("  %-14s MISSING (%s)" % (name, error))
            missing.append(name)
    return missing


def list_recordings(raw_dir):
    folder = Path(raw_dir)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".vhdr", ".set") and not p.name.startswith("._"))
    return files


def describe(path, check_line):
    from autoprotocol.io import detect_line_freq, load_raw

    raw = load_raw(path, preload=check_line)
    names = raw.ch_names
    duration = len(raw.times) / raw.info["sfreq"]
    print("  channels (%d): %s" % (len(names), " ".join(names)))
    print("  sampling rate %.1f Hz, duration %.0f s (%.1f min)" % (raw.info["sfreq"], duration, duration / 60))
    print("  frontopolar electrodes present: %s" % ", ".join(c for c in ("Fp1", "Fp2") if c in names) or "none")
    markers = Counter(str(d).strip() for d in raw.annotations.description)
    print("  markers: %s" % ", ".join("%s x%d" % (k, v) for k, v in sorted(markers.items())))
    if len(names) < 16:
        print("  WARNING: fewer than 16 electrodes; the rules were calibrated on 32")
    if "Fp1" not in names or "Fp2" not in names:
        print("  WARNING: Fp1 and Fp2 define the ocular topographies; without them the blinks are not protected")
    if duration < 120:
        print("  WARNING: shorter than 2 minutes; the ICA needs several minutes of data")
    if check_line:
        line = detect_line_freq(raw)
        print("  mains frequency in the spectrum: %s" % (("%g Hz" % line) if line else "no clear peak at 50 or 60 Hz"))
    return raw


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check the environment and the recordings before running the automatic protocol")
    parser.add_argument("--raw-dir", required=True, help="folder with the recordings")
    parser.add_argument("--file", help="the recording to describe (default: the first one)")
    parser.add_argument("--check-line", action="store_true", help="load the recording and look for the mains frequency in its spectrum")
    args = parser.parse_args(argv)
    root = repo_root()
    if root is None:
        sys.exit("the package autoprotocol was not found: run the script from the repository, or install the package (pip install .)")
    sys.path.insert(0, str(root))
    missing = check_packages()
    if missing:
        print("MISSING: %s.  Install them with:  %s" % (", ".join(missing), PIP))
    files = list_recordings(args.raw_dir)
    print("%d recording(s) in %s" % (len(files), args.raw_dir))
    for path in files[:40]:
        print("  " + path.name)
    if len(files) > 40:
        print("  ... and %d more" % (len(files) - 40))
    if not files:
        print("No .vhdr or .set file found.")
        return 1
    chosen = Path(args.file) if args.file else files[0]
    print("Describing %s" % chosen.name)
    try:
        describe(chosen, args.check_line)
    except Exception as error:
        print("  could not read it: %s" % error)
        return 1
    print("\nRun one recording first, then all:")
    print('  python -m autoprotocol --raw-dir "%s" --files %s --workers 1 --out cleaned --qc qc' % (args.raw_dir, chosen.stem))
    print('  python -m autoprotocol --raw-dir "%s" --workers 3 --out cleaned --qc qc' % args.raw_dir)
    print("Remember the two values the protocol cannot know: the mains frequency (--set line_freq=50 or 60) and the band (--set l_freq, h_freq).")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
