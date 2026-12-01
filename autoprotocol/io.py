"""Reading the raw data and step 1 of the protocol: notch, band-pass,
resampling.  Writing the cleaned data as an EEGLAB .set file, with the ICA."""
from __future__ import annotations

import re
import shutil
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np


def list_recordings(raw_dir, suffix=".vhdr"):
    """Names (file stems) of the recordings in a folder, in alphabetical order."""
    return sorted(p.stem for p in Path(raw_dir).glob("*" + suffix))


def readable_header(vhdr, cache_dir):
    """The header file to read.

    A BrainVision header names its data file. If that file does not exist next
    to the header (face_027_1.vhdr names face_027.eeg), a corrected copy of the
    header, and a copy of the marker file, are written to `cache_dir` and that
    copy is read, so that the folder of the raw data is never modified."""
    vhdr = Path(vhdr)
    text = vhdr.read_text(encoding="utf-8", errors="replace")
    found = re.search(r"^DataFile\s*=\s*(.*?)\s*$", text, flags=re.M)
    if found and (vhdr.parent / found.group(1)).exists():
        return vhdr
    eeg = vhdr.with_suffix(".eeg")
    if not eeg.exists():
        raise FileNotFoundError("the data file named in %s does not exist, and neither does %s" % (vhdr.name, eeg.name))
    if cache_dir is None:
        raise FileNotFoundError("%s names the data file %r, which does not exist; give a cache_dir to read it "
                                "through a corrected copy of the header" % (vhdr.name, found.group(1) if found else ""))
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    text = re.sub(r"^DataFile\s*=.*$", lambda m: "DataFile=%s" % eeg, text, flags=re.M) if found else \
        text.replace("[Common Infos]", "[Common Infos]\nDataFile=%s" % eeg, 1)
    vmrk = vhdr.with_suffix(".vmrk")
    if vmrk.exists():                                   # the marker file is copied too, so name the copy
        text = re.sub(r"^MarkerFile\s*=.*$", lambda m: "MarkerFile=%s" % vmrk.name, text, flags=re.M)
    copy = cache_dir / vhdr.name
    copy.write_text(text, encoding="utf-8")
    if vmrk.exists():
        (cache_dir / vmrk.name).write_text(vmrk.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
    return copy


def load_raw(vhdr, cache_dir=None, preload=True):
    """A BrainVision recording as an MNE Raw object (markers become annotations)."""
    import mne

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_brainvision(str(readable_header(vhdr, cache_dir)), preload=preload, verbose="ERROR")
    # 'Stimulus/S 22' -> 'S 22'; the 'New Segment' bookkeeping markers are dropped
    original = [str(d).strip() for d in raw.annotations.description]
    desc = np.array([d.split("/")[-1].strip() for d in original])
    keep = np.array([bool(d) and not o.startswith("New Segment") for d, o in zip(desc, original)])
    raw.set_annotations(mne.Annotations(onset=raw.annotations.onset[keep], duration=raw.annotations.duration[keep],
                                        description=desc[keep]))
    return raw


def detect_line_freq(raw, candidates=(50.0, 60.0), min_peak=5.0):
    """The mains frequency in the data: the candidate at which the spectrum has
    the clearest peak, or None if neither has one."""
    from scipy import signal

    x = raw.get_data(picks="eeg")
    sf = raw.info["sfreq"]
    if sf / 2 < max(candidates) + 5:
        return None
    f, p = signal.welch(x, fs=sf, nperseg=int(min(4 * sf, x.shape[1])), axis=1)
    p = np.median(p, axis=0)
    best, best_ratio = None, min_peak
    for f0 in candidates:
        peak = p[(f >= f0 - 1.0) & (f <= f0 + 1.0)].max()
        side = p[((f >= f0 - 4.0) & (f <= f0 - 2.0)) | ((f >= f0 + 2.0) & (f <= f0 + 4.0))]
        if side.size and peak / np.median(side) > best_ratio:
            best, best_ratio = f0, peak / np.median(side)
    return best


def step1_filter(raw, settings):
    """Notch at the mains frequency and band-pass; before that the electrode
    positions are attached and the data are resampled. Returns the raw object
    and the mains frequency that was notched."""
    import mne

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mne.set_log_level("ERROR")
        raw.set_montage(mne.channels.make_standard_montage(settings.montage), on_missing="raise", verbose=False)
        if settings.resample_hz and settings.resample_hz < raw.info["sfreq"]:
            raw.resample(settings.resample_hz, npad="auto", verbose=False)
        line = detect_line_freq(raw) if settings.line_freq == "auto" else settings.line_freq
        if line:
            raw.notch_filter(line, picks="eeg", verbose=False)
        raw.filter(settings.l_freq, settings.h_freq, picks="eeg", h_trans_bandwidth=settings.h_trans_bandwidth, verbose=False)
    return raw, line


def save_eeglab(raw, set_path, ref="average", ica=None):
    """Write a Raw object as an EEGLAB .set file (float32 µV, channels x samples, the
    annotations as events) in EEGLAB's flat layout of 2022, as eeglabio writes it.

    ica: what ica.matrices() returns. The decomposition is then stored with the data in
    EEGLAB's own fields (icaweights, icasphere, icawinv, icachansind and the ICLabel classes
    in etc.ic_classification), so that other components can be removed later, in EEGLAB or
    in Python, without fitting the ICA again.
    """
    from eeglabio.raw import export_set

    set_path = Path(set_path)
    set_path.parent.mkdir(parents=True, exist_ok=True)
    # The file is built outside the output folder and copied into it in one go: a sync
    # client holding the output folder can refuse a second write to the same file.
    scratch = Path(tempfile.mkdtemp(prefix="autoprotocol_"))
    tmp = scratch / set_path.name
    data = raw.get_data(picks="eeg")
    info = raw.copy().pick(picks="eeg").info
    cart = np.array([c["loc"][:3] for c in info["chs"]])
    if cart.any():                                       # MNE's head frame -> EEGLAB's (the conversion of eeglabio)
        cart[:, 0] = -cart[:, 0]
        cart[:, [0, 1]] = cart[:, [1, 0]]
    else:
        cart = None
    export_set(str(tmp), data, info["sfreq"], info.ch_names, cart,
               [raw.annotations.description, raw.annotations.onset, raw.annotations.duration],
               ref_channels=ref, ch_types=["EEG"] * len(info.ch_names), precision="single")
    if ica is not None:
        add_ica(tmp, ica)
    try:
        for suffix in (".set", ".fdt"):
            _retry(lambda: set_path.with_suffix(suffix).unlink() if set_path.with_suffix(suffix).exists() else None)
        _retry(lambda: shutil.copyfile(tmp, set_path))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return set_path


def _retry(action, attempts=6, wait=3.0):
    """Run a file action again when a sync client holds the file for a moment."""
    for attempt in range(attempts):
        try:
            return action()
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(wait)


def read_eeglab_fields(set_path):
    """The variables of an EEGLAB .set file as a dict (scipy's layout: arrays of shape (1, n))."""
    from scipy.io import loadmat

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fields = loadmat(str(set_path), appendmat=False)
    return {k: v for k, v in fields.items() if not k.startswith("__")}


def add_ica(set_path, ica):
    """Store an ICA decomposition in an EEGLAB .set file written by save_eeglab.

    icaweights (components x electrodes) and icasphere (identity) give the sources:
    icaact = icaweights * icasphere * data.  icawinv (electrodes x components) gives the
    data back: data = icawinv * icaact; removing components i, j is
    data - icawinv(:, [i j]) * icaact([i j], :).  icachansind lists the electrodes (1-based).
    etc.ic_classification holds the ICLabel classes and probabilities in the layout of
    EEGLAB's ICLabel; etc.removed_components the 1-based indices removed here;
    etc.preprocessing_json a summary of the run.
    """
    from scipy.io import savemat

    n_comp, n_ch = ica["icaweights"].shape
    classes = np.empty((1, len(ica["classes"])), dtype=object)      # a cell array of names
    for k, name in enumerate(ica["classes"]):
        classes[0, k] = np.array([name])
    fields = read_eeglab_fields(set_path)
    fields.update(
        icaweights=ica["icaweights"], icasphere=np.eye(n_comp), icawinv=ica["icawinv"],
        icachansind=np.arange(1, n_ch + 1, dtype=float)[None, :],
        etc=dict(
            ic_classification=dict(ICLabel=dict(classes=classes, classifications=ica["probabilities"], version=ica["version"])),
            removed_components=np.asarray(ica["removed"], dtype=float).reshape(-1, 1),
            preprocessing_json=np.array([ica["provenance"]]),
        ),
    )
    savemat(str(set_path), fields, appendmat=False)
