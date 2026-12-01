---
name: eeg-automatic-preprocessing
description: Automatic EEG preprocessing without any decision by hand — notch and band-pass filtering, detection of problematic electrodes, transient-artifact removal by PCA, ICA with ICLabel for the ocular artifacts, EEGLAB output with the ICA stored — with the Python package `autoprotocol`. Use whenever the user asks to preprocess, clean or "make ready" EEG or MEG-like electrophysiological recordings, to remove eye blinks, eye movements, muscle or large transient artifacts, to find bad or flat channels, to interpolate electrodes, to run "the automatic protocol" (the automatic version of Ouyang and Li's STAR Protocols paper), or to compare preprocessing pipelines — even if they only drop a folder of recordings and say "clean these".
---

# Automatic EEG preprocessing

The protocol does, per recording, what a trained researcher does by hand: filter, find the
dead or noisy electrodes and interpolate them, take out large transient artifacts, remove the
eye components with ICA, and save. Every decision is a rule that was fixed in advance, so two
runs on the same data give the same result and nobody has to look at the data during the run.
The rules and their reasons are summarised in `references/protocol.md`; the values a user may
change are in `references/settings.md`.

## 1. Check the environment before anything else

Run the preflight script. It tells you what is installed, what is missing, and which recordings
it found:

```bash
python skills/eeg-automatic-preprocessing/scripts/preflight.py --raw-dir <folder>
```

It needs Python 3.10 or later with `mne`, `python-picard`, `mne-icalabel`, `eeglabio` and
`threadpoolctl`. If something is missing, install into the environment the user is working in
(`pip install mne python-picard mne-icalabel eeglabio threadpoolctl`) and say what you
installed; do not install into an environment the user did not point you to.

## 2. Ask for the two values the protocol cannot know

The user sets two values once, for the whole folder, and these do not make the protocol manual:

- **the mains (AC) frequency** of the recording: 50 Hz or 60 Hz, by country. If the user does
  not know, `--set line_freq=auto` takes whichever of the two has the clearer peak in the
  spectrum, and the preflight script shows the peak it finds.
- **the band-pass range.** The default is 1–40 Hz. Recommend keeping the lower edge at 1 Hz:
  a high-pass of 1–2 Hz is what makes the ICA separate the eye components (Winkler et al.
  2015; Chaumon et al. 2015; Dimigen 2020; the EEGLAB tutorial).

If the user gives neither and wants "the usual", run with the defaults and state them in the
report. If the data were recorded in a 60-Hz country, pass `--set line_freq=60`.

## 3. Check that the recordings fit the protocol

The protocol was built for continuous scalp EEG without EOG channels, about 10 minutes or
longer per recording, with 32 electrodes of the 10–5 system that include `Fp1` and `Fp2` (they
define the ocular topographies). It reads BrainVision (`.vhdr`), EEGLAB (`.set`), and every
format MNE reads. Read `references/protocol.md` when the montage has other names, fewer than
about 16 electrodes, no frontopolar electrodes, or epochs instead of continuous data: the
rules still run, but the thresholds were calibrated on the 32-electrode case, and you should
say so.

Raw files are read-only for the protocol. Never write into the folder that holds raw data;
outputs go to a separate folder.

## 4. Run it

One recording first, then all. Start with the recording most likely to be difficult if the user
named one, otherwise the first:

```bash
python -m autoprotocol --raw-dir <folder> --files <one recording> --workers 1 --out <cleaned> --qc <qc>
python -m autoprotocol --raw-dir <folder> --workers 3 --out <cleaned> --qc <qc>
```

- `--out` receives one EEGLAB file per recording (`<name>_auto.set`, with the ICA stored);
  `--qc` receives the tables and figures of the quality control.
- On a desktop computer three workers is the most that fits comfortably; each worker needs
  about 1.5 GB. A recording of 11 minutes takes 20–45 s, most of it the ICA.
- Change values with `--set name=value`; `python -m autoprotocol --raw-dir <folder>
  --show-settings` lists every value with its meaning. The alternatives worth knowing:
  `--set line_freq=None` (no notch), `--set h_freq=45`, `--set focal_ratio=None` (switch off
  the single-electrode criterion), `--set interpolate_white_ocular=True` (interpolate
  frontopolar electrodes whose only problem is a white spectrum; not recommended, see below).

If the run dies for lack of memory, rerun with fewer workers; if it stops with `OSError` on
an output file, a sync client (Dropbox, OneDrive) is holding the folder: wait and rerun, or
write to a folder that is not synchronised.

## 5. Read the quality control before reporting

Do not report a run as successful from the exit code alone. Summarise the quality control:

```bash
python skills/eeg-automatic-preprocessing/scripts/qc_summary.py --qc <qc>
```

It lists, per recording, the interpolated electrodes, the eye components removed, the
frontopolar amplitude before and after, the seconds corrected, and whether the output file
verified; and it names the recordings that need a second look. Look at these figures yourself
when the summary names a recording:

- `<qc>/overview/<recording>.png`: the energy of every second after each step, the largest
  transient cluster before and after, the largest blink across the ICA, the largest cluster of
  the second transient step.
- `<qc>/ica/<recording>.png`: the scalp maps of every component; the removed ones in red.

The records that deserve a remark in the report:

| what | why |
|---|---|
| no eye component found, or the fallback used (`ica_fallback_used`) | the ICA did not capture the blinks; look at the frontopolar amplitude after |
| `frontopolar_p99_after` above about 50 µV | large frontal activity is left (slow eye movements, frontal muscle, or a component with eye probability just below 0.8) |
| share of the blink energy left above 0.3 | the blinks are not gone |
| a cluster still above the threshold (`s3_flagged_still_above`) | an artifact of high rank that the PCA could not repair |
| `clusters_at_pc_limit` above 0 | a cluster lost the maximum of 12 components; check that brain activity was not removed |
| verification failed | the file does not match its raw recording; rerun that recording |

## 6. Report

State plainly: the two values used (mains frequency, band), how many recordings were
processed, what the protocol changed (electrodes interpolated, seconds corrected, eye
components), and the recordings from the table above with what you saw in their figures.
Quote amplitudes against the EEG (µV before and after), not only percentages. Say what the
protocol does not do: it removes only the ocular components, so sustained muscle and channel
noise stay unless their electrode was interpolated; a distributed muscle burst is reduced,
not removed. Do not call the data "clean" because the run finished; call them processed, and
say what is left.

If the user wants ERPs, `python -m autoprotocol.erp` reproduces the epoching of the previous
protocol (`--sets`, `--auto`, `--out`, `--difference-map 400 600`), and
`python -m autoprotocol.metrics` compares ways of preprocessing on the same recordings
(split-half reliability, per-participant effect sizes, a linear mixed model, cross-trial
stability, cross-trial variability of the global field power). Both are written for a folder
of recordings with the markers `S 22` (happy faces) and `S 21` (non-happy); for other
experiments adapt the marker names in `autoprotocol/erp.py` before running them.

## Things that bite

- **The recording reference.** With the original reference most electrodes carry nearly the
  same large signal. The protocol applies the average reference after the interpolation and
  before everything else; if the user insists on the original reference, the rules for the
  transient artifacts and the protection of the blinks no longer mean what they should.
- **Both frontopolar electrodes interpolated** leave the ICA unable to capture the blinks. The
  protocol keeps a frontopolar electrode whose only problem is a white spectrum (usually
  frontalis muscle); do not switch that off.
- **The filter shape changes the ICA labels.** ICLabel judges the components' spectra, so a
  different low-pass transition band gives a different number of eye components. Keep the
  filter of the previous protocol (1-Hz transition band) when results are to be compared
  with it; record the filter settings with the results.
- **Windows, paths and Git Bash.** Set `PYTHONUTF8=1` before any command that prints non-ASCII
  text. A path argument such as `/content/...` is turned into a Windows path by Git Bash; set
  `MSYS_NO_PATHCONV=1` when a command carries such a path.
- **Do not run two heavy jobs side by side** on the same machine; the run has died that way.
