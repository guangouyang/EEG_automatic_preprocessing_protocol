# Automatic EEG preprocessing

The automatic version of the protocol of Ouyang & Li (2025, *STAR Protocols* 6, 103682):
notch and band-pass filtering, detection of problematic electrodes, removal of large transient
artifacts by PCA, ICA with ICLabel for the ocular artifacts, and an EEGLAB file per recording
— **without any decision by hand**. Python, built on MNE.

```
raw recordings ──► 1 filter ──► 2 problematic electrodes ──► average reference
                 ──► 3 transient artifacts I (blinks protected) ──► 4 ICA + ICLabel
                 ──► 5 transient artifacts II ──► 6 EEGLAB file, with the ICA stored
```

The user sets two values once — the mains frequency (50 or 60 Hz) and the band-pass range
(1–40 Hz by default) — and everything else is a rule, the same for every recording. Forty
recordings of 11 minutes take 6–12 minutes on a desktop computer.

## What it was shown to do

On the 40 recordings of the previous protocol (20 participants, two sessions), compared with
the three researchers who had followed that protocol by hand:

| | three researchers | automatic protocol |
|---|---|---|
| grand-average ERP at Pz (correlation with the researchers' data) | | 0.999 |
| non-happy minus happy, 400–600 ms, Pz (mixed model) | 1.55–1.69 µV, z = 5.0–5.9 | 1.72 µV, z = 5.8 |
| split-half reliability of the effect across participants | 0.44–0.52 | 0.50 |
| cross-trial stability of each condition's ERP (median r) | 0.91 / 0.74 | 0.92 / 0.74 |
| SD across trials of the global field power, 0–1000 ms | 2.22–2.35 µV | 2.10–2.12 µV (6–10 % lower) |
| the same at 13–40 Hz | | 12–19 % lower |

The evoked response is unchanged; the single-trial data are less variable, mainly because the
muscle and channel noise of the temporal electrodes and slow frontal eye activity are removed.

## Install

Python 3.10 or later.

```bash
pip install .                      # from a clone of this repository
# or, later:  pip install git+https://github.com/guangouyang/EEG_automatic_preprocessing_protocol
```

This installs `mne`, `python-picard`, `mne-icalabel` (which brings PyTorch), `eeglabio`,
`threadpoolctl`, NumPy, SciPy and matplotlib. The metrics that fit a mixed model also need
`statsmodels` (`pip install .[metrics]`).

## Run

```bash
python skills/eeg-automatic-preprocessing/scripts/preflight.py --raw-dir <folder> --check-line
python -m autoprotocol --raw-dir <folder> --files <one recording> --workers 1 --out cleaned --qc qc
python -m autoprotocol --raw-dir <folder> --workers 3 --out cleaned --qc qc
python skills/eeg-automatic-preprocessing/scripts/qc_summary.py --qc qc
```

- `cleaned/<recording>_auto.set`: one EEGLAB file per recording (flat layout of 2022; reads
  with EEGLAB and with `mne.io.read_raw_eeglab`), average-referenced, every marker kept, the
  ICA stored in EEGLAB's fields (`icaweights`, `icasphere`, `icawinv`, `icachansind`,
  `etc.ic_classification`, `etc.removed_components`, `etc.preprocessing_json`).
- `qc/`: `recordings.csv` (one row per recording), `electrodes.csv`, `clusters_step3.csv`,
  `clusters_step5.csv`, `ica_components.csv`, `verify.csv`, `params.json`,
  `records/<recording>.json`, and two figures per recording: `ica/<recording>.png` (scalp
  maps of the components; removed in red) and `overview/<recording>.png` (the energy of every
  second after each step; the largest cluster before and after; the largest blink across the
  ICA).
- The two values: `--set line_freq=60` in a 60-Hz country (or `auto`); `--set l_freq=1
  --set h_freq=40`. Keep the lower edge at 1 Hz: a high-pass of 1–2 Hz is what makes the ICA
  separate the eye components. `python -m autoprotocol --raw-dir <folder> --show-settings`
  lists every value with its meaning; `references/settings.md` of the skill explains them.
- Read the quality control before calling data clean: the summary names the recordings to
  look at, and the protocol leaves what it does not remove by design (sustained muscle and
  channel noise; distributed bursts are reduced, not removed).

Formats: every format MNE reads (BrainVision `.vhdr`, EEGLAB `.set`, EDF, BioSemi, ...), with
the standard 10–5 electrode names. Montages other than 32 electrodes run, but the rules were
calibrated on that case.

## ERPs and metrics

```bash
python -m autoprotocol.erp --sets <three practices> --auto cleaned --out figures --difference-map 400 600
python -m autoprotocol.metrics --sets <three practices> --auto cleaned --out figures/metrics --metric split-half effect-sizes lmm stability
python -m autoprotocol.metrics --sets <three practices> --auto cleaned --out figures/metrics --metric variability --window 0 1000
```

`erp` reproduces the epoching of the previous protocol (−500 to 1500 ms, baseline −500 to 0,
every trial) and plots the ways side by side; `metrics` compares ways of preprocessing on the
same recordings: split-half reliability of the conditional effect, the effect size of every
participant with a test of heterogeneity, a linear mixed model of the single trials, the
cross-trial stability of each condition's ERP, and the cross-trial variability of the global
field power by band, with the power spectrum of the cleaned data. Both are written for the
markers `S 22` and `S 21`; adapt the names in `autoprotocol/erp.py` for other experiments.

## Use it from an AI agent

`skills/eeg-automatic-preprocessing/` is a skill that tells an agent how to run the protocol,
what to check first, how to read the quality control, and what to report:

- copy the folder into your agent's skills folder (`~/.agents/skills/` for skills that follow
  you across projects), or point the agent at it;
- then say, for example: *“Preprocess the EEG in D:/data/raw with the automatic protocol; 50 Hz
  mains, keep the defaults, and tell me which recordings I should look at.”*

The skill bundles two scripts (`preflight.py`, `qc_summary.py`) and two references
(`references/protocol.md` with every rule and its reason; `references/settings.md` with every
value).

## Data

The demonstration recordings are those of the previous protocol (20 participants, two sessions
of a face-recognition task; BrainVision, 32 electrodes, 1000 Hz):
https://github.com/guangouyang/EEG_preprocessing_protocol (DOI 10.5281/zenodo.14816760). No
recording is part of this repository.

## Citation

The automatic protocol: Ouyang, G., et al. *Protocol for fully automatic EEG preprocessing
incorporating ICA and PCA without manual decisions* (manuscript in preparation). The previous
protocol: Ouyang, G., and Li, Y. (2025). Protocol for semi-automatic EEG preprocessing
incorporating independent component analysis and principal component analysis.
*STAR Protocols* 6, 103682. https://doi.org/10.1016/j.xpro.2025.103682

Methods: Delorme & Makeig 2004 (EEGLAB); Lee, Girolami & Sejnowski 1999 (extended infomax);
Ablin, Cardoso & Gramfort 2018 (Picard); Pion-Tonachini, Kreutz-Delgado & Makeig 2019
(ICLabel); Gramfort et al. 2013 (MNE).

## License

MIT (see `LICENSE`).
