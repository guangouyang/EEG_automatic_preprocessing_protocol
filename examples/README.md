# Examples

## The 40 recordings of the previous protocol

The raw data are at https://github.com/guangouyang/EEG_preprocessing_protocol (20 participants,
two sessions each; `face_<code>_<session>.vhdr`, BrainVision, 32 electrodes, 1000 Hz).

```bash
python skills/eeg-automatic-preprocessing/scripts/preflight.py --raw-dir <raw folder> --check-line
python -m autoprotocol --raw-dir <raw folder> --codes 001 003 004 005 006 008 010 015 017 018 019 020 021 022 024 025 027 028 032 034 --workers 3 --out cleaned --qc qc
python skills/eeg-automatic-preprocessing/scripts/qc_summary.py --qc qc
```

What this run gave (1 December 2026): 35 electrodes interpolated in 21 recordings; 126 eye
components removed (2 in 13 recordings, 3 in 19, 4 in 5, and 5, 7, 11 in one each); the
frontopolar 99th percentile of the amplitude fell from 122 to 20 µV (median over the
recordings); 4 % of the blink energy left; 1.5 % of the time corrected by the two transient
steps; every output file verified against its raw recording.

## Your own data

1. Put the recordings in one folder, in any format MNE reads, with the electrode names of the
   10–5 system. Keep the folder read-only for the protocol.
2. Run the preflight script: it shows the channels, the duration, the markers and the mains
   frequency of the first recording.
3. Decide the two values: the mains frequency (50 or 60 Hz) and the band (1–40 Hz by default).
4. Run one recording, look at its two figures in `qc/overview/` and `qc/ica/`, then run all.

## A montage that is not 32 electrodes

The protocol runs with any number of electrodes that includes `Fp1` and `Fp2`. Its thresholds
were calibrated on 32 electrodes of the 10–5 system and 11-minute recordings; for other
montages, look at more of the figures in `qc/overview/` than you otherwise would, and say in
your report that the rules were applied outside the case they were calibrated on.
