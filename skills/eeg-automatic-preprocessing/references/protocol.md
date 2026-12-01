# The protocol, rule by rule

The automatic version of Ouyang & Li (2025), STAR Protocols 6, 103682. Per recording:

| step | what is done | module |
|---|---|---|
| 1 | notch at the mains frequency; band-pass 1–40 Hz with a 1-Hz transition band (the filter of the previous protocol); resampled to 250 Hz; electrode positions attached | `io.py` |
| 2 | problematic electrodes found and interpolated (spherical spline) | `electrodes.py` |
| — | average reference | `pipeline.py` |
| 3 | first transient removal, the ocular artifacts protected | `transients.py` |
| 4 | ICA on the whole recording, ICLabel, eye components with probability > 0.8 removed | `ica.py` |
| 5 | second transient removal, on the cleaned data | `transients.py` |
| 6 | one EEGLAB file per recording, every marker kept, the ICA stored in EEGLAB's fields | `io.py` |

## Step 2: problematic electrodes

Judged in windows of one second on the data after the common signal (median over electrodes)
is removed; windows dominated by eye activity (the two frontopolar electrodes moving together,
correlation at least 0.8, at 4× their median power) are not judged. An electrode is
problematic when, for a long part of the recording, it does not carry EEG:

| sign | a window counts when | the electrode is problematic when |
|---|---|---|
| flat | the peak-to-peak range of the original signal is below 0.1 µV | flat for at least 5 s in total |
| unrelated | its correlation with what the 5 nearest electrodes predict is below 0.3 (the prediction is fitted on the quietest half of the recording) | in at least 20 % of the judged windows |
| noisy | the same, with more than 10× the neighbours' power and a correlation below 0.7 | in at least 20 % of the judged windows |
| white | the fall of the power from 3–8 Hz to 25–40 Hz is more than one decade smaller than that of the median electrode | in at least 25 % of the judged windows |

Electrodes with brief transient artifacts are not problematic by this definition: the transient
steps deal with them, and interpolating them would lose genuine data.

**Frontopolar electrodes are kept when their only problem is a white spectrum.** That spectrum
is usually the frontalis muscle, and the electrode still carries the blinks the ICA needs.
With both `Fp1` and `Fp2` interpolated the ICA does not capture the blinks (88 % of the blink
energy was left in the test case). A frontopolar electrode is still interpolated when it is
flat, unrelated to its neighbours, or dominated by noise.

## Why the average reference comes before step 3

The user's list has it at step 4. It is applied after the interpolation because the recording
reference carries a large common signal (the median channel SD was 37 µV with it and 8 µV
without): the scalp energy of step 3 would measure the reference signal, and the ocular
topographies could not be estimated. The previous protocol reports that average-referencing
before the ICA is what resolved cases in which ICLabel found no eye component.

## Step 3: outliers, and the protection of the blinks

- The energy of a 1-s segment is the variance of all electrodes together (their mean variance).
- **Outlier rule ("gamma")**: a gamma distribution is fitted to the bulk of the energies by
  matching their median and 90th percentile, repeated on the segments below the threshold;
  the threshold is its (1 − 0.01/N) quantile and at least 4× the median energy. Alternative:
  `outlier_rule="lognormal"`.
- **Single-electrode criterion**: a segment is also flagged when one electrode has more than
  50× the median electrode energy of the segment (a pop on one electrode barely raises the
  scalp energy). `focal_ratio=None` switches it off.
- **Ocular topographies**: every electrode regressed on the sum and on the difference of
  `Fp1` and `Fp2` over the recording. The energy is judged outside them, and the components
  removed from a cluster are taken from the data outside them.
- **Ocular events**: segments with at least 80 % of their energy in the ocular topographies
  and a total energy above the threshold are blinks or eye movements: not corrected.
- **Limit inside the ocular topographies**: what an artifact has there is left too, up to the
  99th percentile of the energy that the participant's own ocular events have there; beyond,
  up to two components are removed from it.
- Flagged segments up to 1 s apart form one cluster. Per cluster, the leading components of
  the judged data are subtracted, one more at a time, until every flagged segment is below
  the threshold and no electrode above the single-electrode ratio; at most 12. The
  correction is faded in and out over 0.5 s with half-cosine ramps.

## Step 4: ICA

Extended infomax with Picard, fitted to the whole recording after step 3 (what the operator
looked for — stationary, with clear blinks — is what step 3 produces), random state fixed.
ICLabel (`mne-icalabel`); components with eye probability > 0.8 removed, nothing else.
Fallback: when no component reaches 0.8, the ICA is fitted again on the 120 s with the most
ocular events and that decomposition is applied to the whole recording.

**The filter shape changes the labels.** With MNE's default 10-Hz transition band at 40 Hz,
134 of 1,203 components were classed eye; with the previous protocol's 1-Hz band, 166 of
1,205. The rule is unchanged; the labels follow the spectrum.

## Step 5

Step 3 without the ocular protection: the energy of the cleaned data, the same outlier rule,
the same single-electrode criterion, the same recursive PCA.

## Step 6: what the output file holds

`<name>_auto.set`, EEGLAB's flat layout of 2022: data (float32 µV), positions, every marker as
an event, and the ICA in EEGLAB's fields: `icaweights` (components × electrodes; sources =
`icaweights * icasphere * data`), `icasphere` (identity), `icawinv` (electrodes × components;
`data = icawinv * sources`), `icachansind`, `etc.ic_classification` (the ICLabel classes and
probabilities in EEGLAB's layout), `etc.removed_components`, `etc.preprocessing_json`.

## Limits

- A cluster is repaired when its mean energy is below about 4× the median; a distributed
  muscle burst is reduced, not removed.
- Sustained muscle and channel noise stay unless their electrode was interpolated.
- The evoked response is untouched (grand-average correlation 0.999 with the three
  researchers' data of the previous protocol); the single-trial variability of the global
  field power is 6–10 % lower than theirs, 12–19 % at 13–40 Hz.
- The rules were calibrated on 40 recordings of 32 electrodes, 11 minutes each. For other
  montages or lengths the rules run but their thresholds are untested.
