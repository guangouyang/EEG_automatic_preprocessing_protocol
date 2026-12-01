# Every value a user may change

Print them with `python -m autoprotocol --raw-dir <folder> --show-settings`; change one with
`--set name=value`. Types: a number is read as a number, `None` switches a value off,
`True`/`False` are booleans.

## Step 1: filtering (`io.py`)

| name | default | meaning |
|---|---|---|
| `line_freq` | `50` | mains frequency to notch; `60` in 60-Hz regions, `"auto"` takes whichever of 50 and 60 Hz has the clearer peak, `None` applies no notch |
| `l_freq` | `1.0` | low cut-off, Hz; 1 Hz is recommended for the ICA |
| `h_freq` | `40.0` | high cut-off, Hz; 40 Hz as in the previous protocol |
| `h_trans_bandwidth` | `1.0` | width of the filter's transition band at the high edge, Hz; 1 Hz as the previous protocol's filter (MNE's default is 10 Hz at 40 Hz); the shape changes ICLabel's labels |
| `resample_hz` | `250` | sampling rate after step 1; `None` keeps the original |
| `montage` | `"standard_1005"` | electrode positions: an MNE template montage |

## Step 2: problematic electrodes (`electrodes.py`), judged in windows of `seg_s` seconds

| name | default | meaning |
|---|---|---|
| `seg_s` | `1.0` | window length for steps 2, 3 and 5 |
| `n_neighbours` | `5` | electrodes each electrode is compared with |
| `flat_range_uv` | `0.1` | a window with a smaller peak-to-peak range is flat |
| `flat_min_s` | `5.0` | flat for at least this long, in total |
| `fit_quiet_frac` | `0.5` | the neighbours' prediction is fitted on the quietest part of the recording |
| `uncorrelated_r` | `0.3` | a window with a lower correlation with the prediction is uncorrelated |
| `uncorrelated_min_frac` | `0.2` | uncorrelated in at least this fraction of the judged windows |
| `noisy_power` | `1.0` | log10 by which the power exceeds the neighbours' (1.0 = 10×) ... |
| `noisy_r` | `0.7` | ... with a correlation with the prediction below this |
| `noisy_min_frac` | `0.2` | noisy in at least this fraction of the judged windows |
| `white_ratio` | `1.0` | log10 by which the fall of power from 3–8 Hz to 25–40 Hz is smaller than the median electrode's |
| `white_min_frac` | `0.25` | in at least this fraction of the judged windows |
| `interpolate_white_ocular` | `False` | whether frontopolar electrodes are interpolated when only their spectrum is white; they are kept by default, the ICA needs the blinks |

## Steps 3 and 5: transient removal (`transients.py`)

| name | default | meaning |
|---|---|---|
| `outlier_rule` | `"gamma"` | `"gamma"`: fitted to the bulk of the energies; `"lognormal"`: robust z of the log energies |
| `outlier_alpha` | `0.01` | false alarms expected per recording under the fitted distribution |
| `outlier_min_ratio` | `4.0` | and at least this many times the median segment energy |
| `focal_ratio` | `50` | a segment is also flagged when one electrode has more than this many times the median electrode energy; `None` switches it off |
| `ocular_channels` | `("Fp1", "Fp2")` | define the ocular topographies (their sum and difference); on the command line: `--set ocular_channels=Fp1,Fp2` |
| `ocular_share` | `0.8` | a segment with this share of its energy in the ocular topographies is an ocular event |
| `ocular_limit_quantile` | `0.99` | in an artifact segment, what lies in the ocular topographies is left up to this quantile of the ocular events' energy there |
| `max_gap_s` | `1.0` | flagged segments up to this far apart form one cluster |
| `pad_s` | `0.5` | the correction fades out over this beyond each end of a cluster |
| `max_pcs` | `12` | principal components a cluster may lose |

## Step 4: ICA (`ica.py`)

| name | default | meaning |
|---|---|---|
| `eye_prob` | `0.8` | ICLabel eye probability above which a component is removed |
| `ica_random_state` | `20261130` | makes the decomposition reproducible |
| `ica_max_iter` | `1000` | maximum iterations of Picard |
| `ica_fallback_window_s` | `120.0` | if no ocular component is found, the ICA is refitted on this long a stretch with the most ocular activity |

## Command line (`__main__.py`)

| option | meaning |
|---|---|
| `--raw-dir` | folder with the recordings (every `.vhdr`, or those named) |
| `--out` | folder for the EEGLAB files (`<name>_auto.set`); empty: write none |
| `--qc` | folder for the tables, records and figures of the quality control |
| `--files`, `--codes`, `--sessions`, `--name-format` | which recordings; codes make names with `face_{}_{}.vhdr` by default |
| `--workers` | parallel processes; 3 on a desktop computer |
| `--set NAME=VALUE` | change a setting (repeatable) |
| `--suffix` | appended to a recording's name for its file (default `_auto`) |
| `--no-figures` | no ICA report and overview figure per recording |
| `--show-settings` | print every setting with its comment and exit |
| `--tables-only` | write the tables and the verification from the saved records, without processing |
