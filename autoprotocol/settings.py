"""Every value a user of the protocol may want to change.

Changing these values does not make the protocol manual: they are set once,
before the data are processed, and are the same for every recording.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass
class Settings:
    # ---- step 1: filtering
    #: mains frequency to notch, in Hz; 50 or 60 depending on the region. "auto"
    #: takes whichever of the two is in the spectrum, None applies no notch.
    line_freq: float | str | None = 50.0
    l_freq: float = 1.0                #: low cut-off, Hz. 1 Hz is recommended for the ICA
    h_freq: float = 40.0               #: high cut-off, Hz; 40 Hz as in the previous protocol
    h_trans_bandwidth: float = 1.0     #: width of the filter's transition band at the high edge, Hz: 1 Hz, as the
                                       #: previous protocol's filter (EEGLAB pop_eegfiltnew); MNE's default is 10 Hz at 40 Hz
    resample_hz: float | None = 250.0  #: sampling rate after step 1; None keeps the original
    montage: str = "standard_1005"     #: electrode positions, an MNE template montage

    # ---- step 2: problematic electrodes (judged in windows of seg_s seconds)
    seg_s: float = 1.0
    n_neighbours: int = 5              #: electrodes each electrode is compared with
    flat_range_uv: float = 0.1         #: a window with a smaller peak-to-peak range is flat
    flat_min_s: float = 5.0            #: flat for at least this long, in total
    fit_quiet_frac: float = 0.5        #: what the neighbours predict is fitted on the quietest part
    uncorrelated_r: float = 0.3        #: a window whose correlation with that prediction is lower is uncorrelated
    uncorrelated_min_frac: float = 0.2  #: uncorrelated in at least this fraction of the recording
    noisy_power: float = 1.0           #: a window with log10 power above the neighbours' is noisy ...
    noisy_r: float = 0.7               #: ... when its correlation with the prediction is below this
    noisy_min_frac: float = 0.2        #: noisy in at least this fraction of the recording
    white_ratio: float = 1.0           #: log10 by which the fall of power from 3-8 Hz to 25-40 Hz ...
    white_min_frac: float = 0.25       #: ... is smaller than the median electrode's, in this fraction of the windows
    interpolate_white_ocular: bool = False  #: whether the frontopolar electrodes are interpolated when only their spectrum is
                                           #: white-noise-like (usually muscle). They are kept by default: the ICA of step 4
                                           #: needs the blink topographies, which an interpolated electrode does not carry

    # ---- steps 3 and 5: transient removal (segments of seg_s seconds)
    outlier_rule: str = "gamma"        #: "gamma": fitted to the bulk of the energies; "lognormal": robust z of log energy
    outlier_alpha: float = 0.01        #: false alarms expected per recording under the fitted distribution
    outlier_min_ratio: float = 4.0     #: and at least this many times the median segment energy
    focal_ratio: float | None = 50.0   #: a segment is also flagged when one electrode has more than this many
                                       #: times the median electrode energy of the segment; None switches it off
    ocular_channels: tuple = ("Fp1", "Fp2")   #: define the ocular topographies (their sum and difference)
    ocular_share: float = 0.8          #: a segment with this share of its energy in the ocular topographies is an ocular event
    ocular_limit_quantile: float = 0.99  #: in an artifact segment, what lies in the ocular topographies is left up to
                                       #: this quantile of the ocular events' energy there
    max_gap_s: float = 1.0             #: flagged segments up to this far apart form one cluster
    pad_s: float = 0.5                 #: the correction fades out over this beyond each end of a cluster
    max_pcs: int = 12                  #: principal components a cluster may lose

    # ---- step 4: ICA
    eye_prob: float = 0.8              #: ICLabel eye probability above which a component is removed
    ica_random_state: int = 20261130
    ica_max_iter: int = 1000
    ica_fallback_window_s: float = 120.0   #: if no ocular component is found, the ICA is refitted on this long
                                           #: a stretch with the most ocular activity

    def as_dict(self):
        return asdict(self)

    def update(self, **values):
        """Change settings by keyword; names that do not exist are an error."""
        names = {f.name for f in fields(self)}
        for key, value in values.items():
            if key not in names:
                raise KeyError("unknown setting %r (choose from %s)" % (key, ", ".join(sorted(names))))
            setattr(self, key, value)
        return self
