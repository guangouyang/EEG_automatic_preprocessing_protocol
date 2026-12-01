"""Automatic EEG preprocessing: the protocol of Ouyang and Li (STAR Protocols
2025, 6, 103682) without the manual decisions.

Steps, per recording (see pipeline.py):

1. notch at the mains frequency, band-pass 1-40 Hz            io.py
2. problematic electrodes detected and interpolated            electrodes.py
   average reference
3. first transient removal, ocular artifacts protected          transients.py
4. ICA and ICLabel, ocular components removed                  ica.py
5. second transient removal                                   transients.py
6. EEGLAB file                                                 io.py

Every value a user may want to change is in settings.Settings.  The command
line is __main__.py (``python -m autoprotocol --help``), the figures of the
quality control qc.py, and the comparison of the ERPs erp.py
(``python -m autoprotocol.erp --help``).

Readers of a recording have to specify the mains frequency of their data
(`line_freq`, 50 or 60 Hz) and the band-pass range (`l_freq`, `h_freq`); a
lower edge of 1 Hz is recommended, because the ICA of step 4 needs it.
"""
