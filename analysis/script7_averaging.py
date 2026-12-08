"""
Script #7 — Averaging.

Builds the condition-wise evoked (ERP) waveforms and the difference wave
used for the N400 effect, from Script #6's cleaned, flagged epochs.

Separate averages are built per condition, using only epochs not flagged
in Script #6. A 20 Hz, zero-phase Butterworth low-pass (order 8, ~48 dB/oct)
is applied to the *averaged* waveforms only — never the single-trial
epochs — matching ERP CORE's use for plotting and peak/latency measurement.
The unrelated-minus-related difference wave is computed from the filtered
averages.

Going global: this is also where every per-subject evoked that Scripts
#9-#11 will need gets saved to disk — both the unfiltered and the
filtered condition averages, plus the HEOG/VEOG QC evokeds that used to
be computed inline in Script #8's plotting cell. Script #9 explicitly asks
for grand averages "without low-pass filter" and "with low-pass filter",
so both must survive past this step.
"""

from __future__ import annotations

import os
from typing import Dict

import mne

from config import Config
from analysis.utils_io import save_evoked_set


def average_subject(epochs: mne.Epochs, subject_id: str, subject_dir: str, cfg: Config) -> Dict[str, mne.Evoked]:
    """Run Script #7 for a single subject. Returns and saves a dict of
    named Evoked objects (the per-subject "erpset")."""
    clean = epochs[~epochs.metadata["rejected"].values]

    evoked_related = clean[clean.metadata["is_related"] & clean.metadata["correct_response"]].average()
    evoked_unrelated = clean[clean.metadata["is_unrelated"] & clean.metadata["correct_response"]].average()

    iir_params = dict(order=8, ftype="butter")
    evoked_related_lp = evoked_related.copy().filter(
        l_freq=None, h_freq=cfg.lowpass_hz, method="iir", iir_params=iir_params, phase="zero"
    )
    evoked_unrelated_lp = evoked_unrelated.copy().filter(
        l_freq=None, h_freq=cfg.lowpass_hz, method="iir", iir_params=iir_params, phase="zero"
    )

    evoked_diff = mne.combine_evoked([evoked_unrelated, evoked_related], weights=[1, -1])
    evoked_diff_lp = mne.combine_evoked([evoked_unrelated_lp, evoked_related_lp], weights=[1, -1])

    # --- QC evokeds (ICA-corrected vs. uncorrected HEOG/VEOG) -------------------------
    # Moved here from Script #8 so they get saved once per subject and can be
    # grand-averaged by Script #10, instead of being recomputed only for one plot.
    evoked_heog_raw = clean.copy().average(picks=["HEOG"])
    evoked_heog_ica = clean.copy().average(picks=["HEOG_ica"])
    evoked_heog_ica.rename_channels({"HEOG_ica": "HEOG"})

    evoked_veog_raw = clean.copy().average(picks=["VEOG"])
    evoked_veog_ica = clean.copy().average(picks=["VEOG_ica"])
    evoked_veog_ica.rename_channels({"VEOG_ica": "VEOG"})

    for ev in (evoked_heog_raw, evoked_heog_ica, evoked_veog_raw, evoked_veog_ica):
        ev.set_channel_types({ev.ch_names[0]: "ecog"})

    evoked_set = {
        "related": evoked_related,
        "unrelated": evoked_unrelated,
        "diff": evoked_diff,
        "related_lp": evoked_related_lp,
        "unrelated_lp": evoked_unrelated_lp,
        "diff_lp": evoked_diff_lp,
        "heog_raw": evoked_heog_raw,
        "heog_ica": evoked_heog_ica,
        "veog_raw": evoked_veog_raw,
        "veog_ica": evoked_veog_ica,
    }

    save_evoked_set(subject_dir, subject_id, evoked_set)
    return evoked_set
