"""
Script #3-4 — ICA Decomposition & Correction.

  1. Estimate ICA only on Script #2's break/noise-annotated copy
  2. EEG channels only (HEOG/VEOG are bipolar combinations already in the
     EEG, not independent — excluded from the fit)
  3. Extended Infomax, 99% variance, fixed seed for reproducibility
  4. Fit, excluding BAD_ICA_prep spans from the fit only
  5. Visual inspection (topographies + time courses) — optional, off by
     default for a global/batch run; component topographies are always
     saved to a per-subject PDF for later review either way
  6. ICLabel classifies every component into brain / eye blink / muscle /
     heart / line noise / channel noise / other, each with a probability.
     Only "eye blink" is wired to automatic exclusion (>= 0.80 probability)
     — the other classes are logged, not excluded, matching the original
     ERP CORE scope (muscle/heart/line/channel noise are handled later at
     the epoch level instead, since they're less spatially isolable and
     over-removal risks discarding real neural signal)
  7. Ocular candidates below threshold are dropped
  8. Apply the fitted weights to Script #1's *original* continuous data
     (raw_ica was only ever used to fit; the correction is written back
     onto the full, un-annotated timeline)
  9. Recreate bipolar HEOG/VEOG from the corrected electrodes (originals
     kept, `drop_refs=False`, for before/after QC comparison)
  10. Reapply the 10-05 montage (bipolar channels have no single physical
      location, so montage must be restored to the plain EEG channels)
  11. Save the ICA solution and corrected continuous EEG to disk
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import mne
import numpy as np
import pandas as pd
from mne.preprocessing import ICA
from mne_icalabel import label_components

CLASS_THRESHOLDS = {
    "eye blink": 0.80,
    "muscle artifact": None,   # not acted on — flagged for epoch-level rejection instead
    "heart beat": None,
    "line noise": None,
    "channel noise": None,
}


def run_ica(
    raw: mne.io.BaseRaw,
    raw_ica: mne.io.BaseRaw,
    subject_id: str,
    subject_dir: str,
    interactive: bool = False,
) -> Tuple[mne.io.BaseRaw, ICA, Dict[str, List[int]]]:
    """Run Script #3-4 for a single subject.

    Returns (raw_corrected, ica, candidates_by_class).
    """
    raw_ica = raw_ica.copy()

    ica_picks = mne.pick_types(raw_ica.info, eeg=True, eog=False, meg=False)

    ica = ICA(
        n_components=0.99,
        method="infomax",
        fit_params={"extended": True},
        random_state=97,
    )
    ica.fit(raw_ica, picks=ica_picks, reject_by_annotation=True)

    if interactive:
        ica.plot_components()
        ica.plot_sources(raw_ica)

    # --- ICLabel classification -------------------------------------------------
    component_dict = label_components(raw_ica, ica, method="iclabel")
    labels = component_dict["labels"]
    probabilities = component_dict["y_pred_proba"]

    results = pd.DataFrame({
        "ICA_Component": np.arange(len(labels)),
        "ICLabel": labels,
        "Probability": probabilities,
    })
    results.to_csv(os.path.join(subject_dir, f"sub-{subject_id}_ICLabel.csv"), index=False)

    candidates_by_class = {
        cls: [i for i, label in enumerate(labels) if label.casefold() == cls]
        for cls in CLASS_THRESHOLDS
    }

    # --- Ocular candidate selection, threshold-gated ----------------------------
    eye_candidates = candidates_by_class["eye blink"]
    ocular_components = [i for i in eye_candidates if probabilities[i] >= CLASS_THRESHOLDS["eye blink"]]

    if ocular_components and interactive:
        ica.plot_components(picks=ocular_components)

    # Always save component topographies for later review, batch-safe.
    fig = ica.plot_components(show=False)
    figs = fig if isinstance(fig, list) else [fig]
    for i, f in enumerate(figs):
        f.savefig(os.path.join(subject_dir, f"sub-{subject_id}_ICA_components_{i}.pdf"))

    # --- Apply correction to Script #1's original continuous data ----------------
    raw_corrected = raw.copy()
    ica.exclude = ocular_components
    ica.apply(raw_corrected, exclude=ocular_components)

    # --- Recreate bipolar HEOG/VEOG from corrected electrodes ---------------------
    raw_corrected = mne.set_bipolar_reference(
        raw_corrected, anode="HEOG_left", cathode="HEOG_right", ch_name="HEOG_ica",
        drop_refs=False, copy=False,
    )
    raw_corrected.set_channel_types({"HEOG_ica": "eog"})

    raw_corrected = mne.set_bipolar_reference(
        raw_corrected, anode="VEOG_lower", cathode="FP2", ch_name="VEOG_ica",
        drop_refs=False, copy=False,
    )
    raw_corrected.set_channel_types({"VEOG_ica": "eog"})

    # --- Restore montage on the plain EEG channels ---------------------------------
    montage = mne.channels.make_standard_montage("standard_1005")
    raw_corrected.set_montage(montage, on_missing="warn", match_case=False, match_alias=True)

    # --- Save ICA solution and corrected continuous EEG -----------------------------
    ica.save(os.path.join(subject_dir, f"sub-{subject_id}_ICA-ica.fif"), overwrite=True)
    raw_corrected.save(
        os.path.join(subject_dir, f"sub-{subject_id}_ICA_corrected_raw.fif"), overwrite=True
    )

    return raw_corrected, ica, candidates_by_class
