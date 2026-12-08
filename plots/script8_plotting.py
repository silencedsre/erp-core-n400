"""
Script #8 — Plotting.

Produces the per-subject result figures and ICA-correction QC plots from
Script #7's evoked set:
  1. Related vs. unrelated — electrodes of interest
  2. Related vs. unrelated — all electrodes (topo layout)
  3. Difference wave — electrodes of interest
  4. Difference wave — all electrodes (topo layout)
  5. QC — HEOG corrected vs. uncorrected (should show no residual artifact
     after correction)
  6. QC — VEOG corrected vs. uncorrected (should show no residual artifact
     and no unexpected polarity inversion above vs. below the eye)
"""

from __future__ import annotations

import os
from typing import Dict

import mne

from config import Config


def _savefig(fig, path: str) -> None:
    """Save with tight layout so Y-axis labels are never clipped."""
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")


def plot_subject(evoked_set: Dict[str, mne.Evoked], subject_id: str, subject_dir: str, cfg: Config) -> None:
    """Run Script #8 for a single subject; saves 6 PDFs into `subject_dir`.

    All ERP plots use the standard ERP convention: **negative-up** (invert_y=True),
    so the N400 appears as a visible upward peak in the 300–500 ms window.
    """
    prefix = os.path.join(subject_dir, f"sub-{subject_id}")
    ylim = cfg.ylim_uv
    picks_of_interest = cfg.electrodes_of_interest

    # --- 1. Related vs. unrelated — electrodes of interest (negative-up) ----------------
    fig = mne.viz.plot_compare_evokeds(
        {"Related": evoked_set["related_lp"], "Unrelated": evoked_set["unrelated_lp"]},
        picks=picks_of_interest, combine="mean", ylim=ylim, invert_y=True, show=False,
    )
    _savefig(fig[0], f"{prefix}_N400_electrodes_of_interest.pdf")

    # --- 2. Related vs. unrelated — all electrodes topo layout --------------------------
    fig = mne.viz.plot_compare_evokeds(
        {"Related": evoked_set["related_lp"], "Unrelated": evoked_set["unrelated_lp"]},
        picks="eeg", axes="topo", ylim=ylim, invert_y=True, show=False,
    )
    _savefig(fig[0], f"{prefix}_N400_all_electrodes.pdf")

    # --- 3. Difference wave — electrodes of interest ------------------------------------
    fig = mne.viz.plot_compare_evokeds(
        {"Unrelated - Related": evoked_set["diff_lp"]},
        picks=picks_of_interest, combine="mean", ylim=ylim, invert_y=True, show=False,
    )
    _savefig(fig[0], f"{prefix}_N400_difference_electrodes_of_interest.pdf")

    # --- 4. Difference wave — all electrodes topo layout --------------------------------
    fig = mne.viz.plot_compare_evokeds(
        {"Unrelated - Related": evoked_set["diff_lp"]},
        picks="eeg", axes="topo", ylim=ylim, invert_y=True, show=False,
    )
    _savefig(fig[0], f"{prefix}_N400_difference_all_electrodes.pdf")

    # --- 5 & 6. EOG QC — HEOG and VEOG (no invert_y; these are artifact channels) -------
    fig = mne.viz.plot_compare_evokeds(
        {"HEOG uncorrected": evoked_set["heog_raw"], "HEOG ICA-corrected": evoked_set["heog_ica"]},
        picks=["HEOG"], show=False,
    )
    _savefig(fig[0], f"{prefix}_HEOG_QC.pdf")

    fig = mne.viz.plot_compare_evokeds(
        {"VEOG uncorrected": evoked_set["veog_raw"], "VEOG ICA-corrected": evoked_set["veog_ica"]},
        picks=["VEOG"], show=False,
    )
    _savefig(fig[0], f"{prefix}_VEOG_QC.pdf")
