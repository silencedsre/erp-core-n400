"""
Script #10 — Plot_Grand_Average_ERPs.

Uses Script #9's output to plot the grand average ERP waveforms and save
PDFs of the plots:
  1. Plotting parameters — baseline period, x-axis (ms) / y-axis (uV) scales
  2. Load the low-pass filtered grand average erpset created by Script #9
  3. Unrelated vs. related parent waveforms, electrodes of interest -> PDF
  4. Unrelated vs. related parent waveforms, all electrodes -> PDF
  5. Unrelated-minus-related difference wave, electrodes of interest -> PDF
  6. Difference wave, electrodes of interest, WITH the standard error of
     the mean across subjects (SEM band) -> PDF
  7. Difference wave, all electrodes -> PDF
  8. Parent (unrelated + related) ICA-corrected and uncorrected bipolar
     HEOG signals -> PDF
  9. Parent ICA-corrected monopolar VEOG + corrected bipolar VEOG -> PDF
"""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib.pyplot as plt
import mne
import numpy as np

from config import Config, DEFAULT_CONFIG
from analysis.script9_grand_average import get_included_subjects
from analysis.utils_io import load_evoked_condition, load_evoked_set


# --- 1. Plotting parameters ------------------------------------------------------------
PLOT_PARAMS = dict(
    baseline=(-0.2, 0.0),
    xlim_ms=(-200, 800),
    ylim_uv=dict(eeg=[-10, 10]),
)


def _save(fig, path: str) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_grand_averages(cfg: Config = DEFAULT_CONFIG) -> None:
    cfg.ensure_output_dirs()
    prefix = os.path.join(cfg.grand_average_dir, "GrandAverage")
    picks_of_interest = cfg.electrodes_of_interest
    ylim = PLOT_PARAMS["ylim_uv"]

    # --- 2. Load the low-pass filtered grand average erpset ----------------------------
    grand = load_evoked_set(cfg.grand_average_dir, "grand_average")

    # --- 3. Related vs. unrelated, electrodes of interest (negative-up) ---------------
    fig = mne.viz.plot_compare_evokeds(
        {"Related": grand["related_lp"], "Unrelated": grand["unrelated_lp"]},
        picks=picks_of_interest, combine="mean", ylim=ylim, invert_y=True, show=False,
    )
    _save(fig[0], f"{prefix}_N400_electrodes_of_interest.pdf")

    # --- 4. Related vs. unrelated, all electrodes ----------------------------------------
    fig = mne.viz.plot_compare_evokeds(
        {"Related": grand["related_lp"], "Unrelated": grand["unrelated_lp"]},
        picks="eeg", axes="topo", ylim=ylim, invert_y=True, show=False,
    )
    _save(fig[0], f"{prefix}_N400_all_electrodes.pdf")

    # --- 5. Difference wave, electrodes of interest --------------------------------------
    fig = mne.viz.plot_compare_evokeds(
        {"Unrelated - Related": grand["diff_lp"]},
        picks=picks_of_interest, combine="mean", ylim=ylim, invert_y=True, show=False,
    )
    _save(fig[0], f"{prefix}_N400_difference_electrodes_of_interest.pdf")

    # --- 6. Difference wave with SEM across subjects, electrodes of interest --------------
    subjects = get_included_subjects(cfg)
    subject_dirs = {sid: cfg.subject_dir(sid) for sid in subjects}
    diff_waves = load_evoked_condition(subject_dirs, "diff_lp")
    _plot_diff_with_sem(diff_waves, picks_of_interest, ylim,
                         f"{prefix}_N400_difference_electrodes_of_interest_SEM.pdf")

    # --- 7. Difference wave, all electrodes -----------------------------------------------
    fig = mne.viz.plot_compare_evokeds(
        {"Unrelated - Related": grand["diff_lp"]},
        picks="eeg", axes="topo", ylim=ylim, invert_y=True, show=False,
    )
    _save(fig[0], f"{prefix}_N400_difference_all_electrodes.pdf")

    # --- 8. Parent HEOG QC ------------------------------------------------------------------
    fig = mne.viz.plot_compare_evokeds(
        {"HEOG uncorrected": grand["heog_raw"], "HEOG ICA-corrected": grand["heog_ica"]},
        picks=["HEOG"], show=False,
    )
    _save(fig[0], f"{prefix}_HEOG_QC.pdf")

    # --- 9. Parent VEOG QC -------------------------------------------------------------------
    fig = mne.viz.plot_compare_evokeds(
        {"VEOG uncorrected": grand["veog_raw"], "VEOG ICA-corrected": grand["veog_ica"]},
        picks=["VEOG"], show=False,
    )
    _save(fig[0], f"{prefix}_VEOG_QC.pdf")


def _plot_diff_with_sem(diff_waves: List[mne.Evoked], picks: List[str], ylim: dict, out_path: str) -> None:
    """Grand-average difference wave +/- SEM across subjects, averaged over
    the electrodes of interest. mne.viz.plot_compare_evokeds can show a CI
    band from a list of Evoked, but the source document specifically asks
    for the SEM, so it's computed and plotted directly here."""
    if not diff_waves:
        return

    ch_idx = [diff_waves[0].ch_names.index(ch) for ch in picks if ch in diff_waves[0].ch_names]
    data = np.stack([ev.data[ch_idx].mean(axis=0) for ev in diff_waves])  # (n_subjects, n_times)
    data_uv = data * 1e6

    mean_wave = data_uv.mean(axis=0)
    sem_wave = data_uv.std(axis=0, ddof=1) / np.sqrt(data_uv.shape[0])
    times_ms = diff_waves[0].times * 1000

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(times_ms, mean_wave, color="black", label="Unrelated - Related")
    ax.fill_between(times_ms, mean_wave - sem_wave, mean_wave + sem_wave, alpha=0.3, color="gray", label="SEM")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude (\u03bcV)  [negative up]")
    if "eeg" in ylim:
        lo, hi = ylim["eeg"]
        ax.set_ylim(hi, lo)  # negative-up: invert Y axis (high value at bottom)
    ax.legend()
    ax.set_title(f"Grand average difference wave (n={data_uv.shape[0]}) \u00b1 SEM")
    _save(fig, out_path)


if __name__ == "__main__":
    plot_grand_averages()
