"""
Script #9 — Grand_Average_ERPs.

Uses Script #7's per-subject output to create grand average ERP waveforms:
  1. Specify the list of subjects to include (excludes subjects flagged in
     Script #6/#7 for excessive artifacts, >= rejection_threshold_pct)
  2. Grand average ERP waveforms from individual subject ERPs WITHOUT the
     low-pass filter applied (averages each subject's unfiltered condition
     evoked directly)
  3. Grand average ERP waveforms from individual subject ERPs WITH the
     low-pass filter applied (averages each subject's already-filtered
     condition evoked from Script #7 — the filter is applied once, per
     subject, in Script #7; Script #9 only pools across subjects)

Both grand-average sets (and their unrelated-minus-related difference
waves) are saved into the Grand_Average_ERPs folder for Script #10/#11.
"""

from __future__ import annotations

import os
from typing import Dict, List

import mne
import pandas as pd

from config import Config, DEFAULT_CONFIG
from analysis.utils_io import load_evoked_condition, save_evoked_set


def get_included_subjects(cfg: Config) -> List[str]:
    """Step 1 — subject list for the grand average: everyone in
    subject_summary.csv (written by run_subject_pipeline) who succeeded and
    was not flagged for excessive artifacts."""
    summary_path = os.path.join(cfg.grand_average_dir, "subject_summary.csv")
    summary = pd.read_csv(summary_path, dtype={"subject": str})
    included = summary[(summary["status"] == "ok") & (~summary["excluded"])]
    return included["subject"].tolist()


def build_grand_averages(cfg: Config = DEFAULT_CONFIG) -> Dict[str, mne.Evoked]:
    cfg.ensure_output_dirs()
    subjects = get_included_subjects(cfg)
    subject_dirs = {sid: cfg.subject_dir(sid) for sid in subjects}
    print(f"Grand average built from {len(subjects)} subject(s): {subjects}")

    if not subjects:
        raise RuntimeError(
            "No subjects passed QC — grand average cannot be computed. "
            "Check N400/EEG_ERP_Processing/Grand_Average_ERPs/subject_summary.csv "
            "for per-subject error details."
        )

    # --- 2. Grand average WITHOUT low-pass filter -------------------------------------
    related_unfiltered = load_evoked_condition(subject_dirs, "related")
    unrelated_unfiltered = load_evoked_condition(subject_dirs, "unrelated")

    grand_related = mne.grand_average(related_unfiltered)
    grand_unrelated = mne.grand_average(unrelated_unfiltered)
    grand_diff = mne.combine_evoked([grand_unrelated, grand_related], weights=[1, -1])

    # --- 3. Grand average WITH low-pass filter (subject-level filtering, pooled here) --
    related_filtered = load_evoked_condition(subject_dirs, "related_lp")
    unrelated_filtered = load_evoked_condition(subject_dirs, "unrelated_lp")

    grand_related_lp = mne.grand_average(related_filtered)
    grand_unrelated_lp = mne.grand_average(unrelated_filtered)
    grand_diff_lp = mne.combine_evoked([grand_unrelated_lp, grand_related_lp], weights=[1, -1])

    # --- Grand-averaged QC waveforms, needed by Script #10 ------------------------------
    grand_heog_raw = mne.grand_average(load_evoked_condition(subject_dirs, "heog_raw"))
    grand_heog_ica = mne.grand_average(load_evoked_condition(subject_dirs, "heog_ica"))
    grand_veog_raw = mne.grand_average(load_evoked_condition(subject_dirs, "veog_raw"))
    grand_veog_ica = mne.grand_average(load_evoked_condition(subject_dirs, "veog_ica"))

    grand_set = {
        "related": grand_related,
        "unrelated": grand_unrelated,
        "diff": grand_diff,
        "related_lp": grand_related_lp,
        "unrelated_lp": grand_unrelated_lp,
        "diff_lp": grand_diff_lp,
        "heog_raw": grand_heog_raw,
        "heog_ica": grand_heog_ica,
        "veog_raw": grand_veog_raw,
        "veog_ica": grand_veog_ica,
    }

    save_evoked_set(cfg.grand_average_dir, "grand_average", grand_set)

    return grand_set




if __name__ == "__main__":
    build_grand_averages()
