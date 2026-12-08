"""
Runs Scripts #1-8 for every subject in `cfg.discover_subjects()` (real
subjects found under `bids_root`, falling back to `cfg.fallback_subjects`
only when no real dataset is present).

One shared `ParamLoader` is used across all subjects so every Excel
parameter workbook is read from disk once, not once per subject.

Writes `subject_summary.csv` into the grand-average folder — subject IDs,
total-rejected-%, and an `excluded` flag (>= rejection_threshold_pct) —
which Script #9 reads to decide the grand-average subject list.
"""

from __future__ import annotations

import os
import traceback

import pandas as pd

from config import Config, DEFAULT_CONFIG
from preprocessing.param_loader import ParamLoader
from preprocessing.script1_preprocessing import preprocess_subject
from preprocessing.script2_ica_prep import prepare_for_ica
from preprocessing.script3_4_ica import run_ica
from preprocessing.script5_epoching import epoch_subject
from preprocessing.script6_artifact_rejection import reject_artifacts
from analysis.script7_averaging import average_subject
from plots.script8_plotting import plot_subject


def run_subject(subject_id: str, cfg: Config, param_loader: ParamLoader) -> dict:
    """Run the full single-subject pipeline (Scripts #1-8). Returns a
    summary row; never raises — failures are captured in the row instead,
    so one bad subject doesn't stop a multi-subject batch run."""
    subject_dir = cfg.subject_dir(subject_id)
    try:
        raw = preprocess_subject(subject_id, cfg)
        raw_ica = prepare_for_ica(raw, subject_id, param_loader)
        raw_corrected, ica, candidates_by_class = run_ica(raw, raw_ica, subject_id, subject_dir)
        epochs = epoch_subject(raw_corrected, cfg)
        epochs, per_bin_rejected_pct, total_rejected_pct = reject_artifacts(
            epochs, subject_id, param_loader, cfg
        )
        epochs.metadata.to_csv(
            os.path.join(subject_dir, f"sub-{subject_id}_rejection_summary.csv"), index=False
        )

        evoked_set = average_subject(epochs, subject_id, subject_dir, cfg)
        plot_subject(evoked_set, subject_id, subject_dir, cfg)

        excluded = total_rejected_pct >= cfg.rejection_threshold_pct
        return {
            "subject": subject_id,
            "total_rejected_pct": total_rejected_pct,
            "excluded": excluded,
            "n_ocular_components": len(ica.exclude),
            "status": "ok",
            "error": "",
        }
    except Exception as exc:  # noqa: BLE001 — batch run must survive per-subject failures
        return {
            "subject": subject_id,
            "total_rejected_pct": float("nan"),
            "excluded": True,
            "n_ocular_components": float("nan"),
            "status": "failed",
            "error": f"{exc}\n{traceback.format_exc()}",
        }


def run_all_subjects(cfg: Config = DEFAULT_CONFIG) -> pd.DataFrame:
    cfg.ensure_output_dirs()
    param_loader = ParamLoader(cfg.param_dir)
    subjects = cfg.discover_subjects()

    print(f"Discovered {len(subjects)} subject(s): {subjects}")

    rows = [run_subject(sid, cfg, param_loader) for sid in subjects]
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(cfg.grand_average_dir, "subject_summary.csv"), index=False)

    n_ok = (summary["status"] == "ok").sum()
    n_excluded = summary["excluded"].sum()
    print(f"Subjects processed: {n_ok}/{len(summary)} succeeded, {n_excluded} excluded from grand average.")

    return summary


if __name__ == "__main__":
    run_all_subjects()
