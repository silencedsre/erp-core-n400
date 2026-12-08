"""
ERP CORE N400 pipeline — global configuration.

This is the single place that knows about *paths*. Every other module takes
a `Config` instance (or uses `DEFAULT_CONFIG`) instead of hardcoding strings,
so the whole pipeline can be pointed at a different dataset/machine by
editing this file only.

"Going global" (multi-subject) means two things change relative to the
original single-subject notebook:
  1. Subject IDs are *discovered from disk* (real BIDS folders / real Excel
     parameter files) instead of being hardcoded as "001".
  2. Every per-subject artifact (raw, ICA, epochs, evokeds, plots) is written
     to a subject-specific subfolder so 40 subjects don't clobber one file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class Config:
    # --- Dataset location ----------------------------------------------
    bids_root: str = "./N400 Raw Data BIDS-Compatible/"
    task_name: str = "N400"

    # --- Per-subject Excel parameter files live here. Script #2 and #6  --
    # look for real files in this folder and fall back to hardcoded
    # defaults when a file (or a subject's row in it) is missing.
    param_dir: str = "./N400-specifics/EEG_ERP_Processing/"

    # --- Output roots (mirrors the ERP CORE folder layout) --------------
    output_root: str = "./N400/EEG_ERP_Processing/"

    # --- Channel configuration ------------------------------------------
    reref_channels: List[str] = field(default_factory=lambda: ["P9", "P10"])
    heog_pair: List[str] = field(default_factory=lambda: ["HEOG_left", "HEOG_right"])
    veog_pair: List[str] = field(default_factory=lambda: ["VEOG_lower", "FP2"])

    # --- Event codes (ERP CORE N400 codebook) ----------------------------
    prime_related_codes: List[int] = field(default_factory=lambda: [111, 112])
    prime_unrelated_codes: List[int] = field(default_factory=lambda: [121, 122])
    target_related_codes: List[int] = field(default_factory=lambda: [211, 212])
    target_unrelated_codes: List[int] = field(default_factory=lambda: [221, 222])
    correct_response: int = 201
    incorrect_response: int = 202

    monitor_delay_sec: float = 0.026
    resample_sfreq: float = 256.0

    rt_min_s: float = 0.200
    rt_max_s: float = 1.500

    # --- Epoch window -----------------------------------------------------
    epoch_tmin: float = -0.2
    epoch_tmax: float = 0.8
    baseline: tuple = (-0.2, 0.0)

    # --- Artifact rejection ------------------------------------------------
    rejection_threshold_pct: float = 25.0

    # --- Averaging / plotting ----------------------------------------------
    lowpass_hz: float = 20.0
    electrodes_of_interest: List[str] = field(default_factory=lambda: ["CPz", "Cz", "Pz"])
    ylim_uv: dict = field(default_factory=lambda: dict(eeg=[-10, 10]))

    # --- Fallback subject list, used only when subjects can't be
    # discovered from a real BIDS dataset on disk. -------------------------
    fallback_subjects: List[str] = field(default_factory=lambda: [f"{i:03d}" for i in range(1, 41)])

    # -----------------------------------------------------------------
    @property
    def stimulus_codes(self) -> List[int]:
        return (
            self.prime_related_codes + self.prime_unrelated_codes
            + self.target_related_codes + self.target_unrelated_codes
        )

    @property
    def codebook(self) -> List[int]:
        return self.stimulus_codes + [self.correct_response, self.incorrect_response]

    # --- Output subfolders (created on demand) -----------------------------
    @property
    def subject_derivatives_dir(self) -> str:
        return os.path.join(self.output_root, "Subject_Level")

    @property
    def grand_average_dir(self) -> str:
        return os.path.join(self.output_root, "Grand_Average_ERPs")

    def subject_dir(self, subject_id: str) -> str:
        d = os.path.join(self.subject_derivatives_dir, f"sub-{subject_id}")
        os.makedirs(d, exist_ok=True)
        return d

    def ensure_output_dirs(self) -> None:
        os.makedirs(self.subject_derivatives_dir, exist_ok=True)
        os.makedirs(self.grand_average_dir, exist_ok=True)

    # --- Subject discovery ("go global") -----------------------------------
    def discover_subjects(self) -> List[str]:
        """Return the real list of subjects found in `bids_root`.

        Falls back to `fallback_subjects` when the BIDS root doesn't exist
        or nothing can be parsed from it, so the pipeline still runs (e.g.
        in a dev/test environment without the raw dataset downloaded).
        """
        root = Path(self.bids_root)
        if not root.exists():
            return list(self.fallback_subjects)

        try:
            from mne_bids import get_entity_vals
            subjects = get_entity_vals(str(root), "subject")
            if subjects:
                return sorted(subjects)
        except Exception:
            pass

        # Fallback: parse "sub-XXX" folder names directly.
        found = sorted(
            p.name.split("-", 1)[1]
            for p in root.glob("sub-*")
            if p.is_dir() and "-" in p.name
        )
        return found if found else list(self.fallback_subjects)


DEFAULT_CONFIG = Config()
