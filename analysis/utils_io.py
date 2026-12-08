"""
Shared save/load helpers for evoked (ERP) data.

Script #7 writes one "erpset" per subject containing several named Evoked
objects (parent waveforms + QC waveforms, filtered and unfiltered). Scripts
#9-#11 read those erpsets back in to build grand averages. Centralizing the
naming convention here keeps writer and reader from drifting apart.

mne.write_evokeds() requires all Evoked objects in a file to have the same
channel layout.  To accommodate:
  • Multi-channel EEG evokeds  → sub-{id}_N400-ave.fif
  • Single-channel HEOG QC     → sub-{id}_N400_heog-ave.fif
  • Single-channel VEOG QC     → sub-{id}_N400_veog-ave.fif
"""

from __future__ import annotations

import os
from typing import Dict, List

import mne

# Map each QC condition name to its file "tag"
_QC_FILE_TAG: Dict[str, str] = {
    "heog_raw": "heog",
    "heog_ica": "heog",
    "veog_raw": "veog",
    "veog_ica": "veog",
}


def _erp_path(subject_dir: str, subject_id: str) -> str:
    return os.path.join(subject_dir, f"sub-{subject_id}_N400-ave.fif")


def _qc_path(subject_dir: str, subject_id: str, tag: str) -> str:
    return os.path.join(subject_dir, f"sub-{subject_id}_N400_{tag}-ave.fif")


# Backwards-compat alias
def evoked_set_path(subject_dir: str, subject_id: str) -> str:
    return _erp_path(subject_dir, subject_id)


def save_evoked_set(subject_dir: str, subject_id: str, evokeds: Dict[str, mne.Evoked]) -> str:
    """Save a dict of {name: Evoked} split across multiple -ave.fif files so
    that each file contains only evokeds with a matching channel layout.
    Returns the path of the primary ERP file."""

    # Bucket evokeds by their file destination
    buckets: Dict[str, List[mne.Evoked]] = {}
    for name, ev in evokeds.items():
        ev = ev.copy()
        ev.comment = name
        tag = _QC_FILE_TAG.get(name, "erp")
        buckets.setdefault(tag, []).append(ev)

    for tag, evs in buckets.items():
        if tag == "erp":
            path = _erp_path(subject_dir, subject_id)
        else:
            path = _qc_path(subject_dir, subject_id, tag)
        mne.write_evokeds(path, evs, overwrite=True)

    return _erp_path(subject_dir, subject_id)


def load_evoked_set(subject_dir: str, subject_id: str) -> Dict[str, mne.Evoked]:
    """Load ERP + all QC evoked files for a subject into one dict."""
    result: Dict[str, mne.Evoked] = {}

    # ERP file
    erp_path = _erp_path(subject_dir, subject_id)
    if os.path.exists(erp_path):
        for ev in mne.read_evokeds(erp_path, verbose=False):
            result[ev.comment] = ev

    # QC files (one per tag)
    for tag in set(_QC_FILE_TAG.values()):
        qc_path = _qc_path(subject_dir, subject_id, tag)
        if os.path.exists(qc_path):
            for ev in mne.read_evokeds(qc_path, verbose=False):
                result[ev.comment] = ev

    return result


def load_evoked_condition(subject_dirs: Dict[str, str], condition: str) -> List[mne.Evoked]:
    """Load a single named condition (e.g. "unrelated_lp") across many
    subjects, skipping subjects whose erpset or condition is missing."""
    out = []
    for subject_id, subject_dir in subject_dirs.items():
        try:
            evoked_set = load_evoked_set(subject_dir, subject_id)
        except (FileNotFoundError, OSError):
            continue
        if condition in evoked_set:
            out.append(evoked_set[condition])
    return out
