"""
Script #1 — Continuous EEG Preprocessing.

Turns the raw BIDS recording into a clean, correctly-referenced continuous
signal ready for ICA:
  1. Load raw BIDS EEG
  2. Shift stimulus event markers by +26 ms (measured LCD monitor delay;
     response events 201/202 are NOT shifted)
  3. Downsample 1024 Hz -> 256 Hz
  4. Resolve channel names case-insensitively (BIDS/EEGLAB exports vary)
  5. Create bipolar HEOG (= HEOG_left - HEOG_right) and VEOG (= VEOG_lower - FP2)
  6. Re-reference EEG to the average of P9 and P10
  7. Apply the standard 10-05 montage
  8. Remove DC offsets
  9. Apply a 0.1 Hz zero-phase Butterworth high-pass filter (order 2/pass)
"""

from __future__ import annotations

import numpy as np
import mne
from mne_bids import BIDSPath, read_raw_bids

from config import Config


def resolve_channel(raw: mne.io.BaseRaw, name: str) -> str:
    """Resolve a channel name case-insensitively."""
    target = name.casefold()
    match = next((ch for ch in raw.ch_names if ch.casefold() == target), None)
    if match is None:
        raise ValueError(f"Channel '{name}' not found. Available channels: {raw.ch_names}")
    return match


def preprocess_subject(subject_id: str, cfg: Config) -> mne.io.BaseRaw:
    """Run Script #1 for a single subject and return the preprocessed raw."""
    bids_path = BIDSPath(
        subject=subject_id,
        task=cfg.task_name,
        datatype="eeg",
        root=cfg.bids_root,
    )
    raw = read_raw_bids(bids_path, verbose=False)
    raw.load_data()

    # --- 2. Shift stimulus event markers by 26 ms ---------------------------
    events, event_id = mne.events_from_annotations(raw, verbose=False)
    shift_samples = int(round(cfg.monitor_delay_sec * raw.info["sfreq"]))
    is_stimulus = np.isin(events[:, 2], cfg.stimulus_codes)
    events[is_stimulus, 0] += shift_samples

    code_lookup = {v: k for k, v in event_id.items()}
    raw.set_annotations(
        mne.annotations_from_events(
            events,
            sfreq=raw.info["sfreq"],
            event_desc=code_lookup,
            orig_time=raw.info["meas_date"],
        )
    )

    # --- 3. Downsample --------------------------------------------------------
    raw.resample(cfg.resample_sfreq)

    # --- 4. Resolve channel names, --- 5. bipolar EOG ---------------------------
    heog_anode = resolve_channel(raw, cfg.heog_pair[0])
    heog_cathode = resolve_channel(raw, cfg.heog_pair[1])
    veog_anode = resolve_channel(raw, cfg.veog_pair[0])
    veog_cathode = resolve_channel(raw, cfg.veog_pair[1])
    reref_resolved = [resolve_channel(raw, ch) for ch in cfg.reref_channels]

    raw = mne.set_bipolar_reference(
        raw, anode=heog_anode, cathode=heog_cathode, ch_name="HEOG",
        drop_refs=False, copy=False,
    )
    raw = mne.set_bipolar_reference(
        raw, anode=veog_anode, cathode=veog_cathode, ch_name="VEOG",
        drop_refs=False, copy=False,
    )
    raw.set_channel_types({"HEOG": "eog", "VEOG": "eog"})

    # --- 6. Re-reference EEG to average of P9/P10 -------------------------------
    raw.set_eeg_reference(ref_channels=reref_resolved)

    # --- 7. Standard 10-05 montage -----------------------------------------------
    montage = mne.channels.make_standard_montage("standard_1005")
    raw.set_montage(montage, on_missing="warn", match_case=False, match_alias=True)

    # --- 8. Remove DC offsets -----------------------------------------------------
    raw._data -= raw._data.mean(axis=1, keepdims=True)

    # --- 9. 0.1 Hz high-pass Butterworth filter ------------------------------------
    raw.filter(
        l_freq=0.1, h_freq=None, method="iir",
        iir_params={"order": 2, "ftype": "butter"}, phase="zero",
    )

    return raw
