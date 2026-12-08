"""
Script #2 — ICA Preparation.

Prepares continuous EEG for ICA by annotating spans that should NOT
influence the decomposition, while leaving genuine ocular artifacts
(blinks, horizontal eye movements) untouched so ICA can isolate them:
  1. Copy Script #1's output
  2. Detect inter-block breaks (gap >= 2.0 s between events), with a
     0.5 s safety buffer on each side
  3. Load subject-specific amplitude/window/step thresholds from
     ICA_Prep_Values_N400.xlsx (real file if present, else defaults)
  4. Select scalp EEG channels only (EOG excluded)
  5. Sliding-window scan: any window where an EEG channel exceeds the
     amplitude threshold is flagged
  6. Merge break + noisy sample masks into continuous time spans
  7. Annotate those spans "BAD_ICA_prep" so MNE skips them during fitting
     (they remain physically present in the data)
"""

from __future__ import annotations

import mne
import numpy as np

from config import Config
from preprocessing.param_loader import ParamLoader

DEFAULT_AMPTH_UV = 600.0
DEFAULT_WINDOW_MS = 500.0
DEFAULT_STEP_MS = 50.0


def detect_continuous_artifacts(raw: mne.io.BaseRaw, ampth_uv: float, win_ms: float,
                                 step_ms: float, picks) -> list[tuple[float, float]]:
    """Sliding-window scan; returns (start_s, end_s) spans exceeding `ampth_uv`."""
    sfreq = raw.info["sfreq"]
    data, times = raw.get_data(picks=picks, return_times=True)

    ampth_v = ampth_uv * 1e-6
    win_len = int(round(win_ms / 1000.0 * sfreq))
    step_len = int(round(step_ms / 1000.0 * sfreq))

    n_samples = data.shape[1]
    bad_mask = np.zeros(n_samples, dtype=bool)

    for start in range(0, n_samples - win_len + 1, step_len):
        end = start + win_len
        if np.any(np.abs(data[:, start:end]) > ampth_v):
            bad_mask[start:end] = True

    spans = []
    if bad_mask.any():
        diff = np.diff(bad_mask.astype(int))
        onsets = np.where(diff == 1)[0] + 1
        offsets = np.where(diff == -1)[0] + 1
        if bad_mask[0]:
            onsets = np.insert(onsets, 0, 0)
        if bad_mask[-1]:
            offsets = np.append(offsets, n_samples - 1)
        for on, off in zip(onsets, offsets):
            spans.append((times[on], times[off]))

    return spans


def prepare_for_ica(raw: mne.io.BaseRaw, subject_id: str, param_loader: ParamLoader) -> mne.io.BaseRaw:
    """Run Script #2 for a single subject and return the annotated copy used
    only to *estimate* ICA (never the object the correction is applied to)."""
    raw_ica = raw.copy()

    # --- Detect inter-block breaks -------------------------------------------
    events, _ = mne.events_from_annotations(raw_ica, verbose=False)
    sfreq = raw_ica.info["sfreq"]
    onsets_sec = events[:, 0] / sfreq
    gaps = np.diff(onsets_sec)

    break_idx = np.where(gaps >= 2.0)[0]
    break_segments = []
    for i in break_idx:
        start = onsets_sec[i] + 0.5
        end = onsets_sec[i + 1] - 0.5
        if end > start:
            break_segments.append((start, end))

    # --- Subject-specific thresholds, real xlsx with fallback defaults -------
    params = param_loader.load(
        "ICA_Prep_Values_N400.xlsx",
        subject_id,
        columns=["AmpthValue", "WindowValue", "StepValue"],
        defaults={
            "AmpthValue": DEFAULT_AMPTH_UV,
            "WindowValue": DEFAULT_WINDOW_MS,
            "StepValue": DEFAULT_STEP_MS,
        },
    )

    # --- Sliding-window artifact scan, EEG channels only ----------------------
    eeg_picks = mne.pick_types(raw_ica.info, eeg=True, eog=False)
    noisy_segments = detect_continuous_artifacts(
        raw_ica,
        ampth_uv=float(params["AmpthValue"]),
        win_ms=float(params["WindowValue"]),
        step_ms=float(params["StepValue"]),
        picks=eeg_picks,
    )

    # --- Combine + annotate ------------------------------------------------------
    all_bad_segments = break_segments + noisy_segments
    if all_bad_segments:
        onsets = [start for start, end in all_bad_segments]
        durations = [end - start for start, end in all_bad_segments]
        descriptions = ["BAD_ICA_prep"] * len(all_bad_segments)
        ica_annotations = mne.Annotations(
            onset=onsets, duration=durations, description=descriptions,
            orig_time=raw_ica.info["meas_date"],
        )
        raw_ica.set_annotations(raw_ica.annotations + ica_annotations)

    return raw_ica
