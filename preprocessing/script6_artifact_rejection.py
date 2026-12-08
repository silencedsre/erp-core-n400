"""
Script #6 — Artifact Rejection.

Interpolates flagged channels, then flags individual epochs using five
detectors tailored to each subject from ERP CORE's parameter Excel files:
  1. SVT C.R.A.P. (Simple Voltage Threshold on all scalp EEG channels)
  2. MW C.R.A.P. (Moving-Window Peak-to-Peak on all scalp EEG channels)
  3. MW Blinks (Moving-Window Peak-to-Peak on non-ICA-corrected VEOG during
     stimulus presentation window)
  4. Step-Like HEOG Stim Pres (Step-like algorithm on non-ICA-corrected HEOG
     during stimulus presentation window)
  5. Step-Like HEOG Full (Step-like algorithm on ICA-corrected HEOG across
     the whole epoch)

A subject with >= 25% of trials rejected is flagged for exclusion from the
grand average (Script #9 reads this flag).
"""

from __future__ import annotations

from typing import Optional, Tuple

import mne
import numpy as np
import pandas as pd

from config import Config
from preprocessing.param_loader import ParamLoader

IGNORE_CHANNELS = ["HEOG", "VEOG", "HEOG_ica", "VEOG_ica"]


def simple_voltage_threshold(
    data: np.ndarray,
    ampth_uv: float,
    time_window: Optional[Tuple[float, float]] = None,
    times: Optional[np.ndarray] = None,
) -> np.ndarray:
    """data: (n_epochs, n_channels, n_times) -> one flag per epoch."""
    if time_window is not None and times is not None:
        mask = (times >= time_window[0]) & (times <= time_window[1])
        data = data[:, :, mask]
    return np.any(np.abs(data) > ampth_uv * 1e-6, axis=(1, 2))


def moving_window_p2p(
    data: np.ndarray,
    win_ms: float,
    step_ms: float,
    threshold_uv: float,
    sfreq: float,
    time_window: Optional[Tuple[float, float]] = None,
    times: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Moving-window peak-to-peak amplitude detector."""
    if time_window is not None and times is not None:
        mask = (times >= time_window[0]) & (times <= time_window[1])
        data = data[:, :, mask]

    win_len = max(1, int(round(win_ms / 1000.0 * sfreq)))
    step_len = max(1, int(round(step_ms / 1000.0 * sfreq)))
    n_times = data.shape[-1]
    flagged = np.zeros(data.shape[0], dtype=bool)

    if win_len > n_times:
        p2p = data.max(axis=-1) - data.min(axis=-1)
        return np.any(p2p > threshold_uv * 1e-6, axis=1)

    for start in range(0, n_times - win_len + 1, step_len):
        window = data[:, :, start:start + win_len]
        p2p = window.max(axis=-1) - window.min(axis=-1)
        flagged |= np.any(p2p > threshold_uv * 1e-6, axis=1)

    return flagged


def step_like(
    data: np.ndarray,
    win_ms: float,
    step_ms: float,
    threshold_uv: float,
    sfreq: float,
    time_window: Optional[Tuple[float, float]] = None,
    times: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Step-like (first-half vs. second-half mean) artifact detector."""
    if time_window is not None and times is not None:
        mask = (times >= time_window[0]) & (times <= time_window[1])
        data = data[:, :, mask]

    win_len = max(2, int(round(win_ms / 1000.0 * sfreq)))
    step_len = max(1, int(round(step_ms / 1000.0 * sfreq)))
    half = win_len // 2
    n_times = data.shape[-1]
    flagged = np.zeros(data.shape[0], dtype=bool)

    if win_len > n_times:
        return flagged

    for start in range(0, n_times - win_len + 1, step_len):
        first_half = data[:, :, start:start + half].mean(axis=-1)
        second_half = data[:, :, start + half:start + win_len].mean(axis=-1)
        flagged |= np.any(np.abs(second_half - first_half) > threshold_uv * 1e-6, axis=1)

    return flagged


def reject_artifacts(
    epochs: mne.Epochs, subject_id: str, param_loader: ParamLoader, cfg: Config
) -> Tuple[mne.Epochs, pd.DataFrame, float]:
    """Run Script #6 for a single subject using subject-specific parameters.

    Returns (epochs, per_bin_rejected_pct, total_rejected_pct).
    """
    sfreq = epochs.info["sfreq"]
    epoch_times = epochs.times

    # --- Channels to interpolate --------------------------------------------------
    interp_params = param_loader.load(
        "Interpolate_Channels_N400.xlsx",
        subject_id,
        columns=["Channels"],
        defaults={"Channels": ""},
    )
    raw_ch_str = (
        str(interp_params.get("Channels", ""))
        .replace("*", " ")
        .replace(",", " ")
        .strip()
    )
    if raw_ch_str.lower() in {"none", "nan", ""}:
        interpolate_channels = []
    else:
        interpolate_channels = [ch.strip() for ch in raw_ch_str.split() if ch.strip()]

    # Match against epochs channel names (case-insensitively)
    bads_to_interp = []
    for ch in interpolate_channels:
        if ch in IGNORE_CHANNELS:
            continue
        match = next((c for c in epochs.ch_names if c.casefold() == ch.casefold()), None)
        if match and match in epochs.info["ch_names"]:
            bads_to_interp.append(match)

    if bads_to_interp:
        epochs.info["bads"] = bads_to_interp
        epochs.interpolate_bads(reset_bads=True)

    eeg_picks = mne.pick_types(epochs.info, eeg=True, eog=False)
    eeg_data = epochs.get_data(picks=eeg_picks)
    veog_raw = epochs.get_data(picks=["VEOG"])
    heog_raw = epochs.get_data(picks=["HEOG"])
    heog_ica = epochs.get_data(picks=["HEOG_ica"])

    # --- 1. Simple voltage threshold, C.R.A.P. (all EEG channels) -----------------
    svt = param_loader.load(
        "AR_Parameters_for_SVT_CRAP_N400.xlsx",
        subject_id,
        columns=["AmpthValue", "WindowStartValue", "WindowEndValue"],
        defaults={
            "AmpthValue": 100.0,
            "WindowStartValue": cfg.epoch_tmin * 1000.0,
            "WindowEndValue": cfg.epoch_tmax * 1000.0,
        },
    )
    svt_twin = (float(svt["WindowStartValue"]) / 1000.0, float(svt["WindowEndValue"]) / 1000.0)
    bad_crap_svt = simple_voltage_threshold(
        eeg_data, ampth_uv=float(svt["AmpthValue"]), time_window=svt_twin, times=epoch_times
    )

    # --- 2. Moving-window p2p, C.R.A.P. (all EEG channels) -----------------------
    mwcrap = param_loader.load(
        "AR_Parameters_for_MW_CRAP_N400.xlsx",
        subject_id,
        columns=["WindowValue", "StepValue", "ThresholdValue", "WindowStartValue", "WindowEndValue"],
        defaults={
            "WindowValue": 500.0,
            "StepValue": 100.0,
            "ThresholdValue": 160.0,
            "WindowStartValue": cfg.epoch_tmin * 1000.0,
            "WindowEndValue": cfg.epoch_tmax * 1000.0,
        },
    )
    mwcrap_twin = (float(mwcrap["WindowStartValue"]) / 1000.0, float(mwcrap["WindowEndValue"]) / 1000.0)
    bad_crap_mw = moving_window_p2p(
        eeg_data,
        win_ms=float(mwcrap["WindowValue"]),
        step_ms=float(mwcrap["StepValue"]),
        threshold_uv=float(mwcrap["ThresholdValue"]),
        sfreq=sfreq,
        time_window=mwcrap_twin,
        times=epoch_times,
    )

    # --- 3. Moving-window p2p, non-ICA VEOG (Blinks at stimulus onset) -------------
    mwblinks = param_loader.load(
        "AR_Parameters_for_MW_Blinks_N400.xlsx",
        subject_id,
        columns=["WindowValue", "StepValue", "ThresholdValue", "WindowStartValue", "WindowEndValue"],
        defaults={
            "WindowValue": 175.0,
            "StepValue": 10.0,
            "ThresholdValue": 150.0,
            "WindowStartValue": -200.0,
            "WindowEndValue": 225.0,
        },
    )
    mwblinks_twin = (float(mwblinks["WindowStartValue"]) / 1000.0, float(mwblinks["WindowEndValue"]) / 1000.0)
    bad_blink = moving_window_p2p(
        veog_raw,
        win_ms=float(mwblinks["WindowValue"]),
        step_ms=float(mwblinks["StepValue"]),
        threshold_uv=float(mwblinks["ThresholdValue"]),
        sfreq=sfreq,
        time_window=mwblinks_twin,
        times=epoch_times,
    )

    # --- 4. Step-like, non-ICA HEOG, stimulus-presentation window ------------------
    slstim = param_loader.load(
        "AR_Parameters_for_SL_HEOG_Stim_Pres_N400.xlsx",
        subject_id,
        columns=["WindowValue", "StepValue", "ThresholdValue", "WindowStartValue", "WindowEndValue"],
        defaults={
            "WindowValue": 100.0,
            "StepValue": 10.0,
            "ThresholdValue": 32.0,
            "WindowStartValue": -200.0,
            "WindowEndValue": 250.0,
        },
    )
    slstim_twin = (float(slstim["WindowStartValue"]) / 1000.0, float(slstim["WindowEndValue"]) / 1000.0)
    bad_heog_step_stimpres = step_like(
        heog_raw,
        win_ms=float(slstim["WindowValue"]),
        step_ms=float(slstim["StepValue"]),
        threshold_uv=float(slstim["ThresholdValue"]),
        sfreq=sfreq,
        time_window=slstim_twin,
        times=epoch_times,
    )

    # --- 5. Step-like, ICA HEOG, whole epoch -------------------------------------
    slfull = param_loader.load(
        "AR_Parameters_for_SL_HEOG_N400.xlsx",
        subject_id,
        columns=["WindowValue", "StepValue", "ThresholdValue", "WindowStartValue", "WindowEndValue"],
        defaults={
            "WindowValue": 100.0,
            "StepValue": 10.0,
            "ThresholdValue": 64.0,
            "WindowStartValue": cfg.epoch_tmin * 1000.0,
            "WindowEndValue": cfg.epoch_tmax * 1000.0,
        },
    )
    slfull_twin = (float(slfull["WindowStartValue"]) / 1000.0, float(slfull["WindowEndValue"]) / 1000.0)
    bad_heog_step_full = step_like(
        heog_ica,
        win_ms=float(slfull["WindowValue"]),
        step_ms=float(slfull["StepValue"]),
        threshold_uv=float(slfull["ThresholdValue"]),
        sfreq=sfreq,
        time_window=slfull_twin,
        times=epoch_times,
    )

    epochs.metadata["rejected"] = (
        bad_crap_svt
        | bad_crap_mw
        | bad_blink
        | bad_heog_step_stimpres
        | bad_heog_step_full
    )

    total_rejected_pct = float(epochs.metadata["rejected"].mean() * 100)
    per_bin_rejected_pct = (
        epochs.metadata.groupby(["is_related", "is_unrelated", "is_target"])["rejected"].mean() * 100
    )

    return epochs, per_bin_rejected_pct, total_rejected_pct
