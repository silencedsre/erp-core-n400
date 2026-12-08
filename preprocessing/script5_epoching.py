"""
Script #5 — Event List, RT-Gated Binning & Epoching.

Turns Script #3-4's ICA-corrected continuous EEG into target-locked,
baseline-corrected epochs, using ERP CORE's behavioral-response gating.

Bin logic: ERPLAB's Binlister tags each event with every bin it qualifies
for (many-to-many). MNE's `event_id` only allows one label per epoch, so
bins are stored as boolean columns in `epochs.metadata`
(`is_related`, `is_unrelated`, `is_target`, `correct_response`) instead.

RT gate: a trial counts as correct only if response code 201 lands
200-1500 ms after stimulus onset (<200 ms = guess, >1500 ms = disengaged).

Targets only: this paradigm collects a response only on the target word,
so only targets are epoched — primes can never satisfy `correct_response`
and the N400 itself is target-locked.
"""

from __future__ import annotations

import mne
import numpy as np
import pandas as pd

from config import Config


def build_event_id_map(raw: mne.io.BaseRaw, codebook) -> dict:
    """Map annotation descriptions ('stimulus/111') to numeric codes,
    restricted to codes present in `codebook`. Needed explicitly — without
    it, events_from_annotations() invents its own arbitrary IDs."""
    descriptions = sorted(set(raw.annotations.description))
    code_of = lambda desc: int(desc.rsplit("/", 1)[-1])
    return {d: code_of(d) for d in descriptions if code_of(d) in codebook}


def build_bin_metadata(events: np.ndarray, sfreq: float, cfg: Config) -> pd.DataFrame:
    """One row per stimulus event, with boolean bin-membership columns —
    equivalent to ERPLAB's Binlister output as DataFrame columns."""
    stim_idx = np.where(np.isin(events[:, 2], cfg.stimulus_codes))[0]
    if len(stim_idx) == 0:
        raise ValueError(
            "No stimulus events matched — check event_id_map against "
            "raw.annotations.description."
        )

    rt_min = int(round(cfg.rt_min_s * sfreq))
    rt_max = int(round(cfg.rt_max_s * sfreq))

    related_codes = cfg.prime_related_codes + cfg.target_related_codes
    unrelated_codes = cfg.prime_unrelated_codes + cfg.target_unrelated_codes
    target_codes = cfg.target_related_codes + cfg.target_unrelated_codes

    rows = []
    for i in stim_idx:
        onset, code = events[i, 0], events[i, 2]
        window = events[(events[:, 0] > onset + rt_min) & (events[:, 0] <= onset + rt_max)]
        rows.append({
            "sample": onset,
            "code": code,
            "is_related": code in related_codes,
            "is_unrelated": code in unrelated_codes,
            "is_target": code in target_codes,
            "correct_response": bool(np.any(window[:, 2] == cfg.correct_response)),
        })
    return pd.DataFrame(rows)


def epoch_subject(raw_corrected: mne.io.BaseRaw, cfg: Config) -> mne.Epochs:
    """Run Script #5 for a single subject and return target-locked,
    baseline-corrected epochs with per-trial metadata."""
    event_id_map = build_event_id_map(raw_corrected, cfg.codebook)
    events, _ = mne.events_from_annotations(raw_corrected, event_id=event_id_map, verbose=False)
    sfreq = raw_corrected.info["sfreq"]

    bin_metadata = build_bin_metadata(events, sfreq, cfg)

    # Restrict to targets — primes have no response, can't pass the RT gate.
    target_metadata = bin_metadata[bin_metadata["is_target"]].reset_index(drop=True)
    target_codes = cfg.target_related_codes + cfg.target_unrelated_codes
    target_event_ids = {d: c for d, c in event_id_map.items() if c in target_codes}
    target_events = events[np.isin(events[:, 2], list(target_event_ids.values()))]

    assert len(target_events) == len(target_metadata), (
        f"Row mismatch: target_events={len(target_events)}, "
        f"target_metadata={len(target_metadata)} — check for duplicate or "
        f"reordered events before epoching."
    )

    epochs = mne.Epochs(
        raw_corrected,
        target_events,
        event_id=target_event_ids,
        tmin=cfg.epoch_tmin,
        tmax=cfg.epoch_tmax,
        baseline=cfg.baseline,
        metadata=target_metadata,
        preload=True,
        reject_by_annotation=False,
    )
    return epochs
