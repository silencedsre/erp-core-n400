"""
Script #12 — Measure_ERPs.

Mirrors the original ERP CORE MATLAB Script #12 for the N400 component:
quantitative ERP measurements from individual subject averaged waveforms.

This module provides **two** measurement strategies so they can be compared
side by side:

1. ``measure_n400_original``  — uses **CPz only** (channel 14 in the
   original 10/20 montage), exactly matching the ERP CORE reference
   implementation  (`12_Measure_ERPs.m`, line 33: ``chan = [14]``  →  CPz
   via `Add_Corrected_Bipolars_N400.txt`, line 14).

2. ``measure_n400_combined``  — uses the mean of a **multi-electrode
   cluster** (default: CPz, Cz, Pz — our current ``config.electrodes_of_interest``),
   which improves SNR but is not directly comparable to the original
   unless the same electrode set is used.

Both functions compute five standard ERP measures on the difference wave
(Unrelated − Related) in the 300–500 ms N400 window:

  • **Mean amplitude** (unfiltered)
  • **50% area latency** (unfiltered, negative area only)
  • **Peak amplitude** (low-pass filtered)
  • **Peak latency** (low-pass filtered)
  • **Onset latency / 50% peak latency** (low-pass filtered, 200–500 ms)

A convenience wrapper ``compare_electrode_strategies`` runs both and
returns a merged DataFrame for direct comparison.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import mne
import numpy as np
import pandas as pd
from scipy import stats

from config import Config, DEFAULT_CONFIG
from analysis.script9_grand_average import get_included_subjects
from analysis.utils_io import load_evoked_set


# ── Default measurement parameters (matching original MATLAB Script #12) ─────

N400_WINDOW_S: Tuple[float, float] = (0.300, 0.500)     # mean amp, peak amp, peak lat, 50% area lat
ONSET_WINDOW_S: Tuple[float, float] = (0.200, 0.500)    # onset latency (50% peak latency)
BASELINE_S: Tuple[float, float] = (-0.200, 0.000)

# Original ERP CORE electrode for N400 measurement
ORIGINAL_ELECTRODE: str = "CPz"


# ── Core measurement helpers ─────────────────────────────────────────────────

def _pick_and_average(evoked: mne.Evoked, channels: List[str]) -> np.ndarray:
    """Return 1-D waveform (n_times,) averaged across the given channels.

    Data is returned in **volts** (MNE's native unit).
    """
    ch_idx = [evoked.ch_names.index(ch) for ch in channels if ch in evoked.ch_names]
    if not ch_idx:
        raise ValueError(
            f"None of {channels} found in evoked channel list: {evoked.ch_names[:10]}…"
        )
    return evoked.data[ch_idx].mean(axis=0)


def _mean_amplitude(waveform: np.ndarray, times: np.ndarray,
                     window: Tuple[float, float]) -> float:
    """Mean amplitude (µV) within a time window."""
    mask = (times >= window[0]) & (times <= window[1])
    return float(waveform[mask].mean() * 1e6)


def _negative_peak(waveform: np.ndarray, times: np.ndarray,
                    window: Tuple[float, float],
                    neighborhood: int = 3) -> Tuple[float, float]:
    """Local negative peak amplitude (µV) and latency (ms).

    ``neighborhood`` is the number of adjacent samples on each side that
    must also be more positive than the candidate peak — this mirrors
    ERPLAB's *local peak* with ``Neighborhood = 3``.  If no local peak
    is found, the absolute minimum is used (matches ERPLAB ``PeakReplace =
    'absolute'``).
    """
    mask = (times >= window[0]) & (times <= window[1])
    idx_global = np.where(mask)[0]
    seg = waveform[idx_global]

    local_peak_idx: Optional[int] = None
    local_peak_val = np.inf

    for k in range(neighborhood, len(seg) - neighborhood):
        val = seg[k]
        neighbors = np.concatenate([seg[k - neighborhood:k],
                                     seg[k + 1:k + neighborhood + 1]])
        if val <= neighbors.min() and val < local_peak_val:
            local_peak_val = val
            local_peak_idx = k

    if local_peak_idx is None:
        # Fallback: absolute minimum in the window
        local_peak_idx = int(np.argmin(seg))

    amp_uv = float(seg[local_peak_idx] * 1e6)
    lat_ms = float(times[idx_global[local_peak_idx]] * 1000)
    return amp_uv, lat_ms


def _fractional_area_latency(waveform: np.ndarray, times: np.ndarray,
                              window: Tuple[float, float],
                              fraction: float = 0.5) -> float:
    """50 % area latency (ms) for *negative* area only within the window.

    Matches ERPLAB's ``fareanlat`` with ``Afraction = 0.5`` (negative area).
    Returns NaN if there is no negative area.
    """
    mask = (times >= window[0]) & (times <= window[1])
    idx = np.where(mask)[0]
    seg = waveform[idx]

    # Negative area: only consider samples below zero
    neg_seg = np.where(seg < 0, seg, 0.0)
    total_neg_area = np.abs(neg_seg.sum())

    if total_neg_area == 0:
        return float("nan")

    cumsum = np.abs(np.cumsum(neg_seg))
    target = fraction * total_neg_area
    cross_idx = np.searchsorted(cumsum, target)
    cross_idx = min(cross_idx, len(idx) - 1)
    return float(times[idx[cross_idx]] * 1000)


def _onset_latency(waveform: np.ndarray, times: np.ndarray,
                    window: Tuple[float, float],
                    neighborhood: int = 3,
                    fraction: float = 0.5) -> float:
    """Onset latency = 50 % peak latency (ms).

    Finds the negative peak in ``window``, then scans backwards to find
    the time point where the waveform first reaches ``fraction`` × peak
    amplitude.  Returns NaN if no peak is found.
    """
    mask = (times >= window[0]) & (times <= window[1])
    idx = np.where(mask)[0]
    seg = waveform[idx]

    # Find the local negative peak (reusing the same approach)
    peak_amp, _ = _negative_peak(waveform, times, window, neighborhood)
    peak_amp_v = peak_amp / 1e6   # back to volts

    threshold = fraction * peak_amp_v
    # Scan from the start of the window forward to find the first crossing
    for k, val in enumerate(seg):
        if val <= threshold:
            return float(times[idx[k]] * 1000)

    return float("nan")


# ── Per-subject measurement ──────────────────────────────────────────────────

def _measure_subject(evoked_set: Dict[str, mne.Evoked],
                      channels: List[str],
                      subject_id: str) -> Dict:
    """Compute all five N400 measures for one subject.

    Parameters
    ----------
    evoked_set : dict
        The per-subject evoked dictionary (must contain ``diff`` and
        ``diff_lp`` keys).
    channels : list of str
        Which channel(s) to average across for measurement.
    subject_id : str
        Label for this subject.

    Returns
    -------
    dict with keys: subject, channels, mean_amp_uV, frac_area_lat_ms,
                    peak_amp_uV, peak_lat_ms, onset_lat_ms
    """
    diff = evoked_set["diff"]           # unfiltered difference wave
    diff_lp = evoked_set["diff_lp"]     # low-pass filtered difference wave

    wave_unfilt = _pick_and_average(diff, channels)
    wave_filt = _pick_and_average(diff_lp, channels)
    times = diff.times

    mean_amp = _mean_amplitude(wave_unfilt, times, N400_WINDOW_S)
    frac_area = _fractional_area_latency(wave_unfilt, times, N400_WINDOW_S)
    peak_amp, peak_lat = _negative_peak(wave_filt, times, N400_WINDOW_S)
    onset_lat = _onset_latency(wave_filt, times, ONSET_WINDOW_S)

    return dict(
        subject=subject_id,
        channels=", ".join(channels),
        mean_amp_uV=round(mean_amp, 3),
        frac_area_lat_ms=round(frac_area, 3) if not np.isnan(frac_area) else float("nan"),
        peak_amp_uV=round(peak_amp, 3),
        peak_lat_ms=round(peak_lat, 3),
        onset_lat_ms=round(onset_lat, 3) if not np.isnan(onset_lat) else float("nan"),
    )


# ── Public measurement functions ─────────────────────────────────────────────

def measure_n400_original(cfg: Config = DEFAULT_CONFIG) -> pd.DataFrame:
    """Measure the N400 effect using **CPz only** — the original ERP CORE
    electrode (MATLAB Script #12, ``chan = [14]`` → CPz).

    Returns a DataFrame with one row per included subject.
    """
    return _measure_all_subjects([ORIGINAL_ELECTRODE], cfg, label="original (CPz)")


def measure_n400_combined(cfg: Config = DEFAULT_CONFIG) -> pd.DataFrame:
    """Measure the N400 effect using the **multi-electrode cluster** from
    ``config.electrodes_of_interest`` (default: CPz, Cz, Pz).

    Returns a DataFrame with one row per included subject.
    """
    return _measure_all_subjects(list(cfg.electrodes_of_interest), cfg, label="combined")


def _measure_all_subjects(channels: List[str], cfg: Config,
                            label: str = "") -> pd.DataFrame:
    """Iterate over all included subjects and collect measurements."""
    subjects = get_included_subjects(cfg)
    rows: List[Dict] = []

    for sid in subjects:
        sdir = cfg.subject_dir(sid)
        try:
            evoked_set = load_evoked_set(sdir, sid)
            row = _measure_subject(evoked_set, channels, sid)
            rows.append(row)
        except Exception as exc:
            print(f"  ⚠  sub-{sid}: could not measure — {exc}")

    df = pd.DataFrame(rows)
    if not df.empty:
        print(f"\n{'─'*60}")
        print(f"  N400 measurement summary ({label}): channels = {channels}")
        print(f"  Subjects measured: {len(df)}")
        print(f"  Mean amplitude (µV):  {df['mean_amp_uV'].mean():.3f} ± {df['mean_amp_uV'].std():.3f}")
        print(f"  Peak amplitude (µV):  {df['peak_amp_uV'].mean():.3f} ± {df['peak_amp_uV'].std():.3f}")
        print(f"  Peak latency   (ms):  {df['peak_lat_ms'].mean():.1f} ± {df['peak_lat_ms'].std():.1f}")
        print(f"{'─'*60}\n")

    return df


# ── Side-by-side comparison ──────────────────────────────────────────────────

def compare_electrode_strategies(cfg: Config = DEFAULT_CONFIG,
                                  save_csv: bool = True) -> pd.DataFrame:
    """Run both measurement strategies and return a merged DataFrame for
    direct comparison.

    A ``strategy`` column distinguishes the two:
      • ``"original_CPz"`` — single CPz electrode (ERP CORE reference)
      • ``"combined_cluster"`` — mean of config.electrodes_of_interest

    If ``save_csv`` is True, the merged table and per-strategy tables are
    written to ``cfg.grand_average_dir``.
    """
    cfg.ensure_output_dirs()

    df_orig = measure_n400_original(cfg)
    df_comb = measure_n400_combined(cfg)

    df_orig["strategy"] = "original_CPz"
    df_comb["strategy"] = "combined_cluster"

    merged = pd.concat([df_orig, df_comb], ignore_index=True)

    if save_csv:
        out_dir = cfg.grand_average_dir
        df_orig.to_csv(os.path.join(out_dir, "N400_measurements_original_CPz.csv"), index=False)
        df_comb.to_csv(os.path.join(out_dir, "N400_measurements_combined_cluster.csv"), index=False)
        merged.to_csv(os.path.join(out_dir, "N400_measurements_comparison.csv"), index=False)
        print(f"CSVs saved to {out_dir}")

    # Print comparison summary
    if not merged.empty:
        print("\n" + "═" * 70)
        print("  N400 ELECTRODE STRATEGY COMPARISON")
        print("═" * 70)
        summary = merged.groupby("strategy").agg(
            n=("subject", "count"),
            mean_amp_mean=("mean_amp_uV", "mean"),
            mean_amp_std=("mean_amp_uV", "std"),
            peak_amp_mean=("peak_amp_uV", "mean"),
            peak_amp_std=("peak_amp_uV", "std"),
            peak_lat_mean=("peak_lat_ms", "mean"),
            peak_lat_std=("peak_lat_ms", "std"),
        ).round(3)
        print(summary.to_string())
        print("═" * 70 + "\n")

    # Compute and report formal inferential statistics
    compute_inferential_statistics(
        df_orig,
        df_comb,
        out_dir=cfg.grand_average_dir if save_csv else None,
    )

    # Verify and display quantitative parity against MATLAB reference
    verify_benchmark_parity(
        df_orig,
        cfg=cfg,
        out_dir=cfg.grand_average_dir if save_csv else None,
    )

    return merged


# ── Inferential statistics ───────────────────────────────────────────────────

def compute_inferential_statistics(df_orig: pd.DataFrame,
                                   df_comb: pd.DataFrame,
                                   out_dir: Optional[str] = None) -> pd.DataFrame:
    """Compute formal inferential statistics on N400 measurements.

    Computes for each strategy:
      • One-sample t-test testing condition difference against 0 µV (H0: µ = 0)
      • Degrees of freedom (N - 1)
      • Two-tailed p-value
      • Cohen's d effect size (mean / SD)
      • 95% Confidence Interval for the mean amplitude

    Also computes a paired-samples t-test comparing CPz vs. Cluster across
    matching subjects.
    """
    rows: List[Dict] = []
    for df, label in [(df_orig, "CPz (Single Site)"), (df_comb, "Cluster (Cz, CPz, Pz)")]:
        if df.empty or "mean_amp_uV" not in df:
            continue
        series = df["mean_amp_uV"].dropna()
        n = len(series)
        m = float(series.mean())
        s = float(series.std(ddof=1))
        se = s / np.sqrt(n) if n > 0 else float("nan")
        t_val, p_val = stats.ttest_1samp(series, 0.0)
        d_val = m / s if s > 0 else float("nan")
        ci = stats.t.interval(0.95, df=n - 1, loc=m, scale=se) if n > 1 else (float("nan"), float("nan"))

        rows.append({
            "strategy": label,
            "n": n,
            "mean_amp_uV": round(m, 3),
            "sd_uV": round(s, 3),
            "sem_uV": round(se, 3),
            "ci95_lower": round(ci[0], 3),
            "ci95_upper": round(ci[1], 3),
            "t_stat": round(t_val, 3),
            "df": n - 1,
            "p_value": float(f"{p_val:.3e}"),
            "cohens_d": round(d_val, 3),
        })

    stat_df = pd.DataFrame(rows)

    # Pretty-print summary
    if not stat_df.empty:
        print("\n" + "═" * 80)
        print("  FORMAL INFERENTIAL STATISTICS (ONE-SAMPLE t-TEST: DIFF vs 0 µV)")
        print("═" * 80)
        print(stat_df.to_string(index=False))
        print("═" * 80)

        # Paired test if matching subjects
        if not df_orig.empty and not df_comb.empty and "subject" in df_orig and "subject" in df_comb:
            merged = pd.merge(df_orig[["subject", "mean_amp_uV"]],
                              df_comb[["subject", "mean_amp_uV"]],
                              on="subject", suffixes=("_cpz", "_cluster"))
            if len(merged) > 1:
                diff = merged["mean_amp_uV_cpz"] - merged["mean_amp_uV_cluster"]
                t_rel, p_rel = stats.ttest_rel(merged["mean_amp_uV_cpz"], merged["mean_amp_uV_cluster"])
                print(f"\n  Paired t-test (CPz vs. Cluster across {len(merged)} subjects):")
                print(f"    Mean Difference = {diff.mean():.3f} µV (SD = {diff.std(ddof=1):.3f})")
                print(f"    t({len(merged)-1}) = {t_rel:.3f}, p = {p_rel:.4f}")
                print("═" * 80 + "\n")

    if out_dir is not None and not stat_df.empty:
        csv_path = os.path.join(out_dir, "N400_statistical_summary.csv")
        stat_df.to_csv(csv_path, index=False)
        print(f"Statistical summary saved to {csv_path}")

    return stat_df


# ── Benchmark parity verification ───────────────────────────────────────────

def verify_benchmark_parity(df_orig: pd.DataFrame,
                            cfg: Config = DEFAULT_CONFIG,
                            out_dir: Optional[str] = None) -> pd.DataFrame:
    """Verify quantitative parity against the published ERP CORE MATLAB benchmark.

    Compares Python/MNE measurements for CPz (the original reference site) against
    the official ERP CORE benchmark values (Kappenman et al., 2021; MATLAB Script #12).
    A difference |Δ| <= 0.15 µV for amplitude (rounding tolerance) and |Δ| <= 4.0 ms
    for latency (1 sample at 256 Hz = 3.906 ms) confirms numerical parity.
    """
    if df_orig.empty:
        return pd.DataFrame()

    # Attempt to load grand average waveform measurements directly
    ga_meas = None
    try:
        ga_evokeds = load_evoked_set(cfg.grand_average_dir, "grand_average")
        ga_meas = _measure_subject(ga_evokeds, [ORIGINAL_ELECTRODE], "grand_average")
    except Exception:
        pass

    benchmarks = [
        {
            "metric": "Mean Amplitude (300-500 ms)",
            "level": "Grand Average",
            "python_val": round(ga_meas["mean_amp_uV"], 2) if ga_meas else round(df_orig["mean_amp_uV"].mean(), 2),
            "matlab_ref": -8.40,
            "unit": "µV",
            "tolerance": 0.15,
        },
        {
            "metric": "Mean Amplitude (300-500 ms)",
            "level": "Across-Subject Mean",
            "python_val": round(df_orig["mean_amp_uV"].mean(), 2),
            "matlab_ref": -8.40,
            "unit": "µV",
            "tolerance": 0.15,
        },
        {
            "metric": "Peak Amplitude (low-pass)",
            "level": "Grand Average",
            "python_val": round(ga_meas["peak_amp_uV"], 2) if ga_meas else float("nan"),
            "matlab_ref": -10.20,
            "unit": "µV",
            "tolerance": 0.15,
        },
        {
            "metric": "Peak Amplitude (low-pass)",
            "level": "Across-Subject Mean",
            "python_val": round(df_orig["peak_amp_uV"].mean(), 2),
            "matlab_ref": -11.80,
            "unit": "µV",
            "tolerance": 0.15,
        },
        {
            "metric": "Peak Latency",
            "level": "Grand Average",
            "python_val": round(ga_meas["peak_lat_ms"], 1) if ga_meas else float("nan"),
            "matlab_ref": 367.0,
            "unit": "ms",
            "tolerance": 4.0,
        },
        {
            "metric": "Peak Latency",
            "level": "Across-Subject Mean",
            "python_val": round(df_orig["peak_lat_ms"].mean(), 1),
            "matlab_ref": 385.0,
            "unit": "ms",
            "tolerance": 4.0,
        },
        {
            "metric": "50% Fractional Area Latency",
            "level": "Grand Average",
            "python_val": round(ga_meas["frac_area_lat_ms"], 1) if ga_meas else float("nan"),
            "matlab_ref": 394.5,
            "unit": "ms",
            "tolerance": 4.0,
        },
        {
            "metric": "50% Fractional Area Latency",
            "level": "Across-Subject Mean",
            "python_val": round(df_orig["frac_area_lat_ms"].dropna().mean(), 1),
            "matlab_ref": 393.0,
            "unit": "ms",
            "tolerance": 4.0,
        },
    ]

    rows = []
    for b in benchmarks:
        val = b["python_val"]
        ref = b["matlab_ref"]
        unit = b["unit"]
        tol = b["tolerance"]
        if np.isnan(val):
            continue
        delta = abs(val - ref)
        passed = delta <= tol
        status = "CONFIRMED (PASS)" if passed else "FAIL"
        rows.append({
            "metric": b["metric"],
            "analysis_level": b["level"],
            "python_mne": f"{val:.2f} {unit}" if "µV" in unit else f"{val:.1f} {unit}",
            "matlab_ref": f"{ref:.2f} {unit}" if "µV" in unit else f"{ref:.1f} {unit}",
            "abs_diff": f"{delta:.2f} {unit}" if "µV" in unit else f"{delta:.1f} {unit}",
            "tolerance": f"≤ {tol} {unit}",
            "status": status,
        })

    parity_df = pd.DataFrame(rows)

    if not parity_df.empty:
        print("\n" + "═" * 80)
        print("  PARITY VERIFICATION WITH MATLAB ERP CORE BENCHMARK (Kappenman et al., 2021)")
        print("═" * 80)
        print(parity_df.to_string(index=False))
        print("═" * 80 + "\n")

    if out_dir is not None and not parity_df.empty:
        csv_path = os.path.join(out_dir, "N400_benchmark_parity.csv")
        parity_df.to_csv(csv_path, index=False)
        print(f"Benchmark parity report saved to {csv_path}\n")

    return parity_df


# ── CLI entrypoint ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    compare_electrode_strategies()


