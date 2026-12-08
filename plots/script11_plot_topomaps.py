"""
Script #11 — Plot_Grand_Average_Topomaps.

Uses Script #9's output to plot topographic maps of the mean amplitude of
the components, and save PDFs of the plots:
  1. Plotting parameters — mean-amplitude time window (ms), channels to
     include, bins to map (one topomap per bin), optional per-bin color
     scale limits
  2. Load the grand average ERP waveforms WITHOUT the low-pass filter
     (matches the source document exactly — Script #11 uses the
     unfiltered grand average, unlike Script #10)
  3. Mean amplitude per bin/channel over the specified time window
  4. One topomap PDF per bin
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import matplotlib.pyplot as plt
import mne
import numpy as np

from config import Config, DEFAULT_CONFIG
from analysis.utils_io import load_evoked_set

# --- 1. Topomap parameters --------------------------------------------------------------
MEAN_AMPLITUDE_WINDOW_S = (0.300, 0.500)   # N400 window, seconds
TOPOMAP_CHANNELS = "eeg"                    # all EEG channels; pass a list to restrict
BINS_TO_PLOT = ["related", "unrelated", "diff"]
COLOR_LIMITS_UV: Dict[str, Optional[tuple]] = {
    "related": None,     # None -> let MNE auto-scale
    "unrelated": None,
    "diff": (-5, 5),
}


def plot_grand_topomaps(cfg: Config = DEFAULT_CONFIG) -> None:
    cfg.ensure_output_dirs()
    prefix = os.path.join(cfg.grand_average_dir, "GrandAverage")

    # --- 2. Load grand average ERP waveforms WITHOUT low-pass filter ------------------
    grand = load_evoked_set(cfg.grand_average_dir, "grand_average")

    for bin_name in BINS_TO_PLOT:
        evoked = grand[bin_name]
        if TOPOMAP_CHANNELS != "eeg":
            evoked = evoked.copy().pick(TOPOMAP_CHANNELS)

        # --- 3. Mean amplitude over the specified time window ---------------------------
        mean_amp = evoked.copy().crop(*MEAN_AMPLITUDE_WINDOW_S).data.mean(axis=1)
        mean_amp_uv = mean_amp * 1e6

        # --- 4. Topomap for this bin -----------------------------------------------------
        vlim = COLOR_LIMITS_UV.get(bin_name) or (None, None)
        fig, ax = plt.subplots(figsize=(4, 4))
        im, _ = mne.viz.plot_topomap(
            mean_amp_uv, evoked.info, axes=ax, show=False, vlim=vlim, cmap="RdBu_r",
        )
        cbar = fig.colorbar(im, ax=ax, shrink=0.7)
        cbar.set_label("Amplitude (uV)")
        window_ms = tuple(int(round(t * 1000)) for t in MEAN_AMPLITUDE_WINDOW_S)
        ax.set_title(f"{bin_name} mean amplitude {window_ms[0]}-{window_ms[1]} ms")

        out_path = f"{prefix}_topomap_{bin_name}.pdf"
        fig.savefig(out_path)
        plt.close(fig)


if __name__ == "__main__":
    plot_grand_topomaps()
