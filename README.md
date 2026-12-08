# ERP CORE N400 EEG/ERP Analysis Pipeline

This repository contains a modular Python and MNE-Python pipeline for processing and analyzing EEG/ERP data from the **ERP CORE N400** word-pair judgment experiment ($N = 40$).

The pipeline automates the full 12-stage workflow from raw BIDS-formatted EEG recordings through continuous preprocessing, Extended Infomax ICA with automated ocular component classification (`mne-icalabel`), target-locked epoching, five-stage artifact rejection, per-subject and grand-average ERP calculation, topographic visualization, and N400 component quantification.

---

## 📋 Requirements

### System Requirements
* **Python**: `3.9` or higher (tested on Python 3.14)
* **OS**: macOS, Linux, or Windows

### Python Dependencies
The main external packages required for this project:
* [`mne`](https://mne.tools/): Magnetoencephalography (MEG) and Electroencephalography (EEG) data analysis.
* [`mne-bids`](https://mne.tools/mne-bids/): MNE integration with BIDS format.
* [`mne-icalabel`](https://mne.tools/mne-icalabel/): Automated ICA component classification (ICLabel).
* [`onnxruntime`](https://onnxruntime.ai/): Neural network inference backend for `mne-icalabel`.
* [`numpy`](https://numpy.org/): Numerical array computations.
* [`pandas`](https://pandas.pydata.org/): Excel parameter loading and summary tables.
* [`openpyxl`](https://openpyxl.readthedocs.io/): Excel file parsing support for `pandas`.
* [`matplotlib`](https://matplotlib.org/): Visualization and ERP plotting.
* [`scipy`](https://scipy.org/): Scientific computing and signal processing utilities.

All dependencies are listed in [`requirements.txt`](requirements.txt).

---

## ⚙️ Installation & Virtual Environment Setup

### 1. Create a Virtual Environment (`.venv`)
Open your terminal in the project root directory and run:

```bash
python3 -m venv .venv
```

### 2. Activate the Virtual Environment
* **macOS / Linux**:
  ```bash
  source .venv/bin/activate
  ```
* **Windows (Command Prompt / PowerShell)**:
  ```cmd
  .venv\Scripts\activate
  ```

### 3. Install Dependencies
With the virtual environment activated, install the required packages:

```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run the Project

### Running the Entire Pipeline
To process all subjects, compute condition and grand averages, generate ERP waveforms and topomaps, and run N400 measurements (Scripts #1–12), run:

```bash
python main.py
```

### Running Per-Subject Processing Only
To run Scripts #1–8 across all subjects without building grand averages:

```bash
python -m preprocessing.run_subject_pipeline
```

### Configuration & Dataset Setup
All paths and processing parameters are centralized in [`config.py`](config.py):
* `bids_root`: Path to the BIDS dataset (default: `./N400 Raw Data BIDS-Compatible/`).
* `param_dir`: Path to per-subject Excel parameter workbooks (default: `./N400-specifics/EEG_ERP_Processing/`).
* `output_root`: Root output directory for processed derivatives (default: `./N400/EEG_ERP_Processing/`).

> **Note**: If raw BIDS data or Excel parameter files are missing, the pipeline falls back to default settings and fallback subject IDs (`001` to `040`), allowing import and workflow checks without the full dataset downloaded locally.

---

## 📂 Project Structure

```text
erp-core-n400/
├── config.py                         # Global configuration & default parameters
├── main.py                           # Master pipeline entrypoint (#1–12)
├── N400-erp.ipynb                    # Interactive Jupyter notebook
├── requirements.txt                  # Python package dependencies
├── LICENSE                           # License information
├── README.md                         # Project documentation
│
├── N400-specifics/                   # ERP CORE reference scripts, protocol & per-subject Excel parameters
│
├── preprocessing/                    # Stages 1–6: Ingestion, cleaning & epoching
│   ├── __init__.py
│   ├── script1_preprocessing.py      # Script #1: BIDS loading, +26 ms shift, 256 Hz, montage & 0.1 Hz HP
│   ├── script2_ica_prep.py           # Script #2: Break & continuous-noise annotation for ICA fitting
│   ├── script3_4_ica.py              # Scripts #3–4: Extended Infomax ICA & mne-icalabel classification
│   ├── script5_epoching.py           # Script #5: Target-locked epoching, RT gating & baseline correction
│   ├── script6_artifact_rejection.py # Script #6: Channel interpolation & 5-stage artifact rejection
│   ├── param_loader.py               # Parameter workbook loader (Excel / fallback defaults)
│   └── run_subject_pipeline.py       # Batch driver for per-subject execution (#1–8)
│
├── analysis/                         # Stages 7, 9 & 12: Averaging & ERP quantification
│   ├── __init__.py
│   ├── script7_averaging.py          # Script #7: Per-subject condition averaging (unfiltered & 20 Hz LP)
│   ├── script9_grand_average.py      # Script #9: Grand-average ERP calculation across retained subjects
│   ├── script12_measure_erps.py      # Script #12: N400 amplitude, latency & benchmark parity measurements
│   └── utils_io.py                   # Utilities for saving/loading Evoked sets
│
├── plots/                            # Stages 8, 10 & 11: Waveforms, topomaps & QC figures
│   ├── __init__.py
│   ├── script8_plotting.py           # Script #8: Per-subject ERP & EOG QC plots
│   ├── script10_plot_grand_average.py# Script #10: Grand-average waveform visualization
│   └── script11_plot_topomaps.py     # Script #11: Scalp topographic map visualization
│
└── reports/                          # Analysis report, abstract & grand-average derivatives
    ├── Grand_Average_ERPs/           # Grand-average waveforms, topomaps, QC PDFs & measurement CSVs
    │   ├── CPz_difference_wave_SEM.png
    │   ├── CPz_parent_waveforms.png
    │   ├── CPz_mean_amp_histogram.png
    │   ├── cluster_difference_wave_SEM.png
    │   ├── cluster_parent_waveforms.png
    │   ├── topomap_diff_300_500.png
    │   └── *.csv / *.pdf
    └── N400_Report/
        ├── ERP CORE N400 Analysis Report.md
        └── abstract/
            ├── N400_Abstract.pdf
            └── N400_Abstract.tex
```

---

## 🔄 Pipeline Workflow Overview

1. **Continuous Preprocessing (`preprocessing/script1_preprocessing.py`)**: Loads BIDS EEG recordings, shifts stimulus markers by `+26 ms` (LCD monitor delay), downsamples from `1024 Hz` to `256 Hz`, synthesizes bipolar `HEOG`/`VEOG` channels, re-references to the average mastoid (`P9`/`P10`), applies the standard 10–05 montage, removes DC offsets, and applies a `0.1 Hz` zero-phase Butterworth high-pass filter.
2. **ICA Preparation (`preprocessing/script2_ica_prep.py`)**: Annotates inter-block breaks and extreme continuous noise spans (`BAD_ICA_prep`) on a copy of the data so they are excluded during ICA fitting.
3. **ICA & Automated Ocular Classification (`preprocessing/script3_4_ica.py`)**: Fits Extended Infomax ICA (99% variance, fixed seed) on EEG channels, classifies components with `mne-icalabel`, automatically removes `eye blink` components meeting probability `≥ 0.80`, and applies the weights back to the continuous recording.
4. **Epoching & Behavioral Gating (`preprocessing/script5_epoching.py`)**: Extracts target-locked epochs (`-200` to `+800 ms`, `120` target trials/participant) with `-200` to `0 ms` prestimulus baseline correction, tagging correct responses (`code 201`) within `200–1500 ms` RT.
5. **Five-Stage Artifact Rejection (`preprocessing/script6_artifact_rejection.py`)**: Interpolates flagged bad channels and runs five detectors (SVT C.R.A.P., moving-window C.R.A.P., raw-VEOG blinks, stimulus-window step-like HEOG, and full-epoch ICA-HEOG step-like) using participant-specific thresholds. Participants with `≥ 25%` artifact-rejected epochs are excluded from grand averaging (`7` excluded: `sub-009, 010, 011, 013, 028, 030, 040`; `N = 33` retained).
6. **Condition & Grand Averaging (`analysis/script7_averaging.py`, `analysis/script9_grand_average.py`)**: Averages clean, behaviorally correct trials per condition (`Related`, `Unrelated`) and computes the `Unrelated − Related` difference wave both unfiltered and with a `20 Hz` zero-phase Butterworth low-pass filter (order 8), then pools across the `N = 33` retained participants.
7. **Visualization (`plots/script8`–`11`)**: Generates per-subject and grand-average ERP waveforms, EOG quality-control plots, and `300–500 ms` scalp topomaps.
8. **N400 Quantification (`analysis/script12_measure_erps.py`)**: Quantifies the `Unrelated − Related` difference wave over `300–500 ms` at both **CPz** and the centro-parietal cluster (`Cz`, `CPz`, `Pz`) (unfiltered mean amplitude and 50% fractional negative-area latency; `20 Hz` low-pass filtered local peak amplitude and peak latency), runs statistical tests, and verifies parity with the MATLAB ERP CORE benchmark.

---

## 📊 Empirical Results (`N = 33`)

Across the `33` retained participants (`82.5%` of the 40-subject ERP CORE cohort), the pipeline recovers a clear centro-parietal N400 effect in the `300–500 ms` window at **CPz**.

### 1. Grand-Average Difference Wave (`Unrelated − Related`)
<table>
  <tr>
    <td align="center" width="50%">
      <img src="reports/Grand_Average_ERPs/CPz_difference_wave_SEM.png" alt="Grand Average Difference Wave at CPz (N=33) with SEM" width="100%"/><br/>
      <em>Figure 1a: CPz difference wave (Unrelated − Related) across 33 participants with ±1 SEM band (negative up; 300–500 ms highlighted).</em>
    </td>
    <td align="center" width="50%">
      <img src="reports/Grand_Average_ERPs/cluster_difference_wave_SEM.png" alt="Grand Average Difference Wave across Cz/CPz/Pz Cluster (N=33) with SEM" width="100%"/><br/>
      <em>Figure 1b: Cz/CPz/Pz cluster mean difference wave (Unrelated − Related) across 33 participants with ±1 SEM band (negative up; 300–500 ms highlighted).</em>
    </td>
  </tr>
</table>

### 2. Parent Condition Waveforms (`Related` vs. `Unrelated`)
<table>
  <tr>
    <td align="center" width="50%">
      <img src="reports/Grand_Average_ERPs/CPz_parent_waveforms.png" alt="Grand Average ERP at CPz: Related vs. Unrelated" width="100%"/><br/>
      <em>Figure 2a: CPz parent ERP waveforms for Related (blue) and Unrelated (orange) targets (N = 33, 20 Hz low-pass filtered; 300–500 ms highlighted).</em>
    </td>
    <td align="center" width="50%">
      <img src="reports/Grand_Average_ERPs/cluster_parent_waveforms.png" alt="Grand Average ERP across Cz/CPz/Pz Cluster: Related vs. Unrelated" width="100%"/><br/>
      <em>Figure 2b: Cz/CPz/Pz cluster mean parent ERP waveforms for Related (blue) and Unrelated (orange) targets (N = 33, 20 Hz low-pass filtered; 300–500 ms highlighted).</em>
    </td>
  </tr>
</table>

### 3. Scalp Topography (`300–500 ms`)
<div align="center">
  <img src="reports/Grand_Average_ERPs/topomap_diff_300_500.png" alt="N400 Difference Wave Topographic Map (300-500 ms)" width="450"/>
  <p><em>Figure 3: Unfiltered difference-wave scalp topography averaged over 300–500 ms, with Cz, CPz, and Pz highlighted along the centro-parietal negative maximum.</em></p>
</div>

### Quantitative Summary (`N = 33`)

Following ERP CORE Script #12 (`12_Measure_ERPs.m`), all measurements below are computed on individual-subject `Unrelated − Related` difference waveforms at the ERP CORE site (**CPz**) and across the three-electrode centro-parietal cluster (**Cz, CPz, Pz**) (exported to [`N400_measurements_original_CPz.csv`](reports/Grand_Average_ERPs/N400_measurements_original_CPz.csv), [`N400_measurements_combined_cluster.csv`](reports/Grand_Average_ERPs/N400_measurements_combined_cluster.csv), and [`N400_measurements_comparison.csv`](reports/Grand_Average_ERPs/N400_measurements_comparison.csv)):

| Measurement Metric | CPz — ERP CORE Site (Mean ± SD) | Cz/CPz/Pz Cluster (Mean ± SD) | Filtering / Window |
| :--- | :---: | :---: | :---: |
| **Mean Amplitude** | **−8.42 ± 3.09 µV** | **−7.97 ± 2.99 µV** | Unfiltered, 300–500 ms |
| **50% Area Latency** | **393.3 ± 15.9 ms** | **393.0 ± 16.0 ms** | Unfiltered, 300–500 ms |
| **Local Peak Amplitude** | **−11.78 ± 3.90 µV** | **−11.21 ± 3.67 µV** | 20 Hz LP, 300–500 ms |
| **Local Peak Latency** | **385.3 ± 45.2 ms** | **383.2 ± 42.0 ms** | 20 Hz LP, 300–500 ms |

Cluster averaging across **Cz, CPz, and Pz** yields a slightly less negative mean N400 amplitude (`−7.97 ± 2.99 µV`) than the single-site **CPz** measurement (`−8.42 ± 3.09 µV`).

---

## 📑 Reports & Documentation

The [`reports/`](reports/) directory contains the analysis report, conference abstract, and empirical outputs:

* **N400 Analysis Report** ([`ERP CORE N400 Analysis Report.md`](reports/N400_Report/ERP%20CORE%20N400%20Analysis%20Report.md)):  
  Full documentation of the Python/MNE N400 pipeline, subject quality control, quantitative results, and plot interpretations.
* **Conference Abstract** ([`reports/N400_Report/abstract/`](reports/N400_Report/abstract/)):  
  **[N400_Abstract.pdf](reports/N400_Report/abstract/N400_Abstract.pdf)** ([LaTeX Source](reports/N400_Report/abstract/N400_Abstract.tex)).
* **Grand-Average Derivatives** ([`reports/Grand_Average_ERPs/`](reports/Grand_Average_ERPs/)):  
  Per-subject summary, CPz and centro-parietal cluster (`Cz`, `CPz`, `Pz`) measurement CSVs, statistical summary, MATLAB benchmark parity table, and grand-average waveform, topomap, and EOG QC figures (`.png` / `.pdf`).

---

## 📜 Attribution & License

The experimental parameters, channel interpolation lists, and protocol resources in [`N400-specifics/`](N400-specifics/) are derived from the open-access **ERP CORE** resource and are distributed under the **[Creative Commons Attribution-ShareAlike 4.0 International License (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/)**.

### Citation
If you use this pipeline or dataset, please cite the ERP CORE resource:
> **Kappenman, E. S., Farrens, J. L., Zhang, W., Stewart, A. X., & Luck, S. J. (2021).**  
> *ERP CORE: An open-access resource for human event-related potential research.*  
> **NeuroImage**, 225, 117465. https://doi.org/10.1016/j.neuroimage.2020.117465  
> Repository: [https://github.com/lucklab/ERP_CORE](https://github.com/lucklab/ERP_CORE)
