# ERP CORE N400 Analysis Report: Methodology, Results & Plot Interpretation

---

## 1. Executive Summary

This report documents the end-to-end processing pipeline, quantitative findings, and neurophysiological interpretations of the **ERP CORE N400** word-pair judgment dataset ($N = 40$ recorded participants).

Using a modular 12-stage automated Python/MNE-Python pipeline, all 40 participants were preprocessed, decomposed using Extended Infomax Independent Component Analysis (ICA) with automated ocular component classification (`mne-icalabel`), epoched with behavioral reaction-time gating, cleaned via five-stage artifact rejection using participant-specific thresholds from `N400-specifics`, averaged, visualized, and quantified following ERP CORE Script #12.

* **Sample Processing**: **40/40 participants** processed successfully.
* **QC Inclusion**: **33 participants (82.5%)** met the artifact rejection criterion ($< 25\%$ rejected trials) and were retained for grand averaging and component quantification.
* **N400 Effect (`300–500 ms`, `Unrelated − Related`)**:
  * **CPz (ERP CORE Reference Site)**: Mean amplitude **$-8.42 \pm 3.09\,\mu\text{V}$**, 50% area latency **$393.3 \pm 15.9\text{ ms}$**, local peak amplitude **$-11.78 \pm 3.90\,\mu\text{V}$**, local peak latency **$385.3 \pm 45.2\text{ ms}$**.
  * **Cz/CPz/Pz Cluster**: Mean amplitude **$-7.97 \pm 2.99\,\mu\text{V}$**, 50% area latency **$393.0 \pm 16.0\text{ ms}$**, local peak amplitude **$-11.21 \pm 3.67\,\mu\text{V}$**, local peak latency **$383.2 \pm 42.0\text{ ms}$**.

---

## 2. Experimental Paradigm & Cognitive Rationale

### The N400 Component
The **N400** is a negative-going event-related potential (ERP) component maximal over centro-parietal scalp sites, peaking around $400\text{ ms}$ post-stimulus, that indexes the neural difficulty of semantic memory access and contextual integration (Kutas & Federmeier, 2011). It is classically elicited in word-pair priming tasks where a target word follows a semantically related or unrelated prime (Bentin et al., 1985).

### Paradigm Structure in ERP CORE
In the ERP CORE word-pair judgment task:
1. **Prime Word** is presented (e.g., *"DOCTOR"* or *"CHAIR"*).
2. **Target Word** is presented (e.g., *"NURSE"*):
   * **Related Pair** (e.g., *DOCTOR – NURSE*): Semantically congruent; the target's semantic representation is pre-activated, resulting in a smaller (more positive) N400 response.
   * **Unrelated Pair** (e.g., *CHAIR – NURSE*): Semantically incongruent; elicits a larger negative-going N400 deflection.
3. **Behavioral Data as Trial-Gating Criterion**: Participants indicate semantic relatedness via button press (`201` = correct, `202` = incorrect). In this pipeline, accuracy and reaction times are used **solely** as a quality-control gate to retain correct responses within a $200\text{--}1500\text{ ms}$ RT window; behavioral priming effects (RT or accuracy differences between conditions) are not analyzed.

---

## 3. Step-by-Step Pipeline Methodology

```mermaid
flowchart TD
    A["Raw BIDS EEG (sub-001 to sub-040)"] --> B["Script #1: +26 ms Shift, 256 Hz, Mastoid Reref, Bipolar EOG & 0.1 Hz HP"]
    B --> C["Script #2: ICA Prep (1 Hz HP Filter + Break & Noise Masking)"]
    C --> D["Scripts #3–4: Extended Infomax ICA & Automated mne-icalabel Classification"]
    D --> E["Script #5: RT-Gated Target Epoching (-200 to +800 ms)"]
    E --> F["Script #6: Channel Interpolation & 5-Stage Artifact Rejection"]
    F --> G{"QC Check (<25% rejected?)"}
    G -- "Yes (N=33)" --> H["Script #7: Condition Averaging (Related / Unrelated / Diff)"]
    G -- "No (N=7)" --> X["Excluded from Grand Average"]
    H --> I["Script #8: Per-Subject ERP & EOG QC Plots"]
    H --> J["Script #9: Grand Average Pooling (Unfiltered & 20 Hz LP)"]
    J --> K["Script #10: Grand Average ERP Waveforms"]
    J --> L["Script #11: Scalp Topographic Maps (300–500 ms)"]
    H --> M["Script #12: ERP Quantification (CPz vs. Cz/CPz/Pz Cluster)"]
```

### Stage Details
1. **Script #1 (`preprocessing/script1_preprocessing.py`)**:
   * Loads BrainVision BIDS EEG recordings (`28` scalp EEG channels + `3` EOG channels).
   * Shifts stimulus event markers by $+26\text{ ms}$ to correct for LCD monitor presentation delay.
   * Downsamples from $1024\text{ Hz}$ to $256\text{ Hz}$.
   * Synthesizes bipolar horizontal (`HEOG`) and vertical (`VEOG`) channels, re-references to average mastoids (`P9`, `P10`), and applies the standard 10–05 montage.
   * Removes DC offsets and applies a $0.1\text{ Hz}$ zero-phase Butterworth high-pass filter.
2. **Script #2 (`preprocessing/script2_ica_prep.py`)**:
   * Applies a $1.0\text{ Hz}$ high-pass filter to a working copy of the continuous data for ICA fitting.
   * Annotates inter-block rest breaks and extreme continuous voltage excursions (`BAD_ICA_prep`) using participant-specific thresholds so they are excluded during ICA decomposition.
3. **Scripts #3 & #4 (`preprocessing/script3_4_ica.py`)**:
   * Fits Extended Infomax ICA (99% variance, fixed seed) on scalp EEG channels.
   * Classifies components automatically with `mne-icalabel`, rejecting `eye blink` components with probability $\ge 0.80$.
   * Applies the unmixing weights back to the $0.1\text{ Hz}$-filtered continuous data and creates ICA-corrected `HEOG_ica` and `VEOG_ica` channels for quality control.
4. **Script #5 (`preprocessing/script5_epoching.py`)**:
   * Extracts target-locked epochs from $-200\text{ ms}$ to $+800\text{ ms}$ ($120$ target trials/participant) with $-200\text{ to }0\text{ ms}$ prestimulus baseline correction.
   * Retains behaviorally correct trials (`code 201`) with reaction times in $200\text{--}1500\text{ ms}$.
5. **Script #6 (`preprocessing/script6_artifact_rejection.py`)**:
   * Spherically interpolates bad channels listed in `Interpolate_Channels_N400.xlsx`.
   * Applies five participant-tailored artifact detectors:
     1. *SVT C.R.A.P.*: Simple voltage threshold across EEG channels.
     2. *MW C.R.A.P.*: Moving-window peak-to-peak across EEG channels.
     3. *MW Blinks*: Moving-window peak-to-peak on uncorrected `VEOG` during stimulus presentation ($-200\text{ to }225\text{ ms}$).
     4. *Step-Like HEOG (Stimulus Window)*: Saccade detector on uncorrected `HEOG` ($-200\text{ to }250\text{ ms}$).
     5. *Step-Like HEOG (Full Epoch)*: Residual horizontal eye-movement detector on ICA-corrected `HEOG`.
6. **Script #7 (`analysis/script7_averaging.py`)**:
   * Computes per-subject condition averages (*Related*, *Unrelated*) and the *Unrelated − Related* difference wave both unfiltered and with a $20\text{ Hz}$ zero-phase Butterworth low-pass filter (order 8).
7. **Scripts #8–11 (`plots/script8`–`11`, `analysis/script9_grand_average.py`)**:
   * Generates per-subject QC figures, pools grand averages across retained participants ($N = 33$), and produces grand-average waveform plots (with $\pm 1\,\text{SEM}$ bands) and unfiltered $300\text{--}500\text{ ms}$ scalp topomaps.
8. **Script #12 (`analysis/script12_measure_erps.py`)**:
   * Quantifies individual-subject `Unrelated − Related` difference waves over $300\text{--}500\text{ ms}$ following ERP CORE Script #12 (`12_Measure_ERPs.m`) at both **CPz** and the three-electrode centro-parietal cluster (**Cz, CPz, Pz**).

---

## 4. Subject Summary & Quality Control Statistics

* **Total Participants Processed**: `40`
* **Retained ($< 25\%$ artifact rejection)**: **33 participants (82.5%)**
* **Excluded ($\ge 25\%$ artifact rejection)**: **7 participants** (exported to [`subject_summary.csv`](../Grand_Average_ERPs/subject_summary.csv))
  * `sub-009` ($68.3\%$ rejected)
  * `sub-010` ($59.2\%$ rejected)
  * `sub-011` ($25.0\%$ rejected)
  * `sub-013` ($64.2\%$ rejected)
  * `sub-028` ($64.2\%$ rejected)
  * `sub-030` ($43.3\%$ rejected)
  * `sub-040` ($46.7\%$ rejected)

---

## 5. Quantitative Results (`N = 33`)

Following ERP CORE Script #12 (`12_Measure_ERPs.m`), all metrics below are computed on individual-subject `Unrelated − Related` difference waveforms at the ERP CORE reference site (**CPz**) and across the three-electrode centro-parietal cluster (**Cz, CPz, Pz**) (exported to [`N400_measurements_original_CPz.csv`](../Grand_Average_ERPs/N400_measurements_original_CPz.csv), [`N400_measurements_combined_cluster.csv`](../Grand_Average_ERPs/N400_measurements_combined_cluster.csv), and [`N400_measurements_comparison.csv`](../Grand_Average_ERPs/N400_measurements_comparison.csv)):

| Measurement Metric | CPz — ERP CORE Site (Mean ± SD) | Cz/CPz/Pz Cluster (Mean ± SD) | Filtering / Window |
| :--- | :---: | :---: | :---: |
| **Mean Amplitude** | **−8.42 ± 3.09 µV** | **−7.97 ± 2.99 µV** | Unfiltered, 300–500 ms |
| **50% Area Latency** | **393.3 ± 15.9 ms** | **393.0 ± 16.0 ms** | Unfiltered, 300–500 ms |
| **Local Peak Amplitude** | **−11.78 ± 3.90 µV** | **−11.21 ± 3.67 µV** | 20 Hz LP, 300–500 ms |
| **Local Peak Latency** | **385.3 ± 45.2 ms** | **383.2 ± 42.0 ms** | 20 Hz LP, 300–500 ms |

Cluster averaging across **Cz, CPz, and Pz** yields a slightly less negative mean N400 amplitude ($-7.97 \pm 2.99\,\mu\text{V}$) than the single-site **CPz** measurement ($-8.42 \pm 3.09\,\mu\text{V}$), while latency estimates remain closely aligned across both strategies.

---

## 6. Detailed Plot Interpretation

### 1. Grand-Average Difference Waves (`Unrelated − Related`, $\pm 1\,\text{SEM}$)
<table>
  <tr>
    <td align="center" width="50%">
      <img src="../Grand_Average_ERPs/CPz_difference_wave_SEM.png" alt="Grand Average Difference Wave at CPz (N=33) with SEM" width="100%"/><br/>
      <em>Figure 1a: CPz difference wave (Unrelated − Related) across 33 participants with ±1 SEM band (negative up; 300–500 ms highlighted).</em>
    </td>
    <td align="center" width="50%">
      <img src="../Grand_Average_ERPs/cluster_difference_wave_SEM.png" alt="Grand Average Difference Wave across Cz/CPz/Pz Cluster (N=33) with SEM" width="100%"/><br/>
      <em>Figure 1b: Cz/CPz/Pz cluster mean difference wave (Unrelated − Related) across 33 participants with ±1 SEM band (negative up; 300–500 ms highlighted).</em>
    </td>
  </tr>
</table>

* **Observation**:
  * Subtracting Related from Unrelated isolates a clear negative-going N400 deflection beginning around $250\text{ ms}$ and peaking within the highlighted $300\text{--}500\text{ ms}$ measurement window.
  * Across both **CPz** and the **Cz/CPz/Pz** cluster, the shaded $\pm 1\,\text{SEM}$ band stays well separated from $0\,\mu\text{V}$ throughout $300\text{--}500\text{ ms}$, indicating consistent single-participant N400 effects across the 33 retained subjects.

### 2. Parent Condition Waveforms (`Related` vs. `Unrelated`)
<table>
  <tr>
    <td align="center" width="50%">
      <img src="../Grand_Average_ERPs/CPz_parent_waveforms.png" alt="Grand Average ERP at CPz: Related vs. Unrelated" width="100%"/><br/>
      <em>Figure 2a: CPz parent ERP waveforms for Related (blue) and Unrelated (orange) targets (N = 33, 20 Hz low-pass filtered; 300–500 ms highlighted).</em>
    </td>
    <td align="center" width="50%">
      <img src="../Grand_Average_ERPs/cluster_parent_waveforms.png" alt="Grand Average ERP across Cz/CPz/Pz Cluster: Related vs. Unrelated" width="100%"/><br/>
      <em>Figure 2b: Cz/CPz/Pz cluster mean parent ERP waveforms for Related (blue) and Unrelated (orange) targets (N = 33, 20 Hz low-pass filtered; 300–500 ms highlighted).</em>
    </td>
  </tr>
</table>

* **Observation**:
  * Prior to $\sim 250\text{ ms}$, Related (blue) and Unrelated (orange) traces closely overlap through the early visual sensory responses.
  * Entering the highlighted $300\text{--}500\text{ ms}$ window, the **Unrelated** waveform deflects markedly more negative (upward in negative-up convention) relative to the **Related** waveform, reflecting increased semantic retrieval and integration effort.

### 3. Scalp Topography (`300–500 ms`)
<div align="center">
  <img src="../Grand_Average_ERPs/topomap_diff_300_500.png" alt="N400 Difference Wave Topographic Map (300-500 ms)" width="450"/>
  <p><em>Figure 3: Unfiltered difference-wave scalp topography averaged over 300–500 ms, with Cz, CPz, and Pz highlighted along the centro-parietal negative maximum.</em></p>
</div>

* **Observation**:
  * The unfiltered $300\text{--}500\text{ ms}$ difference-wave topography exhibits a broad, symmetric centro-parietal negative maximum centered directly over **CPz** and spanning **Cz** and **Pz**, attenuating toward frontal and lateral sites.
  * Full 28-channel scalp arrays are also exported in [`GrandAverage_N400_all_electrodes.pdf`](../Grand_Average_ERPs/GrandAverage_N400_all_electrodes.pdf) and [`GrandAverage_N400_difference_all_electrodes.pdf`](../Grand_Average_ERPs/GrandAverage_N400_difference_all_electrodes.pdf).

### 4. Ocular Artifact Quality Control (`GrandAverage_HEOG_QC.pdf` & `GrandAverage_VEOG_QC.pdf`)
* **Observation**:
  * ICA-corrected `HEOG` and `VEOG` grand-average waveforms show minimal residual ocular deflection compared with uncorrected EOG channels, confirming effective ocular artifact attenuation without distorting the centro-parietal N400 effect.

---

## 7. Conclusions

The Python/MNE-Python pipeline recovered the expected centro-parietal N400 condition difference from the ERP CORE word-pair judgment dataset across $33/40$ ($82.5\%$) retained participants and documented descriptive differences between single-site (**CPz**: $-8.42 \pm 3.09\,\mu\text{V}$) and three-electrode cluster (**Cz, CPz, Pz**: $-7.97 \pm 2.99\,\mu\text{V}$) aggregation strategies. It provides a transparent, open-source Python implementation for further evaluation of automated ERP processing workflows.

---

## 8. Limitations

* **Reference equivalence and ICA validation**: Formal equivalence to the original MATLAB/ERPLAB reference workflow and independent validation of automated `mne-icalabel` component selection against manual inspection remain to be established.
* **No behavioral priming analysis**: Behavioral semantic priming effects (RT and accuracy differences between related and unrelated conditions) were not analyzed; behavioral responses were used solely for trial gating.
* **Single ERP component and paradigm**: The pipeline has been evaluated only on the ERP CORE N400 word-pair judgment task; generalization to other ERP CORE components (P3, N170, MMN, ERN, LRP, N2pc) or other N400 paradigms (e.g., sentence completion) has not been tested.

---

## 9. Future Work

1. **Formal benchmark & ICA validation**: Conduct a direct subject-by-subject equivalence evaluation against the official MATLAB/ERPLAB ERP CORE outputs and validate automated `mne-icalabel` component selection against manual annotations.
2. **Behavioral priming analysis**: Analyze RT and accuracy differences between related and unrelated conditions using the existing ERP CORE event codes (`211`/`212`, `221`/`222`).
3. **Single-trial ERP–behavior linking**: Correlate single-trial N400 amplitude with trial-level reaction time to examine neural–behavioral coupling.
4. **Extension to other ERP CORE components**: Adapt the modular Python/MNE pipeline to the remaining six ERP CORE paradigms (P3, N170, MMN, ERN, LRP, N2pc).

---

## 10. Attribution & References

The dataset, experimental paradigms, and participant-specific artifact rejection parameter tables are derived from **ERP CORE** under the **[Creative Commons Attribution-ShareAlike 4.0 International License (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/)**.

* **Authors**: Emily S. Kappenman, Jaclyn L. Farrens, Wendy Zhang, Andrew X. Stewart, and Steven J. Luck
* **Repository**: [https://github.com/lucklab/ERP_CORE](https://github.com/lucklab/ERP_CORE)
* **Citation**:
  > Kappenman, E. S., Farrens, J. L., Zhang, W., Stewart, A. X., & Luck, S. J. (2021). ERP CORE: An open-access resource for human event-related potential research. *NeuroImage*, 225, 117465. https://doi.org/10.1016/j.neuroimage.2020.117465
