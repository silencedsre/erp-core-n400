"""
Per-subject Excel parameter loading.

Reads ERP CORE parameter workbooks from `param_dir` (e.g. `N400-specifics/EEG_ERP_Processing/`),
caches loaded sheets in memory, and matches subjects by SUBID / Subject.

Supports flexible column name resolution for standard ERP CORE workbooks:
  - Interpolate_Channels_N400.xlsx
  - ICA_Prep_Values_N400.xlsx
  - AR_Parameters_for_SVT_CRAP_N400.xlsx
  - AR_Parameters_for_MW_CRAP_N400.xlsx
  - AR_Parameters_for_MW_Blinks_N400.xlsx
  - AR_Parameters_for_SL_HEOG_Stim_Pres_N400.xlsx
  - AR_Parameters_for_SL_HEOG_N400.xlsx
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import pandas as pd

# Mapping of standard internal keys to possible Excel column names
COLUMN_ALIASES: Dict[str, list[str]] = {
    "Channels": ["Name of Interpolated Channel", "Bad Chanel(s)", "Channel(s)", "Channels"],
    "AmpthValue": ["AmpthValue", "Threshold Maximum", "Threshold", "Ampth"],
    "WindowValue": ["Window Size", "WindowValue", "Window"],
    "StepValue": ["Window Step", "StepValue", "Step"],
    "ThresholdValue": ["Threshold", "Threshold Maximum", "ThresholdValue"],
    "WindowStartValue": ["Time Window Minimum", "WindowStartValue", "Start"],
    "WindowEndValue": ["Time Window Maximum", "WindowEndValue", "End"],
}


class ParamLoader:
    """Looks up per-subject values from Excel files in `param_dir`.

    Falls back to caller-supplied defaults when the file is missing, the
    subject has no row in it, or a specific column is absent from that row.
    """

    def __init__(self, param_dir: str):
        self.param_dir = Path(param_dir)
        self._file_cache: Dict[str, Optional[pd.DataFrame]] = {}

    # -- real-file discovery -------------------------------------------------
    def _resolve_path(self, filename: str) -> Optional[Path]:
        if not self.param_dir.exists():
            return None
        exact = self.param_dir / filename
        if exact.exists():
            return exact
        # Case-insensitive fallback
        target = filename.casefold()
        for candidate in self.param_dir.glob("*.xlsx"):
            if candidate.name.casefold() == target:
                return candidate
        return None

    def _get_dataframe(self, filename: str) -> Optional[pd.DataFrame]:
        if filename not in self._file_cache:
            path = self._resolve_path(filename)
            self._file_cache[filename] = pd.read_excel(path) if path is not None else None
        return self._file_cache[filename]

    @staticmethod
    def _find_subject_col(df: pd.DataFrame) -> Optional[str]:
        for col in df.columns:
            if str(col).strip().casefold() in {"subid", "subject", "sub_id", "subject_id", "id"}:
                return col
        return None

    def _match_subject_row(self, df: pd.DataFrame, subject_id: str) -> pd.DataFrame:
        """Match a subject row by exact string first ("001" == "001"), then
        fall back to numeric-stripped comparison ("001" == "1")."""
        sub_col = self._find_subject_col(df)
        if sub_col is None:
            return pd.DataFrame()

        subject_str = str(subject_id).strip()
        row = df[df[sub_col].astype(str).str.strip() == subject_str]
        if not row.empty:
            return row

        stripped = subject_str.lstrip("0") or "0"
        col_stripped = df[sub_col].astype(str).str.strip().str.lstrip("0").replace("", "0")
        return df[col_stripped == stripped]

    # -- public API -----------------------------------------------------------
    def load(
        self,
        filename: str,
        subject_id: str,
        columns: Iterable[str],
        defaults: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Return `defaults`, overridden column-by-column by the subject's
        row in `filename` when that file and row exist."""
        values = dict(defaults)
        df = self._get_dataframe(filename)
        if df is None:
            return values

        row = self._match_subject_row(df, subject_id)
        if row.empty:
            return values

        for key in columns:
            candidates = [key] + COLUMN_ALIASES.get(key, [])
            for candidate in candidates:
                if candidate in row.columns:
                    val = row[candidate].values[0]
                    if pd.notna(val):
                        values[key] = val
                        break
        return values
