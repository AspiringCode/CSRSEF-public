"""
File: context_contract_utils.py
Last edited: 2026-03-26
Description: Implements context contract utils functionality for the analysis package.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd


STRUCTURAL_COLS = {
    "session_id",
    "window_idx",
    "minute_idx",
    "window_start_ms",
    "window_end_ms",
}


def load_context_window_df(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size <= 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def _pick_structural_value(raw_df: pd.DataFrame, multi_df: pd.DataFrame, column: str) -> pd.Series:
    if column in raw_df.columns:
        return raw_df[column]
    return multi_df[column]


def merge_context_views(raw_df: pd.DataFrame, multimodal_df: pd.DataFrame, index_col: str) -> tuple[pd.DataFrame, dict]:
    report = {
        "status": "ok",
        "notes": [],
        "index_col": index_col,
        "raw_rows": int(len(raw_df)),
        "multimodal_rows": int(len(multimodal_df)),
        "merged_rows": 0,
    }

    if raw_df.empty or multimodal_df.empty:
        report["status"] = "merge_failed"
        report["notes"].append("raw_or_multimodal_empty")
        return pd.DataFrame(), report

    if index_col not in raw_df.columns or index_col not in multimodal_df.columns:
        report["status"] = "merge_failed"
        report["notes"].append("missing_index_col")
        return pd.DataFrame(), report

    raw_df = raw_df.sort_values(index_col).reset_index(drop=True)
    multimodal_df = multimodal_df.sort_values(index_col).reset_index(drop=True)

    raw_ids = raw_df[index_col].tolist()
    multi_ids = multimodal_df[index_col].tolist()
    shared_ids = sorted(set(raw_ids).intersection(multi_ids))
    if not shared_ids:
        report["status"] = "merge_failed"
        report["notes"].append("no_shared_indices")
        return pd.DataFrame(), report

    if shared_ids != list(range(min(shared_ids), max(shared_ids) + 1)):
        report["notes"].append("non_contiguous_shared_indices")

    shared_max = max(shared_ids)
    if shared_ids != list(range(shared_max + 1)):
        report["status"] = "merge_failed"
        report["notes"].append("shared_indices_not_common_prefix")
        return pd.DataFrame(), report

    if len(raw_ids) != len(multi_ids):
        report["notes"].append("trimmed_to_common_prefix")
        max_allowed_trim = max(2, int(math.ceil(0.05 * max(len(raw_ids), len(multi_ids)))))
        if abs(len(raw_ids) - len(multi_ids)) > max_allowed_trim:
            report["status"] = "merge_failed"
            report["notes"].append("material_row_count_mismatch")
            return pd.DataFrame(), report

    raw_trim = raw_df[raw_df[index_col].isin(shared_ids)].copy().reset_index(drop=True)
    multi_trim = multimodal_df[multimodal_df[index_col].isin(shared_ids)].copy().reset_index(drop=True)

    merged = raw_trim.copy()
    for column in STRUCTURAL_COLS:
        if column in raw_trim.columns or column in multi_trim.columns:
            merged[column] = _pick_structural_value(raw_trim, multi_trim, column)

    raw_extra_cols = [col for col in raw_trim.columns if col not in STRUCTURAL_COLS]
    multi_extra_cols = [col for col in multi_trim.columns if col not in STRUCTURAL_COLS]

    merged = merged[[col for col in merged.columns if col in STRUCTURAL_COLS or col in raw_extra_cols]]
    for col in raw_extra_cols:
        if col not in merged.columns:
            merged[col] = raw_trim[col]
    for col in multi_extra_cols:
        if col in merged.columns:
            if col.endswith("_raw"):
                continue
            merged[f"{col}_multimodal"] = multi_trim[col]
        else:
            merged[col] = multi_trim[col]

    ordered_cols = []
    for name in ["session_id", index_col, "window_start_ms", "window_end_ms"]:
        if name in merged.columns and name not in ordered_cols:
            ordered_cols.append(name)
    for name in merged.columns:
        if name not in ordered_cols:
            ordered_cols.append(name)
    merged = merged[ordered_cols]

    report["merged_rows"] = int(len(merged))
    return merged, report


def write_context_merge_report(out_dir: Path, report: dict) -> None:
    path = out_dir / "context_merge_report.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)


def write_merged_full_context_views(
    out_dir: Path,
    raw_30s: pd.DataFrame,
    raw_60s: pd.DataFrame,
    multimodal_30s: pd.DataFrame,
    multimodal_60s: pd.DataFrame,
) -> tuple[dict, dict]:
    merged_30s, report_30s = merge_context_views(raw_30s, multimodal_30s, "window_idx")
    merged_60s, report_60s = merge_context_views(raw_60s, multimodal_60s, "minute_idx")

    if report_30s["status"] != "ok" or report_60s["status"] != "ok":
        combined = {
            "status": "merge_failed",
            "context_30s": report_30s,
            "context_60s": report_60s,
        }
        write_context_merge_report(out_dir, combined)
        return report_30s, report_60s

    merged_30s.to_csv(out_dir / "context_30s.csv", index=False)
    merged_60s.to_csv(out_dir / "context_60s.csv", index=False)
    combined = {
        "status": "ok",
        "context_30s": report_30s,
        "context_60s": report_60s,
    }
    write_context_merge_report(out_dir, combined)
    return report_30s, report_60s

