"""
File: passive_data_utils.py
Last edited: 2026-03-26
Description: Shared passive-data helpers for TCN, legacy GRU, and alternate baselines
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from analysis.event_detector import compute_modality_features


MIC_FEATURES = {
    "mean_rms",
    "std_rms",
    "max_rms",
    "est_speech_frac",
    "mean_peak",
    "mic_frames_total",
    "mic_overflow_frac",
}

CONFOUND_FEATURES = {
    "minute_idx",
    "evt_event_id_mean",
    "evt_event_id_std",
    "evt_fired_t_unix_ms_mean",
    "evt_fired_t_unix_ms_std",
}

CONFOUND_PREFIXES = (
    "evt_event_id",
    "evt_fired_t_unix_ms",
)

METADATA_COLS = {
    "participant_id",
    "session_id",
    "date",
    "test_index",
    "expresso_score_0_100",
}

ORDERING_COLS = {
    "window_idx",
    "minute_idx",
    "minute_index",
    "window_start_ms",
    "window_end_ms",
    "window_start_s",
    "window_end_s",
    "t_start_ms",
    "t_end_ms",
}

MASK_PREFIX = "mask__"
PASSIVE_SOURCE_FLAGS = [
    "src__context_30s",
    "src__context_60s",
    "src__has_multimodal_context",
    "src__has_sensor_summary",
]

MULTIMODAL_SIGNATURE_COLS = {
    "env_conf",
    "env_entropy",
    "social_conf",
    "mean_p_indoor",
    "mean_p_speech",
    "act_still_pct",
    "noise_loud_pct",
}

SENSOR_SIGNATURE_COLS = {
    "mean_accel_mag",
    "mean_gyro_mag",
    "mean_ir",
    "mean_gsr_volts",
    "mean_temp_ambient",
}


def is_confound(col: str) -> bool:
    if col in CONFOUND_FEATURES:
        return True
    return any(col.startswith(prefix) for prefix in CONFOUND_PREFIXES)


def sort_context_df(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["window_idx", "minute_idx", "window_start_ms", "t_start_ms"]:
        if col in df.columns:
            return df.sort_values(col).reset_index(drop=True)
    return df.reset_index(drop=True)


def load_context_df(session_dir: str) -> Tuple[pd.DataFrame, str]:
    preferred = [
        ("context_30s.csv", "context_30s.csv"),
        ("context_60s.csv", "context_60s.csv"),
    ]
    for filename, label in preferred:
        path = os.path.join(session_dir, filename)
        if os.path.exists(path):
            return pd.read_csv(path), label
    return pd.DataFrame(), ""


def select_passive_feature_cols(df: pd.DataFrame) -> List[str]:
    numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
    return [
        col
        for col in numeric_cols
        if col not in METADATA_COLS
        and col not in ORDERING_COLS
        and col not in MIC_FEATURES
        and not col.startswith("evt_")
        and not is_confound(col)
    ]


def classify_context_family(df: pd.DataFrame) -> str:
    cols = set(df.columns)
    if cols & MULTIMODAL_SIGNATURE_COLS:
        return "full"
    return "lightweight"


def build_passive_source_flags(df: pd.DataFrame, context_source: str) -> dict:
    cols = set(df.columns)
    return {
        "src__context_30s": float(context_source == "context_30s.csv"),
        "src__context_60s": float(context_source == "context_60s.csv"),
        "src__has_multimodal_context": float(bool(cols & MULTIMODAL_SIGNATURE_COLS)),
        "src__has_sensor_summary": float(bool(cols & SENSOR_SIGNATURE_COLS)),
    }


def aggregate_event_features(session_dir: str) -> Dict[str, float]:
    evt_path = os.path.join(session_dir, "event_responses.csv")
    if not os.path.exists(evt_path):
        return {}

    evt_df = pd.read_csv(evt_path)
    evt_features = compute_modality_features(evt_df)
    return {
        f"evt_{key}" if not key.startswith("evt_") else key: value
        for key, value in evt_features.items()
    }


def select_event_features(all_cols: list, merged_df: pd.DataFrame) -> List[str]:
    numeric_cols = [
        col
        for col in all_cols
        if col not in METADATA_COLS
        and np.issubdtype(merged_df[col].dtype, np.number)
    ]
    return [
        col
        for col in numeric_cols
        if col.startswith("evt_")
        and not is_confound(col)
    ]


def build_shared_core_feature_list(labels: pd.DataFrame, data_dir: str) -> List[str]:
    shared, _ = build_shared_core_feature_list_with_diagnostics(labels, data_dir)
    return shared


def build_shared_core_feature_list_with_diagnostics(labels: pd.DataFrame, data_dir: str) -> Tuple[List[str], dict]:
    full_sets: list[set[str]] = []
    light_sets: list[set[str]] = []
    diagnostics = {
        "full_session_ids": [],
        "lightweight_session_ids": [],
        "excluded_session_ids": [],
        "full_feature_intersection_count": 0,
        "lightweight_feature_intersection_count": 0,
        "shared_feature_count": 0,
    }

    for row in labels.to_dict("records"):
        session_dir = os.path.join(data_dir, row["session_id"])
        context_df, _ = load_context_df(session_dir)
        if context_df.empty:
            diagnostics["excluded_session_ids"].append(row["session_id"])
            continue
        context_df = sort_context_df(context_df)
        feature_set = set(select_passive_feature_cols(context_df))
        family = classify_context_family(context_df)
        if family == "full":
            full_sets.append(feature_set)
            diagnostics["full_session_ids"].append(row["session_id"])
        else:
            light_sets.append(feature_set)
            diagnostics["lightweight_session_ids"].append(row["session_id"])

    if not full_sets and not light_sets:
        return [], diagnostics

    family_intersections: list[set[str]] = []
    if full_sets:
        full_intersection = set.intersection(*full_sets)
        diagnostics["full_feature_intersection_count"] = len(full_intersection)
        family_intersections.append(full_intersection)
    if light_sets:
        light_intersection = set.intersection(*light_sets)
        diagnostics["lightweight_feature_intersection_count"] = len(light_intersection)
        family_intersections.append(light_intersection)

    if len(family_intersections) == 1:
        shared = family_intersections[0]
    else:
        shared = set.intersection(*family_intersections)

    shared_sorted = sorted(shared)
    diagnostics["shared_feature_count"] = len(shared_sorted)
    diagnostics["shared_features"] = shared_sorted
    return shared_sorted, diagnostics


def build_tcn_session_records(labels: pd.DataFrame, data_dir: str, feature_cols: List[str]) -> Tuple[List[dict], pd.DataFrame]:
    records: List[dict] = []
    event_rows: List[dict] = []

    for row in labels.to_dict("records"):
        session_id = row["session_id"]
        session_dir = os.path.join(data_dir, session_id)
        context_df, context_source = load_context_df(session_dir)
        if context_df.empty:
            continue

        context_df = sort_context_df(context_df)
        aligned = context_df.reindex(columns=feature_cols)
        sequence = aligned.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
        records.append(
            {
                "participant_id": row["participant_id"],
                "session_id": session_id,
                "date": row.get("date", ""),
                "test_index": row.get("test_index", np.nan),
                "label": float(row["expresso_score_0_100"]),
                "sequence": sequence,
                "context_source": context_source,
                "raw_feature_names": feature_cols,
            }
        )

        event_rows.append(
            {
                "participant_id": row["participant_id"],
                "session_id": session_id,
                "date": row.get("date", ""),
                "test_index": row.get("test_index", np.nan),
                "expresso_score_0_100": float(row["expresso_score_0_100"]),
                **aggregate_event_features(session_dir),
            }
        )

    return records, pd.DataFrame(event_rows)


def build_legacy_gru_session_records(labels: pd.DataFrame, data_dir: str) -> Tuple[List[dict], List[str], pd.DataFrame]:
    raw_passive_feature_cols: List[str] = []
    seen_passive_cols = set()
    temp_records: List[dict] = []
    event_rows: List[dict] = []

    for row in labels.to_dict("records"):
        session_id = row["session_id"]
        session_dir = os.path.join(data_dir, session_id)
        context_df, context_source = load_context_df(session_dir)
        if context_df.empty:
            continue

        context_df = sort_context_df(context_df)
        context_cols = select_passive_feature_cols(context_df)
        for col in context_cols:
            if col not in seen_passive_cols:
                raw_passive_feature_cols.append(col)
                seen_passive_cols.add(col)

        event_rows.append(
            {
                "participant_id": row["participant_id"],
                "session_id": session_id,
                "date": row.get("date", ""),
                "test_index": row.get("test_index", np.nan),
                "expresso_score_0_100": float(row["expresso_score_0_100"]),
                **aggregate_event_features(session_dir),
            }
        )

        temp_records.append(
            {
                "participant_id": row["participant_id"],
                "session_id": session_id,
                "date": row.get("date", ""),
                "test_index": row.get("test_index", np.nan),
                "label": float(row["expresso_score_0_100"]),
                "context_df": context_df[context_cols].copy(),
                "context_source": context_source,
                "source_flags": build_passive_source_flags(context_df, context_source),
            }
        )

    passive_feature_cols = raw_passive_feature_cols + [f"{MASK_PREFIX}{col}" for col in raw_passive_feature_cols] + PASSIVE_SOURCE_FLAGS

    records: List[dict] = []
    for record in temp_records:
        raw_df = record["context_df"].reindex(columns=raw_passive_feature_cols)
        raw_df = raw_df.replace([np.inf, -np.inf], np.nan)
        mask_df = raw_df.notna().astype(np.float32)
        mask_df.columns = [f"{MASK_PREFIX}{col}" for col in raw_passive_feature_cols]
        filled_raw_df = raw_df.fillna(0.0)
        source_flag_df = pd.DataFrame(
            {name: np.full(len(filled_raw_df), value, dtype=np.float32) for name, value in record["source_flags"].items()}
        )
        seq_df = pd.concat([filled_raw_df, mask_df, source_flag_df], axis=1)
        seq_df = seq_df.reindex(columns=passive_feature_cols).fillna(0.0)
        records.append(
            {
                "participant_id": record["participant_id"],
                "session_id": record["session_id"],
                "date": record["date"],
                "test_index": record["test_index"],
                "label": record["label"],
                "sequence": seq_df.to_numpy(dtype=np.float32),
                "context_source": record["context_source"],
                "raw_feature_names": raw_passive_feature_cols,
            }
        )

    return records, passive_feature_cols, pd.DataFrame(event_rows)

