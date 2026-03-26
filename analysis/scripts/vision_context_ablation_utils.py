"""
File: vision_context_ablation_utils.py
Last edited: 2026-03-26
Description: Helpers for the isolated dual-XGBoost vision-context ablation
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.scripts.dualxgb_ablation_utils import participant_type_from_id
from analysis.scripts.passive_data_utils import load_context_df, select_passive_feature_cols, sort_context_df


VISION_CONTEXT_BASE_FEATURES = [
    "env_conf",
    "env_entropy",
    "act_entropy",
    "mean_p_indoor",
    "mean_acc_var",
    "mean_hr",
    "mean_gsr",
    "mean_blink_rate",
    "act_still_pct",
    "act_light_pct",
    "act_active_pct",
    "activity_transitions",
]

AUDIO_LEFTOVER_BASE_FEATURES = [
    "mean_p_speech",
    "noise_quiet_pct",
    "noise_mod_pct",
    "noise_loud_pct",
    "noise_transitions",
    "social_conf",
]

STRICT_VISION_CONTEXT_BASE_FEATURES = [
    "env_conf",
    "env_entropy",
    "act_entropy",
    "mean_p_indoor",
    "act_still_pct",
    "act_light_pct",
    "act_active_pct",
    "activity_transitions",
]

EMBEDDING_COLS = ["embedding_summary", "vision_embedding_summary"]


def raw_session_dir(row: dict, testdata_dir: str) -> Path:
    participant_dir = row.get("participant_dir")
    if not participant_dir:
        raise ValueError(f"Missing participant_dir for session {row.get('session_id')}")
    return Path(testdata_dir) / participant_dir / row["session_id"]


def session_has_video(session_dir: Path) -> bool:
    return any(session_dir.glob(ext) for ext in ("*.mp4", "*.avi", "*.h264"))


def discover_refresh_sessions(labels_df: pd.DataFrame, testdata_dir: str) -> pd.DataFrame:
    rows: list[dict] = []
    for row in labels_df.to_dict("records"):
        session_dir = raw_session_dir(row, testdata_dir)
        has_video = session_has_video(session_dir)
        participant_type = participant_type_from_id(row["participant_id"])
        rows.append(
            {
                "participant_id": row["participant_id"],
                "participant_type": participant_type,
                "participant_dir": row.get("participant_dir", ""),
                "session_id": row["session_id"],
                "raw_session_dir": str(session_dir),
                "has_video": has_video,
                "refresh_full_context": bool(has_video and participant_type == "real"),
            }
        )
    return pd.DataFrame(rows).sort_values(["participant_id", "session_id"]).reset_index(drop=True)


def seed_experiment_output(source_output_dir: str, target_output_dir: str, session_ids: list[str]) -> None:
    target_root = Path(target_output_dir)
    target_root.mkdir(parents=True, exist_ok=True)
    for session_id in session_ids:
        src = Path(source_output_dir) / session_id
        dst = target_root / session_id
        if not src.exists():
            continue
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)


def refresh_full_context_outputs(
    labels_df: pd.DataFrame,
    refresh_df: pd.DataFrame,
    *,
    source_output_dir: str,
    target_output_dir: str,
    testdata_dir: str,
    device: str = "cpu",
) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    session_ids = labels_df["session_id"].tolist()
    seed_experiment_output(source_output_dir, target_output_dir, session_ids)

    rows_to_refresh = refresh_df[refresh_df["refresh_full_context"]].copy()
    if rows_to_refresh.empty:
        notes.append("No video-capable labeled sessions were found to refresh.")
        return refresh_df.copy(), notes

    from analysis.context_encoder.pipeline import ContextPipeline

    pipeline = ContextPipeline(output_dir=target_output_dir, device=device)
    refreshed_rows: list[dict] = []
    for row in rows_to_refresh.to_dict("records"):
        session_id = row["session_id"]
        session_dir = raw_session_dir(row, testdata_dir)
        try:
            pipeline.process_session(str(session_dir))
            notes.append(f"Refreshed full context for {session_id}")
            row["refresh_status"] = "processed"
        except Exception as exc:
            notes.append(f"Refresh failed for {session_id}: {exc}")
            row["refresh_status"] = "failed"

        source_event = Path(source_output_dir) / session_id / "event_responses.csv"
        target_event = Path(target_output_dir) / session_id / "event_responses.csv"
        if source_event.exists():
            shutil.copy2(source_event, target_event)
            notes.append(f"Copied baseline event file for {session_id}")
        refreshed_rows.append(row)

    refreshed_status_df = refresh_df.copy()
    refreshed_status_df["refresh_status"] = np.where(
        refreshed_status_df["refresh_full_context"],
        "pending",
        "not_requested",
    )
    if refreshed_rows:
        refreshed_status_df = refreshed_status_df.drop(columns=["refresh_status"], errors="ignore").merge(
            pd.DataFrame(refreshed_rows)[["session_id", "refresh_status"]],
            on="session_id",
            how="left",
        )
        refreshed_status_df["refresh_status"] = refreshed_status_df["refresh_status"].fillna("not_requested")

    return refreshed_status_df, notes


def parse_embedding_value(value) -> np.ndarray | None:
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        return np.asarray(parsed, dtype=np.float32)
    if isinstance(value, (list, tuple, np.ndarray)):
        return np.asarray(value, dtype=np.float32)
    return None


def embeddings_redundant(df: pd.DataFrame, left: str, right: str, tol: float = 1e-6) -> bool:
    if left not in df.columns or right not in df.columns:
        return False
    for left_value, right_value in zip(df[left], df[right]):
        left_vec = parse_embedding_value(left_value)
        right_vec = parse_embedding_value(right_value)
        if left_vec is None or right_vec is None:
            continue
        if left_vec.shape != right_vec.shape:
            return False
        return bool(np.allclose(left_vec, right_vec, atol=tol, rtol=0.0))
    return False


def expand_embedding_columns(context_df: pd.DataFrame, session_id: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = context_df.copy()
    notes: list[str] = []
    expanded_feature_cols: list[str] = []

    available = [col for col in EMBEDDING_COLS if col in df.columns]
    if not available:
        return df, expanded_feature_cols, notes

    chosen_cols = list(available)
    if "embedding_summary" in available and "vision_embedding_summary" in available:
        if embeddings_redundant(df, "embedding_summary", "vision_embedding_summary"):
            chosen_cols = ["embedding_summary"]
            notes.append(
                f"{session_id}: vision_embedding_summary was redundant with embedding_summary and was not duplicated."
            )

    for col in chosen_cols:
        vectors = [parse_embedding_value(value) for value in df[col].tolist()]
        valid_vectors = [vector for vector in vectors if vector is not None and vector.size > 0]
        if not valid_vectors:
            notes.append(f"{session_id}: {col} was present but could not be parsed into numeric vectors.")
            continue

        dim = int(valid_vectors[0].shape[0])
        matrix = np.full((len(vectors), dim), np.nan, dtype=np.float32)
        for idx, vector in enumerate(vectors):
            if vector is None or vector.shape[0] != dim:
                continue
            matrix[idx, :] = vector

        feature_cols = [f"{col}__{idx:03d}" for idx in range(dim)]
        for idx, feature_name in enumerate(feature_cols):
            df[feature_name] = matrix[:, idx]
        expanded_feature_cols.extend(feature_cols)

    return df, expanded_feature_cols, notes


def load_dual_xgb_data_with_embeddings(data_dir: str, labels_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], pd.DataFrame, list[str]]:
    from analysis.scripts.dualxgb_ablation_utils import load_dual_xgb_session_data
    from analysis.scripts.passive_data_utils import aggregate_event_features

    passive_rows: list[dict] = []
    passive_feature_cols: list[str] = []
    seen_passive_cols: set[str] = set()
    event_rows: list[dict] = []
    notes: list[str] = []

    for row in labels_df.to_dict("records"):
        session_id = row["session_id"]
        session_dir = os.path.join(data_dir, session_id)
        context_df, context_source = load_context_df(session_dir)
        if context_df.empty:
            notes.append(f"{session_id}: missing context output in experiment data dir.")
            continue

        context_df = sort_context_df(context_df)
        context_df, _, embed_notes = expand_embedding_columns(context_df, session_id)
        notes.extend(embed_notes)
        context_cols = select_passive_feature_cols(context_df)
        for col in context_cols:
            if col not in seen_passive_cols:
                passive_feature_cols.append(col)
                seen_passive_cols.add(col)

        session_frame = context_df.reindex(columns=context_cols).replace([np.inf, -np.inf], np.nan)
        feature_means = session_frame.mean(axis=0, skipna=True).fillna(0.0)

        passive_row = {
            "participant_id": row["participant_id"],
            "session_id": session_id,
            "date": row.get("date", ""),
            "test_index": row.get("test_index", np.nan),
            "expresso_score_0_100": float(row["expresso_score_0_100"]),
            "participant_type": row.get("participant_type", participant_type_from_id(row["participant_id"])),
            "context_source": context_source,
        }
        passive_row.update({feat: float(feature_means[feat]) for feat in context_cols})
        passive_rows.append(passive_row)

        event_rows.append(
            {
                "participant_id": row["participant_id"],
                "session_id": session_id,
                "date": row.get("date", ""),
                "test_index": row.get("test_index", np.nan),
                "expresso_score_0_100": float(row["expresso_score_0_100"]),
                "participant_type": row.get("participant_type", participant_type_from_id(row["participant_id"])),
                **aggregate_event_features(session_dir),
            }
        )

    passive_df = pd.DataFrame(passive_rows)
    event_df = pd.DataFrame(event_rows)
    return passive_df, passive_feature_cols, event_df, notes


def build_vision_feature_variants(passive_df: pd.DataFrame, base_feature_cols: list[str], include_zscores: bool) -> dict[str, dict]:
    available_base = [feature for feature in base_feature_cols if feature in passive_df.columns]
    embedding_base = [
        feature
        for feature in available_base
        if feature.startswith("embedding_summary__") or feature.startswith("vision_embedding_summary__")
    ]

    vision_base = [feature for feature in VISION_CONTEXT_BASE_FEATURES if feature in available_base] + embedding_base
    strict_embedding_base = [
        feature
        for feature in embedding_base
        if feature.startswith("embedding_summary__") or feature.startswith("vision_embedding_summary__")
    ]
    strict_vision_base = [feature for feature in STRICT_VISION_CONTEXT_BASE_FEATURES if feature in available_base] + strict_embedding_base
    audio_leftover_base = [feature for feature in AUDIO_LEFTOVER_BASE_FEATURES if feature in available_base]

    full_features = list(available_base)
    if include_zscores:
        full_features.extend(f"z_{feature}" for feature in available_base if f"z_{feature}" in passive_df.columns)

    def with_z(features: list[str]) -> list[str]:
        all_features = list(features)
        if include_zscores:
            all_features.extend(f"z_{feature}" for feature in features if f"z_{feature}" in passive_df.columns)
        return all_features

    vision_all = with_z(vision_base)
    strict_vision_all = with_z(strict_vision_base)
    audio_leftover_all = with_z(audio_leftover_base)
    exclude_from_no_vision = set(vision_all) | set(audio_leftover_all)

    return {
        "full_passive": {
            "label": "Full passive feature set",
            "feature_cols": full_features,
            "vision_feature_cols": vision_all,
            "audio_leftover_feature_cols": audio_leftover_all,
            "group_note": "All current passive features, including vision context and audio-leftover placeholders.",
        },
        "no_vision_context_passive": {
            "label": "No-vision-context passive set",
            "feature_cols": [feature for feature in full_features if feature not in exclude_from_no_vision],
            "vision_feature_cols": vision_all,
            "audio_leftover_feature_cols": audio_leftover_all,
            "group_note": "Drops the vision-context block and also removes audio-leftover placeholders.",
        },
        "vision_context_only_passive": {
            "label": "Vision-context-only passive set",
            "feature_cols": [feature for feature in full_features if feature in set(vision_all)],
            "vision_feature_cols": vision_all,
            "audio_leftover_feature_cols": audio_leftover_all,
            "group_note": "Keeps the post-audio-disable vision-context block, including embedding-derived dimensions.",
        },
        "vision_context_only_strict": {
            "label": "Vision-context-only strict",
            "feature_cols": [feature for feature in full_features if feature in set(strict_vision_all)],
            "vision_feature_cols": strict_vision_all,
            "audio_leftover_feature_cols": audio_leftover_all,
            "group_note": "Keeps only the most clearly visual/contextual fields and the vision embedding dimensions.",
        },
    }

