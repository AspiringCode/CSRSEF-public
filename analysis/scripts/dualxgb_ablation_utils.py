"""
File: dualxgb_ablation_utils.py
Last edited: 2026-03-26
Description: Utilities for isolated dual-XGBoost passive multimodal ablations
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from analysis.scripts.passive_data_utils import (
    METADATA_COLS,
    aggregate_event_features,
    load_context_df,
    select_passive_feature_cols,
    sort_context_df,
)


XGB_PARAMS = dict(
    n_estimators=50,
    max_depth=3,
    learning_rate=0.05,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_alpha=1.0,
    reg_lambda=5.0,
    random_state=42,
)

MULTIMODAL_PASSIVE_BASE_FEATURES = [
    "env_conf",
    "env_entropy",
    "act_entropy",
    "social_conf",
    "mean_p_indoor",
    "mean_p_speech",
    "mean_acc_var",
    "mean_hr",
    "mean_gsr",
    "mean_blink_rate",
    "noise_quiet_pct",
    "noise_mod_pct",
    "noise_loud_pct",
    "act_still_pct",
    "act_light_pct",
    "act_active_pct",
    "noise_transitions",
    "activity_transitions",
]

PARTICIPANT_DIR_RE = re.compile(r"^(?P<participant>[PS]\d+)Score(?P<score>\d+)$")


def participant_type_from_id(participant_id: str) -> str:
    if participant_id in {"real", "synthetic"}:
        return participant_id
    if str(participant_id).startswith("P"):
        return "real"
    if str(participant_id).startswith("S"):
        return "synthetic"
    return "unknown"


def discover_testdata_inventory(testdata_dir: str) -> pd.DataFrame:
    rows: list[dict] = []
    for participant_dir in sorted(os.listdir(testdata_dir)):
        full_dir = os.path.join(testdata_dir, participant_dir)
        if not os.path.isdir(full_dir) or participant_dir == "output":
            continue
        match = PARTICIPANT_DIR_RE.match(participant_dir)
        participant_id = match.group("participant") if match else participant_dir
        score_from_dir = int(match.group("score")) if match else np.nan
        for session_id in sorted(os.listdir(full_dir)):
            session_dir = os.path.join(full_dir, session_id)
            if not os.path.isdir(session_dir):
                continue
            rows.append(
                {
                    "participant_dir": participant_dir,
                    "participant_id_disk": participant_id,
                    "score_from_dir": score_from_dir,
                    "session_id": session_id,
                    "participant_type_disk": participant_type_from_id(participant_id),
                }
            )
    return pd.DataFrame(rows)


def reconcile_labels_with_inventory(labels_path: str, testdata_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    labels_df = pd.read_csv(labels_path).copy()
    inventory_df = discover_testdata_inventory(testdata_dir)
    inventory_map = inventory_df.drop_duplicates("session_id").set_index("session_id").to_dict("index")

    notes: list[str] = []
    reconciled_rows: list[dict] = []
    seen_sessions: set[str] = set()

    for row in labels_df.to_dict("records"):
        session_id = row["session_id"]
        inventory = inventory_map.get(session_id)
        row["participant_type_label"] = participant_type_from_id(row["participant_id"])
        if inventory is None:
            row["inventory_status"] = "missing_on_disk"
            notes.append(f"labels.csv session missing on disk: {session_id}")
            continue

        seen_sessions.add(session_id)
        row["participant_id_original"] = row["participant_id"]
        row["participant_id"] = inventory["participant_id_disk"]
        row["participant_dir"] = inventory["participant_dir"]
        row["participant_type"] = inventory["participant_type_disk"]
        row["score_from_dir"] = inventory["score_from_dir"]
        row["inventory_status"] = "matched"
        row["participant_id_updated"] = row["participant_id_original"] != row["participant_id"]
        row["score_dir_mismatch"] = False

        label_score = float(row["expresso_score_0_100"])
        dir_score = inventory["score_from_dir"]
        if pd.notna(dir_score) and float(dir_score) != label_score:
            row["score_dir_mismatch"] = True
            notes.append(
                "Score mismatch kept from labels.csv for "
                f"{session_id}: label={label_score:.0f}, dir={float(dir_score):.0f}"
            )

        if row["participant_id_updated"]:
            notes.append(
                f"Participant remapped for {session_id}: {row['participant_id_original']} -> {row['participant_id']}"
            )

        reconciled_rows.append(row)

    unlabeled_sessions = sorted(set(inventory_df["session_id"]) - seen_sessions)
    for session_id in unlabeled_sessions:
        inventory = inventory_map[session_id]
        notes.append(
            "Unlabeled on-disk session excluded from ablation: "
            f"{inventory['participant_dir']}/{session_id}"
        )

    reconciled_df = pd.DataFrame(reconciled_rows)
    if not reconciled_df.empty:
        reconciled_df = reconciled_df.sort_values(["participant_id", "date", "session_id"]).reset_index(drop=True)
    inventory_with_labels = inventory_df.merge(
        reconciled_df[["session_id", "participant_id_original", "participant_id", "expresso_score_0_100"]]
        if not reconciled_df.empty
        else pd.DataFrame(columns=["session_id", "participant_id_original", "participant_id", "expresso_score_0_100"]),
        on="session_id",
        how="left",
    )
    inventory_with_labels["label_status"] = np.where(
        inventory_with_labels["participant_id"].notna(),
        "used",
        "unlabeled_on_disk",
    )
    return reconciled_df, inventory_with_labels, notes


def load_dual_xgb_session_data(data_dir: str, labels_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    passive_rows: list[dict] = []
    passive_feature_cols: list[str] = []
    seen_passive_cols: set[str] = set()
    event_rows: list[dict] = []

    for row in labels_df.to_dict("records"):
        session_id = row["session_id"]
        session_dir = os.path.join(data_dir, session_id)
        context_df, context_source = load_context_df(session_dir)
        if context_df.empty:
            continue

        context_df = sort_context_df(context_df)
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
    return passive_df, passive_feature_cols, event_df


def apply_participant_zscores(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for feature in feature_cols:
        z_col = f"z_{feature}"
        df[z_col] = 0.0
        for participant_id in df["participant_id"].unique():
            mask = df["participant_id"] == participant_id
            vals = pd.to_numeric(df.loc[mask, feature], errors="coerce")
            mean = vals.mean()
            std = vals.std(ddof=0)
            if pd.isna(std) or std < 1e-12:
                df.loc[mask, z_col] = 0.0
            else:
                df.loc[mask, z_col] = (vals - mean) / std
    return df


def build_passive_feature_variants(passive_df: pd.DataFrame, base_feature_cols: list[str], include_zscores: bool) -> dict[str, dict]:
    available_base = [feature for feature in base_feature_cols if feature in passive_df.columns]
    multimodal_base = [feature for feature in MULTIMODAL_PASSIVE_BASE_FEATURES if feature in available_base]
    multimodal_all = list(multimodal_base)
    if include_zscores:
        multimodal_all.extend(
            f"z_{feature}" for feature in multimodal_base if f"z_{feature}" in passive_df.columns
        )

    full_features = list(available_base)
    if include_zscores:
        full_features.extend(f"z_{feature}" for feature in available_base if f"z_{feature}" in passive_df.columns)

    no_multimodal_features = [feature for feature in full_features if feature not in set(multimodal_all)]
    multimodal_only_features = [feature for feature in full_features if feature in set(multimodal_all)]

    return {
        "full_passive": {
            "label": "Full passive feature set",
            "feature_cols": full_features,
            "multimodal_feature_cols": multimodal_all,
        },
        "no_multimodal_passive": {
            "label": "No-multimodal passive set",
            "feature_cols": no_multimodal_features,
            "multimodal_feature_cols": multimodal_all,
        },
        "multimodal_only_passive": {
            "label": "Multimodal-only passive set",
            "feature_cols": multimodal_only_features,
            "multimodal_feature_cols": multimodal_all,
        },
    }


def compute_regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    if len(actual) == 0:
        return {"mae": np.nan, "rmse": np.nan, "r2": np.nan}
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if len(actual) >= 2 else np.nan,
    }


def inverse_mae_alpha(passive_mae: float, event_mae: float) -> float:
    if np.isnan(passive_mae) or np.isnan(event_mae):
        return 1.0 if np.isnan(event_mae) else 0.0
    safe_passive = max(passive_mae, 0.01)
    safe_event = max(event_mae, 0.01)
    return float((1.0 / safe_passive) / ((1.0 / safe_passive) + (1.0 / safe_event)))


def fit_xgb_regressor(train_X: np.ndarray, train_y: np.ndarray) -> xgb.XGBRegressor:
    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(train_X, train_y)
    return model


def _prepare_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    return df.reindex(columns=feature_cols).apply(pd.to_numeric, errors="coerce").fillna(0.0)


def run_lopo_xgb(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    permutation_block_cols: list[str] | None = None,
    permutation_repeats: int = 32,
    seed: int = 42,
) -> tuple[float, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return np.nan, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    feature_cols = [feature for feature in feature_cols if feature in df.columns]
    X_df = _prepare_frame(df, feature_cols)
    y = df["expresso_score_0_100"].to_numpy(dtype=np.float32)
    participants = df["participant_id"].astype(str).to_numpy()
    sessions = df["session_id"].astype(str).to_numpy()
    participant_types = df["participant_type"].astype(str).to_numpy()
    unique_participants = sorted(set(participants))

    rng = np.random.default_rng(seed)
    prediction_rows: list[dict] = []
    fold_rows: list[dict] = []
    permutation_rows: list[dict] = []
    fold_maes: list[float] = []

    block_cols = [feature for feature in (permutation_block_cols or []) if feature in feature_cols]
    block_indices = [feature_cols.index(feature) for feature in block_cols]

    X = X_df.to_numpy(dtype=np.float32)
    for fold_index, hold_participant in enumerate(unique_participants, start=1):
        train_mask = participants != hold_participant
        test_mask = participants == hold_participant
        model = fit_xgb_regressor(X[train_mask], y[train_mask])
        preds = model.predict(X[test_mask])
        actual = y[test_mask]
        fold_mae = float(mean_absolute_error(actual, preds))
        fold_maes.append(fold_mae)

        baseline_perm_mae = np.nan
        permutation_delta = np.nan
        if block_indices:
            if int(train_mask.sum()) >= 1:
                perm_maes = []
                baseline_perm_mae = fold_mae
                for _ in range(permutation_repeats):
                    permuted_X = X[test_mask].copy()
                    sampled_train_rows = rng.integers(0, X[train_mask].shape[0], size=permuted_X.shape[0])
                    permuted_X[:, block_indices] = X[train_mask][sampled_train_rows][:, block_indices]
                    perm_preds = model.predict(permuted_X)
                    perm_maes.append(float(mean_absolute_error(actual, perm_preds)))
                permutation_delta = float(np.mean(perm_maes) - baseline_perm_mae)
            else:
                baseline_perm_mae = fold_mae
                permutation_delta = 0.0

        fold_rows.append(
            {
                "fold": fold_index,
                "participant_id": hold_participant,
                "participant_type": participant_types[test_mask][0],
                "session_count": int(test_mask.sum()),
                "mae": fold_mae,
                "permutation_baseline_mae": baseline_perm_mae,
                "permutation_mae_delta": permutation_delta,
            }
        )

        if block_indices:
            permutation_rows.append(
                {
                    "fold": fold_index,
                    "participant_id": hold_participant,
                    "participant_type": participant_types[test_mask][0],
                    "session_count": int(test_mask.sum()),
                    "multimodal_feature_count": len(block_cols),
                    "baseline_mae": baseline_perm_mae,
                    "mae_delta_after_permutation": permutation_delta,
                }
            )

        test_sessions = sessions[test_mask]
        test_types = participant_types[test_mask]
        for session_id, participant_type, actual_value, pred_value in zip(test_sessions, test_types, actual, preds):
            prediction_rows.append(
                {
                    "fold": fold_index,
                    "participant_id": hold_participant,
                    "participant_type": participant_type,
                    "session_id": session_id,
                    "actual": float(actual_value),
                    "predicted": float(pred_value),
                    "error": float(abs(actual_value - pred_value)),
                }
            )

    return (
        float(np.mean(fold_maes)) if fold_maes else np.nan,
        pd.DataFrame(prediction_rows),
        pd.DataFrame(fold_rows),
        pd.DataFrame(permutation_rows),
    )


def run_train_test_xgb(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[float, pd.DataFrame, pd.DataFrame]:
    if train_df.empty or test_df.empty:
        return np.nan, pd.DataFrame(), pd.DataFrame()

    feature_cols = [feature for feature in feature_cols if feature in train_df.columns or feature in test_df.columns]
    train_X = _prepare_frame(train_df, feature_cols).to_numpy(dtype=np.float32)
    test_X = _prepare_frame(test_df, feature_cols).to_numpy(dtype=np.float32)
    train_y = train_df["expresso_score_0_100"].to_numpy(dtype=np.float32)
    test_y = test_df["expresso_score_0_100"].to_numpy(dtype=np.float32)
    model = fit_xgb_regressor(train_X, train_y)
    preds = model.predict(test_X)
    mae = float(mean_absolute_error(test_y, preds))

    prediction_rows = pd.DataFrame(
        {
            "fold": 1,
            "participant_id": test_df["participant_id"].astype(str).to_numpy(),
            "participant_type": test_df["participant_type"].astype(str).to_numpy(),
            "session_id": test_df["session_id"].astype(str).to_numpy(),
            "actual": test_y.astype(float),
            "predicted": preds.astype(float),
            "error": np.abs(test_y - preds).astype(float),
        }
    )
    fold_rows = (
        prediction_rows.groupby(["participant_id", "participant_type"], as_index=False)
        .agg(session_count=("session_id", "size"), mae=("error", "mean"))
    )
    fold_rows.insert(0, "fold", np.arange(1, len(fold_rows) + 1))
    return mae, prediction_rows, fold_rows


def build_event_feature_columns(event_df: pd.DataFrame) -> list[str]:
    if event_df.empty:
        return []
    feature_cols: list[str] = []
    for col in event_df.columns.tolist():
        if col in METADATA_COLS or col == "participant_type":
            continue
        if col.startswith("evt_") and pd.api.types.is_numeric_dtype(event_df[col]):
            feature_cols.append(col)
    return feature_cols


def combine_prediction_frames(
    passive_predictions: pd.DataFrame,
    event_predictions: pd.DataFrame,
    alpha: float,
) -> pd.DataFrame:
    event_cols = event_predictions.rename(
        columns={
            "predicted": "event_predicted",
            "error": "event_error",
        }
    )[
        ["participant_id", "session_id", "event_predicted", "event_error"]
    ]
    merged = passive_predictions.rename(
        columns={
            "predicted": "passive_predicted",
            "error": "passive_error",
        }
    ).merge(event_cols, on=["participant_id", "session_id"], how="left")

    merged["participant_type"] = merged["participant_type"].fillna(
        merged["participant_id"].map(participant_type_from_id)
    )
    merged["combined_predicted"] = np.where(
        merged["event_predicted"].notna(),
        alpha * merged["passive_predicted"] + (1.0 - alpha) * merged["event_predicted"],
        merged["passive_predicted"],
    )
    merged["combined_error"] = (merged["actual"] - merged["combined_predicted"]).abs()
    return merged


def summarize_participants(predictions_df: pd.DataFrame) -> pd.DataFrame:
    if predictions_df.empty:
        return pd.DataFrame()
    grouped = predictions_df.groupby(["participant_id", "participant_type"], as_index=False).agg(
        session_count=("session_id", "size"),
        actual_mean=("actual", "mean"),
        passive_mean=("passive_predicted", "mean"),
        event_mean=("event_predicted", "mean"),
        combined_mean=("combined_predicted", "mean"),
        passive_mae=("passive_error", "mean"),
        event_mae=("event_error", "mean"),
        combined_mae=("combined_error", "mean"),
    )
    return grouped.sort_values(["participant_type", "participant_id"]).reset_index(drop=True)


def summarize_fold_combined(predictions_df: pd.DataFrame) -> pd.DataFrame:
    if predictions_df.empty:
        return pd.DataFrame()
    grouped = predictions_df.groupby(["fold", "participant_id", "participant_type"], as_index=False).agg(
        session_count=("session_id", "size"),
        passive_mae=("passive_error", "mean"),
        event_mae=("event_error", "mean"),
        combined_mae=("combined_error", "mean"),
    )
    return grouped.sort_values(["fold", "participant_id"]).reset_index(drop=True)

