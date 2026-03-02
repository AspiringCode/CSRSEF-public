"""
train_predictor.py. Last edited: 2026-03-01
Two-model XGBoost training with baseline z-scoring and LOO-participant CV.

Trains separate Passive and Event XGBoost models, computes inverse-MAE
blend weight alpha, and outputs per-model LOOCV diagnostics.

Usage:
    python -m analysis.scripts.train_predictor \
        --data_dir ./output \
        --labels_csv ./labels.csv \
        --output_model_dir ./models

Labels CSV schema:
    participant_id, session_id, date, expresso_score_0_100, test_index
"""

import os
import argparse
import numpy as np
import pandas as pd
from typing import Tuple, List

# ── Feature exclusion lists ──────────────────────────────────────

# Mic features excluded (no microphone hardware)
MIC_FEATURES = {
    "mean_rms", "std_rms", "max_rms", "est_speech_frac",
    "mean_peak", "mic_frames_total", "mic_overflow_frac",
}

# Confound features excluded from both models (exact match)
CONFOUND_FEATURES = {
    "minute_idx",
    "evt_event_id_mean", "evt_event_id_std",
    "evt_fired_t_unix_ms_mean", "evt_fired_t_unix_ms_std",
}

# Confound prefixes — any column starting with these is excluded
CONFOUND_PREFIXES = (
    "evt_event_id",
    "evt_fired_t_unix_ms",
)

# Metadata columns (never used as features)
METADATA_COLS = {
    "participant_id", "session_id", "date", "test_index",
    "expresso_score_0_100",
}

# ── XGBoost hyperparameters ──────────────────────────────────────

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


# ── Baseline z-scoring ──────────────────────────────────────────

def apply_participant_zscores(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """
    Per-participant z-score normalization.

    For each participant, compute mean/std of each feature across their
    sessions, then add z_{feature} columns.  Zero-variance features get
    z = 0.0.  Raw features are kept alongside z-scored ones.
    """
    df = df.copy()
    for feat in feature_cols:
        z_col = f"z_{feat}"
        df[z_col] = 0.0

        for pid in df["participant_id"].unique():
            mask = df["participant_id"] == pid
            vals = df.loc[mask, feat]
            mean = vals.mean()
            std = vals.std(ddof=0)
            if std < 1e-12:
                df.loc[mask, z_col] = 0.0
            else:
                df.loc[mask, z_col] = (vals - mean) / std

    return df


# ── Data loading ─────────────────────────────────────────────────

def load_training_data(data_dir: str, labels_path: str) -> pd.DataFrame:
    """
    Loads and joins session-level features with labels.
    Aggregates 60s windows to session-level means.
    """
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    labels = pd.read_csv(labels_path)
    required_cols = ["participant_id", "session_id", "expresso_score_0_100"]
    missing = [c for c in required_cols if c not in labels.columns]
    if missing:
        raise ValueError(f"Labels CSV missing columns: {missing}")

    all_sessions = []
    for session_id in labels['session_id'].unique():
        session_dir = os.path.join(data_dir, session_id)
        ctx_path = os.path.join(session_dir, "context_60s.csv")

        if not os.path.exists(ctx_path):
            print(f"Warning: No context_60s.csv for session {session_id}, skipping")
            continue

        ctx_df = pd.read_csv(ctx_path)

        # Aggregate to session-level (mean of all minutes)
        numeric_cols = ctx_df.select_dtypes(include=[np.number]).columns
        session_agg = ctx_df[numeric_cols].mean().to_dict()
        session_agg["session_id"] = session_id

        # Add event features if available
        evt_path = os.path.join(session_dir, "event_responses.csv")
        if os.path.exists(evt_path):
            evt_df = pd.read_csv(evt_path)
            numeric_evt = evt_df.select_dtypes(include=[np.number]).columns
            for col in numeric_evt:
                evt_key = f"evt_{col}" if not col.startswith("evt_") else col
                session_agg[evt_key] = evt_df[col].mean()
            # Add event count
            session_agg["evt_count"] = len(evt_df)

        all_sessions.append(session_agg)

    if not all_sessions:
        raise ValueError("No valid sessions found in data_dir")

    features_df = pd.DataFrame(all_sessions)

    # Join with labels
    merged = labels.merge(features_df, on="session_id", how="inner")
    print(f"Loaded {len(merged)} session-label pairs from {len(labels)} labels")

    return merged


# ── Feature selection ────────────────────────────────────────────

def select_features(
    all_cols: list,
    merged_df: pd.DataFrame,
) -> Tuple[List[str], List[str]]:
    """
    Split numeric columns into passive and event feature lists,
    excluding mic, confound, and metadata columns.
    """
    numeric_cols = [
        c for c in all_cols
        if c not in METADATA_COLS
        and merged_df[c].dtype in [np.float64, np.int64, float, int]
    ]

    def _is_confound(col: str) -> bool:
        if col in CONFOUND_FEATURES:
            return True
        return any(col.startswith(p) for p in CONFOUND_PREFIXES)

    passive = [
        c for c in numeric_cols
        if not c.startswith("evt_")
        and c not in MIC_FEATURES
        and not _is_confound(c)
    ]

    event = [
        c for c in numeric_cols
        if c.startswith("evt_")
        and not _is_confound(c)
    ]

    return passive, event


# ── Per-model training + LOO-CV ──────────────────────────────────

def _train_single_model(
    merged_df: pd.DataFrame,
    feature_cols: list,
    model_name: str,
    output_dir: str,
) -> Tuple[float, list]:
    """
    Train one XGBoost model with leave-one-participant-out CV.

    Returns:
        (mean_mae, loocv_rows)
        where loocv_rows = list of dicts with fold/participant/session/actual/predicted/error
    """
    from sklearn.metrics import mean_absolute_error
    import xgboost as xgb
    import joblib

    target_col = "expresso_score_0_100"

    # Include z-scored versions of these features too
    z_cols = [f"z_{c}" for c in feature_cols if f"z_{c}" in merged_df.columns]
    all_feat_cols = feature_cols + z_cols

    X = merged_df[all_feat_cols].fillna(0).values
    y = merged_df[target_col].values
    groups = merged_df["participant_id"].values
    sessions = merged_df["session_id"].values
    unique_pids = sorted(set(groups))

    print(f"\nTraining {model_name}")
    print(f"  Features: {len(all_feat_cols)} ({len(feature_cols)} raw + {len(z_cols)} z-scored)")
    print(f"  Samples:  {len(X)}")
    print(f"  Participants: {len(unique_pids)}")

    if len(unique_pids) < 2:
        print(f"  Only 1 participant — training on all data (no CV possible)")
        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X, y)
        preds = model.predict(X)
        mae = mean_absolute_error(y, preds)
        print(f"  In-sample MAE: {mae:.2f}")

        # Save
        model_path = os.path.join(output_dir, f"{model_name}.joblib")
        joblib.dump(model, model_path)
        _save_feature_meta(all_feat_cols, model_path)
        _save_diagnostics(model, all_feat_cols, X, y, model_name, output_dir)

        rows = [
            {
                "fold": 1,
                "participant": groups[i],
                "session": sessions[i],
                "actual": float(y[i]),
                "predicted": float(preds[i]),
                "error": float(abs(y[i] - preds[i])),
            }
            for i in range(len(y))
        ]
        return mae, rows

    # Leave-one-participant-out CV
    loocv_rows = []
    fold_maes = []

    for fold_i, hold_pid in enumerate(unique_pids):
        train_mask = groups != hold_pid
        test_mask = groups == hold_pid

        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X[train_mask], y[train_mask])
        preds = model.predict(X[test_mask])
        fold_mae = mean_absolute_error(y[test_mask], preds)
        fold_maes.append(fold_mae)

        test_sessions = sessions[test_mask]
        test_actual = y[test_mask]
        for j in range(len(preds)):
            loocv_rows.append({
                "fold": fold_i + 1,
                "participant": hold_pid,
                "session": test_sessions[j],
                "actual": float(test_actual[j]),
                "predicted": float(preds[j]),
                "error": float(abs(test_actual[j] - preds[j])),
            })

        print(f"  Fold {fold_i+1} (hold={hold_pid}): MAE = {fold_mae:.2f}")

    mean_mae = float(np.mean(fold_maes))
    print(f"\n  Mean MAE ({model_name}): {mean_mae:.2f} ± {np.std(fold_maes):.2f}")

    # Train final model on ALL data
    final_model = xgb.XGBRegressor(**XGB_PARAMS)
    final_model.fit(X, y)

    model_path = os.path.join(output_dir, f"{model_name}.joblib")
    joblib.dump(final_model, model_path)
    print(f"  Saved {model_path}")
    _save_feature_meta(all_feat_cols, model_path)
    _save_diagnostics(final_model, all_feat_cols, X, y, model_name, output_dir)

    return mean_mae, loocv_rows


def _save_feature_meta(feature_cols: list, model_path: str):
    """Save feature name list alongside model."""
    meta_path = model_path.replace(".joblib", "_features.txt")
    with open(meta_path, "w") as f:
        f.write("\n".join(feature_cols))
    print(f"  Saved feature list to {meta_path}")


def _save_diagnostics(
    model, feature_cols: list, X, y, model_name: str, output_dir: str
):
    """
    Save per-model feature_importances.csv and feature_correlations.csv.
    """
    # Feature importances from XGBoost
    importances = model.feature_importances_
    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importances,
        "importance_pct": (importances / importances.sum() * 100).round(2),
    }).sort_values("importance", ascending=False)
    imp_path = os.path.join(output_dir, f"{model_name}_feature_importances.csv")
    imp_df.to_csv(imp_path, index=False)
    print(f"  Saved {imp_path}")

    # Feature-target Pearson correlations
    corrs = []
    for i, feat in enumerate(feature_cols):
        col_vals = X[:, i]
        if np.std(col_vals) < 1e-12:
            r = 0.0
        else:
            r = float(np.corrcoef(col_vals, y)[0, 1])
            if np.isnan(r):
                r = 0.0
        corrs.append({"feature": feat, "pearson_r": round(r, 4)})
    corr_df = pd.DataFrame(corrs).sort_values("pearson_r", key=abs, ascending=False)
    corr_path = os.path.join(output_dir, f"{model_name}_feature_correlations.csv")
    corr_df.to_csv(corr_path, index=False)
    print(f"  Saved {corr_path}")


# ── Main orchestrator ────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Train Cognitive Predictor (two-model split)")
    ap.add_argument("--data_dir", required=True,
                     help="Directory containing session output folders")
    ap.add_argument("--labels_csv", required=True,
                     help="Path to labels.csv")
    ap.add_argument("--output_model_dir", default="./models",
                     help="Where to save trained models")
    args = ap.parse_args()

    os.makedirs(args.output_model_dir, exist_ok=True)

    # 1. Load data
    merged = load_training_data(args.data_dir, args.labels_csv)

    # 2. Feature selection
    passive_feats, event_feats = select_features(merged.columns.tolist(), merged)
    print(f"\nPassive features ({len(passive_feats)}): {passive_feats}")
    print(f"Event features   ({len(event_feats)}):  {event_feats}")

    # 3. Baseline z-scoring
    all_raw_feats = passive_feats + event_feats
    merged = apply_participant_zscores(merged, all_raw_feats)
    print(f"\nAdded z-scored features. Total columns: {len(merged.columns)}")

    # 4. Train passive model
    mae_passive, rows_passive = _train_single_model(
        merged, passive_feats, "passive_predictor", args.output_model_dir
    )

    # 5. Train event model
    if event_feats:
        mae_event, rows_event = _train_single_model(
            merged, event_feats, "event_predictor", args.output_model_dir
        )
    else:
        print("\nNo event features found — skipping event model.")
        mae_event = None
        rows_event = []

    # 6. Compute blend weight α = inv-MAE(passive) / (inv-MAE(passive) + inv-MAE(event))
    if mae_event is not None and mae_event > 0 and mae_passive > 0:
        safe_mae_p = max(mae_passive, 0.01)
        safe_mae_e = max(mae_event, 0.01)
        alpha = (1.0 / safe_mae_p) / (1.0 / safe_mae_p + 1.0 / safe_mae_e)
    else:
        alpha = 1.0  # passive only
    alpha_path = os.path.join(args.output_model_dir, "blend_weight.txt")
    with open(alpha_path, "w") as f:
        f.write(f"{alpha:.6f}\n")
    print(f"\nBlend weight alpha = {alpha:.4f}  (saved to {alpha_path})")

    # 7. Merge LOOCV results with combined predictions
    _save_loocv(rows_passive, rows_event, alpha, args.output_model_dir)

    print("\n[OK] Training complete.")


def _save_loocv(
    rows_passive: list,
    rows_event: list,
    alpha: float,
    output_dir: str,
):
    """
    Merge per-model LOO-CV rows into a single CSV with combined predictions.
    """
    # Index event rows by (participant, session) for lookup
    event_lookup = {}
    for r in rows_event:
        event_lookup[(r["participant"], r["session"])] = r["predicted"]

    combined_rows = []
    for r in rows_passive:
        key = (r["participant"], r["session"])
        pred_passive = r["predicted"]
        pred_event = event_lookup.get(key, None)

        if pred_event is not None:
            pred_combined = alpha * pred_passive + (1 - alpha) * pred_event
        else:
            pred_combined = pred_passive
            pred_event = float("nan")

        actual = r["actual"]
        combined_rows.append({
            "fold": r["fold"],
            "participant": r["participant"],
            "session": r["session"],
            "actual": actual,
            "predicted_passive": round(pred_passive, 4),
            "predicted_event": round(pred_event, 4) if not np.isnan(pred_event) else "",
            "predicted_combined": round(pred_combined, 4),
            "error_passive": round(abs(actual - pred_passive), 4),
            "error_event": round(abs(actual - pred_event), 4) if not np.isnan(pred_event) else "",
            "error_combined": round(abs(actual - pred_combined), 4),
        })

    out_path = os.path.join(output_dir, "loocv_results.csv")
    pd.DataFrame(combined_rows).to_csv(out_path, index=False)
    print(f"\nSaved LOOCV results to {out_path}")

    # Summary
    df = pd.DataFrame(combined_rows)
    if "error_combined" in df.columns:
        numeric_err = pd.to_numeric(df["error_combined"], errors="coerce")
        print(f"  Combined MAE: {numeric_err.mean():.2f}")


if __name__ == "__main__":
    main()
