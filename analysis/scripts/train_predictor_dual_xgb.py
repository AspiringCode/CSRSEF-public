"""
Legacy-style dual XGBoost cognitive training.

This path keeps the current GRU + event-XGBoost stack untouched and trains a
separate passive-XGBoost + event-XGBoost stack from the same extracted session
outputs. Artifact names are suffixed with `dualxgb` to avoid collisions.

Usage:
    python -m analysis.scripts.train_predictor_dual_xgb \
        --data_dir ./output \
        --labels_csv ./labels.csv \
        --output_model_dir ./models
"""

import os
import argparse

import numpy as np
import pandas as pd

from analysis.scripts.train_predictor import (
    apply_participant_zscores,
    _aggregate_event_features,
    _select_passive_feature_cols,
    _sort_context_df,
    select_event_features,
    _train_single_model,
)


PASSIVE_MODEL_NAME = "passive_predictor_dualxgb"
EVENT_MODEL_NAME = "event_predictor_dualxgb"
BLEND_WEIGHT_NAME = "blend_weight_dualxgb.txt"
LOOCV_RESULTS_NAME = "loocv_results_dualxgb.csv"


def _load_context_df(session_dir: str) -> tuple[pd.DataFrame, str]:
    preferred = [
        ("context_30s.csv", "context_30s.csv"),
        ("context_60s.csv", "context_60s.csv"),
    ]
    for filename, label in preferred:
        path = os.path.join(session_dir, filename)
        if os.path.exists(path):
            return pd.read_csv(path), label
    return pd.DataFrame(), ""


def load_dual_xgb_data(data_dir: str, labels_path: str) -> tuple[pd.DataFrame, list, pd.DataFrame]:
    labels = pd.read_csv(labels_path)
    required_cols = ["participant_id", "session_id", "expresso_score_0_100"]
    missing = [col for col in required_cols if col not in labels.columns]
    if missing:
        raise ValueError(f"Labels CSV missing columns: {missing}")

    passive_rows = []
    passive_feature_cols = []
    seen_passive_cols = set()
    event_rows = []

    for row in labels.to_dict("records"):
        session_id = row["session_id"]
        session_dir = os.path.join(data_dir, session_id)
        context_df, context_source = _load_context_df(session_dir)
        if context_df.empty:
            print(f"Warning: No context_60s.csv/context_30s.csv for session {session_id}, skipping")
            continue

        context_df = _sort_context_df(context_df)
        context_cols = _select_passive_feature_cols(context_df)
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
            "context_source": context_source,
        }
        passive_row.update({feat: float(feature_means[feat]) for feat in context_cols})
        passive_rows.append(passive_row)

        event_features = _aggregate_event_features(session_dir)
        event_rows.append(
            {
                "participant_id": row["participant_id"],
                "session_id": session_id,
                "date": row.get("date", ""),
                "test_index": row.get("test_index", np.nan),
                "expresso_score_0_100": float(row["expresso_score_0_100"]),
                **event_features,
            }
        )

    if not passive_rows:
        raise ValueError("No passive session-level aggregates could be constructed")

    passive_df = pd.DataFrame(passive_rows)
    passive_df = passive_df.drop(columns=["context_source"], errors="ignore")
    print(f"Loaded {len(passive_df)} dual-XGBoost session rows from {len(labels)} labels")
    return passive_df, passive_feature_cols, pd.DataFrame(event_rows)


def save_dualxgb_loocv(rows_passive: list, rows_event: list, alpha: float, output_dir: str) -> None:
    event_lookup = {
        (row["participant"], row["session"]): row["predicted"]
        for row in rows_event
    }

    combined_rows = []
    for row in rows_passive:
        key = (row["participant"], row["session"])
        pred_passive = row["predicted"]
        pred_event = event_lookup.get(key, float("nan"))

        if np.isnan(pred_event):
            pred_combined = pred_passive
        else:
            pred_combined = alpha * pred_passive + (1.0 - alpha) * pred_event

        actual = row["actual"]
        combined_rows.append(
            {
                "fold": row["fold"],
                "participant": row["participant"],
                "session": row["session"],
                "actual": actual,
                "predicted_passive": round(pred_passive, 4),
                "predicted_event": round(pred_event, 4) if not np.isnan(pred_event) else "",
                "predicted_combined": round(pred_combined, 4),
                "error_passive": round(abs(actual - pred_passive), 4),
                "error_event": round(abs(actual - pred_event), 4) if not np.isnan(pred_event) else "",
                "error_combined": round(abs(actual - pred_combined), 4),
            }
        )

    out_path = os.path.join(output_dir, LOOCV_RESULTS_NAME)
    pd.DataFrame(combined_rows).to_csv(out_path, index=False)
    print(f"\nSaved dual-XGBoost LOOCV results to {out_path}")

    if combined_rows:
        combined_mae = pd.to_numeric(pd.DataFrame(combined_rows)["error_combined"], errors="coerce").mean()
        print(f"  Combined MAE: {combined_mae:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train cognitive predictor (passive XGBoost + event XGBoost)")
    ap.add_argument("--data_dir", required=True, help="Directory containing session output folders")
    ap.add_argument("--labels_csv", required=True, help="Path to labels.csv")
    ap.add_argument("--output_model_dir", default="./models", help="Where to save trained models")
    args = ap.parse_args()

    os.makedirs(args.output_model_dir, exist_ok=True)

    passive_df, passive_feature_cols, event_df = load_dual_xgb_data(args.data_dir, args.labels_csv)
    passive_df = apply_participant_zscores(passive_df, passive_feature_cols)
    print(f"\nPassive session features ({len(passive_feature_cols)}): {passive_feature_cols}")

    event_feature_cols = select_event_features(event_df.columns.tolist(), event_df) if not event_df.empty else []
    if event_feature_cols:
        event_df = apply_participant_zscores(event_df, event_feature_cols)
    print(f"Event features ({len(event_feature_cols)}): {event_feature_cols}")

    mae_passive, rows_passive = _train_single_model(
        passive_df,
        passive_feature_cols,
        PASSIVE_MODEL_NAME,
        args.output_model_dir,
    )

    if event_feature_cols:
        mae_event, rows_event = _train_single_model(
            event_df,
            event_feature_cols,
            EVENT_MODEL_NAME,
            args.output_model_dir,
        )
    else:
        print("\nNo event features found - skipping event model.")
        mae_event = None
        rows_event = []

    if mae_event is not None and not np.isnan(mae_passive):
        safe_mae_p = max(mae_passive, 0.01)
        safe_mae_e = max(mae_event, 0.01)
        alpha = (1.0 / safe_mae_p) / ((1.0 / safe_mae_p) + (1.0 / safe_mae_e))
    else:
        alpha = 1.0

    alpha_path = os.path.join(args.output_model_dir, BLEND_WEIGHT_NAME)
    with open(alpha_path, "w", encoding="utf-8") as handle:
        handle.write(f"{alpha:.6f}\n")
    print(f"\nDual-XGBoost blend weight alpha = {alpha:.4f} (saved to {alpha_path})")

    save_dualxgb_loocv(rows_passive, rows_event, alpha, args.output_model_dir)
    print("\n[OK] Dual-XGBoost training complete.")


if __name__ == "__main__":
    main()
