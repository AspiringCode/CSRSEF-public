"""
Gap 6: Training Infrastructure — Labels + Participant-Wise Splitting.

Trains the Passive and Event predictors with proper data leakage prevention.

Usage:
    python -m analysis.scripts.train_predictor \\
        --data_dir ./output \\
        --labels_csv ./labels.csv \\
        --output_model_dir ./models

Labels CSV schema:
    participant_id, session_id, date, expresso_score_0_100, test_index
"""

import os
import argparse
import numpy as np
import pandas as pd
from typing import Optional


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
                session_agg[f"evt_{col}"] = evt_df[col].mean()

        all_sessions.append(session_agg)

    if not all_sessions:
        raise ValueError("No valid sessions found in data_dir")

    features_df = pd.DataFrame(all_sessions)

    # Join with labels
    merged = labels.merge(features_df, on="session_id", how="inner")
    print(f"Loaded {len(merged)} session-label pairs from {len(labels)} labels")

    return merged


def train_passive_model(
    merged_df: pd.DataFrame,
    output_path: str,
    n_splits: int = 5,
):
    """
    Train XGBoost passive model with GroupKFold (participant-wise splits).
    No participant appears in both train and test.
    """
    try:
        from sklearn.model_selection import GroupKFold
        from sklearn.metrics import mean_absolute_error
        import xgboost as xgb
    except ImportError as e:
        print(f"Missing dependency for training: {e}")
        print("Install with: pip install scikit-learn xgboost")
        return

    target_col = "expresso_score_0_100"
    group_col = "participant_id"

    # Feature columns (exclude metadata and target)
    exclude = {target_col, group_col, "session_id", "date", "test_index"}
    feature_cols = [c for c in merged_df.columns if c not in exclude and merged_df[c].dtype in [np.float64, np.int64, float, int]]

    X = merged_df[feature_cols].fillna(0).values
    y = merged_df[target_col].values
    groups = merged_df[group_col].values

    print(f"\nTraining PassivePredictor")
    print(f"  Features: {len(feature_cols)}")
    print(f"  Samples: {len(X)}")
    print(f"  Participants: {len(np.unique(groups))}")

    if len(np.unique(groups)) < 2:
        print(f"  Only 1 participant — skipping cross-validation, training on all data")
        final_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=42,
        )
        final_model.fit(X, y)
        preds = final_model.predict(X)
        mae = mean_absolute_error(y, preds)
        print(f"  In-sample MAE: {mae:.2f} (not meaningful with 1 participant)")

        # Save
        import joblib
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        joblib.dump(final_model, output_path)
        print(f"\nSaved model to {output_path}")
        meta_path = output_path.replace(".joblib", "_features.txt")
        with open(meta_path, "w") as f:
            f.write("\n".join(feature_cols))
        print(f"Saved feature list to {meta_path}")
        return

    gkf = GroupKFold(n_splits=n_splits)
    maes = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=42,
        )
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[test_idx])
        mae = mean_absolute_error(y[test_idx], preds)
        maes.append(mae)
        print(f"  Fold {fold+1}: MAE = {mae:.2f}")

    print(f"\n  Mean MAE: {np.mean(maes):.2f} ± {np.std(maes):.2f}")
    print(f"  (On ExpressO 0-100 scale)")

    # Train final model on all data
    final_model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
    )
    final_model.fit(X, y)

    # Save
    import joblib
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(final_model, output_path)
    print(f"\nSaved model to {output_path}")

    # Save feature names for inference
    meta_path = output_path.replace(".joblib", "_features.txt")
    with open(meta_path, "w") as f:
        f.write("\n".join(feature_cols))
    print(f"Saved feature list to {meta_path}")


def main():
    ap = argparse.ArgumentParser(description="Train Cognitive Predictor")
    ap.add_argument("--data_dir", required=True, help="Directory containing session output folders")
    ap.add_argument("--labels_csv", required=True, help="Path to labels.csv")
    ap.add_argument("--output_model_dir", default="./models", help="Where to save trained models")
    ap.add_argument("--n_splits", type=int, default=5, help="Number of GroupKFold splits")
    args = ap.parse_args()

    merged = load_training_data(args.data_dir, args.labels_csv)
    train_passive_model(
        merged,
        output_path=os.path.join(args.output_model_dir, "passive_predictor.joblib"),
        n_splits=args.n_splits,
    )


if __name__ == "__main__":
    main()
