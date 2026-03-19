"""
train_predictor.py. Last edited: 2026-03-16
Two-model cognitive training: TCN-passive sequences + XGBoost-event aggregates.

Trains:
  1. PassiveTCN on ordered context_30s/context_60s sequences using a
     shared passive feature core across full and lightweight contexts.
  2. Event XGBoost on raw session-level cue-response aggregates.

Then computes the same inverse-MAE blend weight alpha used previously.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from analysis.models.passive_tcn import PassiveTCN
from analysis.scripts.passive_data_utils import (
    METADATA_COLS,
    aggregate_event_features as _aggregate_event_features,
    build_shared_core_feature_list_with_diagnostics,
    build_tcn_session_records,
    select_event_features,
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

TCN_CONFIG = {
    "hidden_channels": 64,
    "num_blocks": 3,
    "kernel_size": 3,
    "dropout": 0.15,
    "learning_rate": 0.0005,
    "weight_decay": 0.002,
    "epochs": 120,
    "patience": 15,
    "batch_size": 4,
    "seed": 42,
}


class PassiveSequenceDataset(Dataset):
    def __init__(self, records: List[dict], sequence_key: str = "sequence_norm"):
        self.records = records
        self.sequence_key = sequence_key

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        record = self.records[idx]
        sequence = torch.tensor(record[self.sequence_key], dtype=torch.float32)
        label = torch.tensor(record["label"], dtype=torch.float32)
        return {
            "sequence": sequence,
            "length": sequence.shape[0],
            "label": label,
            "participant_id": record["participant_id"],
            "session_id": record["session_id"],
        }


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def apply_participant_zscores(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    df = df.copy()
    for feat in feature_cols:
        z_col = f"z_{feat}"
        df[z_col] = 0.0
        for pid in df["participant_id"].unique():
            mask = df["participant_id"] == pid
            vals = pd.to_numeric(df.loc[mask, feat], errors="coerce")
            mean = vals.mean()
            std = vals.std(ddof=0)
            if pd.isna(std) or std < 1e-12:
                df.loc[mask, z_col] = 0.0
            else:
                df.loc[mask, z_col] = (vals - mean) / std
    return df


def collate_passive_batch(batch: list) -> dict:
    lengths = torch.tensor([item["length"] for item in batch], dtype=torch.long)
    max_len = int(lengths.max().item()) if len(lengths) else 0
    feature_count = batch[0]["sequence"].shape[1] if batch else 0
    padded = torch.zeros((len(batch), max_len, feature_count), dtype=torch.float32)
    for idx, item in enumerate(batch):
        seq = item["sequence"]
        padded[idx, : seq.shape[0]] = seq
    labels = torch.stack([item["label"] for item in batch])
    return {
        "sequence": padded,
        "lengths": lengths,
        "label": labels,
        "participant_ids": [item["participant_id"] for item in batch],
        "session_ids": [item["session_id"] for item in batch],
    }


def split_records_for_validation(records: List[dict], seed: int, val_frac: float = 0.2) -> Tuple[List[dict], List[dict]]:
    if len(records) <= 1:
        return records, []

    rng = np.random.default_rng(seed)
    by_pid: Dict[str, List[dict]] = {}
    for record in records:
        by_pid.setdefault(record["participant_id"], []).append(record)

    train_records: List[dict] = []
    val_records: List[dict] = []
    for pid in sorted(by_pid):
        participant_records = sorted(by_pid[pid], key=lambda item: item["session_id"])
        if len(participant_records) == 1:
            train_records.extend(participant_records)
            continue

        val_count = max(1, int(round(len(participant_records) * val_frac)))
        val_count = min(val_count, len(participant_records) - 1)
        indices = np.arange(len(participant_records))
        rng.shuffle(indices)
        val_idx = set(indices[:val_count].tolist())
        for idx, record in enumerate(participant_records):
            if idx in val_idx:
                val_records.append(record)
            else:
                train_records.append(record)

    if not val_records and len(train_records) > 1:
        train_records = sorted(train_records, key=lambda item: (item["participant_id"], item["session_id"]))
        val_records.append(train_records.pop(-1))

    return train_records, val_records


def compute_preprocessing_stats(records: List[dict], feature_count: int) -> dict:
    if not records:
        zero = np.zeros(feature_count, dtype=np.float32)
        one = np.ones(feature_count, dtype=np.float32)
        return {"median": zero, "mean": zero, "std": one}

    windows = np.concatenate([record["sequence"] for record in records], axis=0)
    medians = np.nanmedian(windows, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0).astype(np.float32)
    imputed = np.where(np.isfinite(windows), windows, medians)
    mean = imputed.mean(axis=0).astype(np.float32)
    std = imputed.std(axis=0).astype(np.float32)
    return {"median": medians, "mean": mean, "std": std}


def normalize_sequence(sequence: np.ndarray, median: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    filled = np.where(np.isfinite(sequence), sequence, median).astype(np.float32)
    safe_std = np.where(std < 1e-8, 1.0, std)
    normalized = (filled - mean) / safe_std
    normalized[:, std < 1e-8] = 0.0
    return normalized.astype(np.float32)


def apply_preprocessing(records: List[dict], stats: dict) -> List[dict]:
    return [
        {
            **record,
            "sequence_norm": normalize_sequence(record["sequence"], stats["median"], stats["mean"], stats["std"]),
        }
        for record in records
    ]


def _epoch_loss(model, loader, criterion, device, optimizer=None) -> float:
    total_loss = 0.0
    total_items = 0

    for batch in loader:
        sequences = batch["sequence"].to(device)
        lengths = batch["lengths"].to(device)
        labels = batch["label"].to(device)

        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        preds = model(sequences, lengths)
        loss = criterion(preds, labels)

        if optimizer is not None:
            loss.backward()
            optimizer.step()

        batch_size = labels.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_items += batch_size

    return total_loss / max(total_items, 1)


def fit_tcn_model(
    train_records: List[dict],
    val_records: List[dict],
    input_size: int,
    device: torch.device,
    seed: int,
) -> Tuple[PassiveTCN, List[dict]]:
    set_deterministic_seed(seed)

    model = PassiveTCN(
        input_size=input_size,
        hidden_channels=TCN_CONFIG["hidden_channels"],
        num_blocks=TCN_CONFIG["num_blocks"],
        kernel_size=TCN_CONFIG["kernel_size"],
        dropout=TCN_CONFIG["dropout"],
    ).to(device)
    criterion = nn.SmoothL1Loss(beta=5.0)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TCN_CONFIG["learning_rate"],
        weight_decay=TCN_CONFIG["weight_decay"],
    )

    train_loader = DataLoader(
        PassiveSequenceDataset(train_records),
        batch_size=TCN_CONFIG["batch_size"],
        shuffle=True,
        collate_fn=collate_passive_batch,
        generator=torch.Generator().manual_seed(seed),
    )

    val_loader = None
    if val_records:
        val_loader = DataLoader(
            PassiveSequenceDataset(val_records),
            batch_size=TCN_CONFIG["batch_size"],
            shuffle=False,
            collate_fn=collate_passive_batch,
        )

    curves = []
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience_left = TCN_CONFIG["patience"]

    for epoch in range(1, TCN_CONFIG["epochs"] + 1):
        model.train()
        train_loss = _epoch_loss(model, train_loader, criterion, device, optimizer=optimizer)

        model.eval()
        with torch.no_grad():
            val_loss = _epoch_loss(model, val_loader, criterion, device, optimizer=None) if val_loader is not None else train_loss

        curves.append({"epoch": epoch, "train_loss": round(train_loss, 6), "val_loss": round(val_loss, 6)})

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_left = TCN_CONFIG["patience"]
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    model.load_state_dict(best_state)
    return model, curves


def predict_passive_records(model: PassiveTCN, records: List[dict], device: torch.device) -> List[float]:
    predictions = []
    model.eval()
    with torch.no_grad():
        for record in records:
            seq = torch.tensor(record["sequence_norm"], dtype=torch.float32, device=device).unsqueeze(0)
            lengths = torch.tensor([record["sequence_norm"].shape[0]], dtype=torch.long, device=device)
            pred = float(model(seq, lengths).item())
            predictions.append(pred)
    return predictions


def compute_gradient_importances(model: PassiveTCN, records: List[dict], device: torch.device) -> Tuple[np.ndarray, int]:
    feature_count = model.input_proj.in_channels
    total_importance = np.zeros(feature_count, dtype=np.float64)
    total_samples = 0

    model.eval()
    for record in records:
        sequence = record["sequence_norm"]
        seq_tensor = torch.tensor(sequence, dtype=torch.float32, device=device).unsqueeze(0)
        seq_tensor.requires_grad_(True)
        lengths = torch.tensor([sequence.shape[0]], dtype=torch.long, device=device)

        model.zero_grad(set_to_none=True)
        pred = model(seq_tensor, lengths)
        pred.backward(torch.ones_like(pred))
        grads = seq_tensor.grad[0, : sequence.shape[0]].detach().abs().mean(dim=0).cpu().numpy()
        total_importance += grads
        total_samples += 1

    return total_importance, total_samples


def _save_feature_meta(feature_cols: list, model_path: str):
    meta_path = model_path.replace(".joblib", "_features.txt")
    with open(meta_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(feature_cols))
    print(f"  Saved feature list to {meta_path}")


def _save_correlation_table(feature_cols: list, X: np.ndarray, y: np.ndarray, output_path: str) -> None:
    rows = []
    for idx, feat in enumerate(feature_cols):
        col_vals = X[:, idx]
        if np.std(col_vals) < 1e-12:
            corr = 0.0
        else:
            corr = float(np.corrcoef(col_vals, y)[0, 1])
            if np.isnan(corr):
                corr = 0.0
        rows.append({"feature": feat, "pearson_r": round(corr, 4)})
    pd.DataFrame(rows).sort_values("pearson_r", key=abs, ascending=False).to_csv(output_path, index=False)
    print(f"  Saved {output_path}")


def _save_diagnostics(model, feature_cols: list, X, y, model_name: str, output_dir: str):
    importances = model.feature_importances_
    total_importance = float(importances.sum())
    if total_importance > 0:
        importance_pct = importances / total_importance * 100.0
    else:
        importance_pct = np.zeros_like(importances)

    imp_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": importances,
            "importance_pct": np.round(importance_pct, 2),
        }
    ).sort_values("importance", ascending=False)
    imp_path = os.path.join(output_dir, f"{model_name}_feature_importances.csv")
    imp_df.to_csv(imp_path, index=False)
    print(f"  Saved {imp_path}")

    corr_path = os.path.join(output_dir, f"{model_name}_feature_correlations.csv")
    _save_correlation_table(feature_cols, X, y, corr_path)


def _train_single_model(
    merged_df: pd.DataFrame,
    feature_cols: list,
    model_name: str,
    output_dir: str,
    use_zscores: bool = False,
) -> Tuple[float, list]:
    from sklearn.metrics import mean_absolute_error
    import xgboost as xgb
    import joblib

    target_col = "expresso_score_0_100"
    z_cols = [f"z_{col}" for col in feature_cols if use_zscores and f"z_{col}" in merged_df.columns]
    all_feat_cols = feature_cols + z_cols

    X = merged_df[all_feat_cols].fillna(0).to_numpy(dtype=np.float32)
    y = merged_df[target_col].to_numpy(dtype=np.float32)
    groups = merged_df["participant_id"].to_numpy()
    sessions = merged_df["session_id"].to_numpy()
    unique_pids = sorted(set(groups))

    print(f"\nTraining {model_name}")
    print(f"  Features: {len(all_feat_cols)}")
    print(f"  Samples:  {len(X)}")
    print(f"  Participants: {len(unique_pids)}")

    if len(unique_pids) < 2:
        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X, y)
        preds = model.predict(X)
        mae = float(mean_absolute_error(y, preds))

        model_path = os.path.join(output_dir, f"{model_name}.joblib")
        joblib.dump(model, model_path)
        _save_feature_meta(all_feat_cols, model_path)
        _save_diagnostics(model, all_feat_cols, X, y, model_name, output_dir)
        rows = [
            {
                "fold": 1,
                "participant": groups[idx],
                "session": sessions[idx],
                "actual": float(y[idx]),
                "predicted": float(preds[idx]),
                "error": float(abs(y[idx] - preds[idx])),
            }
            for idx in range(len(y))
        ]
        return mae, rows

    loocv_rows = []
    fold_maes = []
    for fold_i, hold_pid in enumerate(unique_pids, start=1):
        train_mask = groups != hold_pid
        test_mask = groups == hold_pid
        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X[train_mask], y[train_mask])
        preds = model.predict(X[test_mask])
        fold_mae = float(mean_absolute_error(y[test_mask], preds))
        fold_maes.append(fold_mae)
        for session, actual, pred in zip(sessions[test_mask], y[test_mask], preds):
            loocv_rows.append(
                {
                    "fold": fold_i,
                    "participant": hold_pid,
                    "session": session,
                    "actual": float(actual),
                    "predicted": float(pred),
                    "error": float(abs(actual - pred)),
                }
            )
        print(f"  Fold {fold_i} (hold={hold_pid}): MAE = {fold_mae:.2f}")

    mean_mae = float(np.mean(fold_maes))
    print(f"\n  Mean MAE ({model_name}): {mean_mae:.2f} +/- {np.std(fold_maes):.2f}")

    final_model = xgb.XGBRegressor(**XGB_PARAMS)
    final_model.fit(X, y)
    model_path = os.path.join(output_dir, f"{model_name}.joblib")
    joblib.dump(final_model, model_path)
    print(f"  Saved {model_path}")
    _save_feature_meta(all_feat_cols, model_path)
    _save_diagnostics(final_model, all_feat_cols, X, y, model_name, output_dir)
    return mean_mae, loocv_rows


def save_passive_artifacts(
    model: PassiveTCN,
    feature_cols: List[str],
    output_dir: str,
    median: np.ndarray,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
) -> None:
    model_path = os.path.join(output_dir, "passive_tcn.pt")
    config_path = os.path.join(output_dir, "passive_tcn_config.json")
    features_path = os.path.join(output_dir, "passive_tcn_features.txt")

    torch.save(model.state_dict(), model_path)
    config = {
        "input_size": len(feature_cols),
        "hidden_channels": TCN_CONFIG["hidden_channels"],
        "num_blocks": TCN_CONFIG["num_blocks"],
        "kernel_size": TCN_CONFIG["kernel_size"],
        "dropout": TCN_CONFIG["dropout"],
        "normalization_mean": norm_mean.tolist(),
        "normalization_std": norm_std.tolist(),
        "imputation_median": median.tolist(),
        "preferred_context_files": ["context_30s.csv", "context_60s.csv"],
        "feature_mode": "shared_core",
        "seed": TCN_CONFIG["seed"],
    }
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    with open(features_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(feature_cols))
    print(f"  Saved {model_path}")
    print(f"  Saved {config_path}")
    print(f"  Saved {features_path}")


def train_passive_tcn(records: List[dict], feature_cols: List[str], output_dir: str) -> Tuple[float, list]:
    from sklearn.metrics import mean_absolute_error

    unique_pids = sorted({record["participant_id"] for record in records})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\nTraining passive TCN")
    print(f"  Features: {len(feature_cols)}")
    print(f"  Samples:  {len(records)}")
    print(f"  Participants: {len(unique_pids)}")
    print(f"  Device: {device}")

    loocv_rows = []
    fold_maes = []
    curve_rows = []
    importance_sum = np.zeros(len(feature_cols), dtype=np.float64)
    importance_count = 0

    for fold_i, hold_pid in enumerate(unique_pids, start=1):
        train_pool = [record for record in records if record["participant_id"] != hold_pid]
        test_records = [record for record in records if record["participant_id"] == hold_pid]
        fold_seed = TCN_CONFIG["seed"] + fold_i
        train_records, val_records = split_records_for_validation(train_pool, seed=fold_seed)
        stats = compute_preprocessing_stats(train_records, len(feature_cols))
        train_norm = apply_preprocessing(train_records, stats)
        val_norm = apply_preprocessing(val_records, stats)
        test_norm = apply_preprocessing(test_records, stats)

        model, curves = fit_tcn_model(train_norm, val_norm, len(feature_cols), device, seed=fold_seed)
        for curve in curves:
            curve_rows.append({"fold": fold_i, **curve})

        preds = predict_passive_records(model, test_norm, device)
        actuals = [record["label"] for record in test_norm]
        fold_mae = float(mean_absolute_error(actuals, preds))
        fold_maes.append(fold_mae)
        for record, pred in zip(test_norm, preds):
            loocv_rows.append(
                {
                    "fold": fold_i,
                    "participant": record["participant_id"],
                    "session": record["session_id"],
                    "actual": float(record["label"]),
                    "predicted": float(pred),
                    "error": float(abs(record["label"] - pred)),
                }
            )

        fold_importance, sample_count = compute_gradient_importances(model, test_norm, device)
        importance_sum += fold_importance
        importance_count += sample_count
        print(f"  Fold {fold_i} (hold={hold_pid}): MAE = {fold_mae:.2f}")

    mean_mae = float(np.mean(fold_maes)) if fold_maes else float("nan")
    if fold_maes:
        print(f"\n  Mean MAE (passive_tcn): {mean_mae:.2f} +/- {np.std(fold_maes):.2f}")

    curves_path = os.path.join(output_dir, "passive_tcn_training_curves.csv")
    pd.DataFrame(curve_rows, columns=["fold", "epoch", "train_loss", "val_loss"]).to_csv(curves_path, index=False)
    print(f"  Saved {curves_path}")

    importances = importance_sum / importance_count if importance_count > 0 else np.zeros(len(feature_cols), dtype=np.float64)
    importance_total = float(importances.sum())
    importance_pct = importances / importance_total * 100.0 if importance_total > 0 else np.zeros_like(importances)
    imp_df = pd.DataFrame(
        {"feature": feature_cols, "importance": importances, "importance_pct": np.round(importance_pct, 4)}
    ).sort_values("importance", ascending=False)
    imp_path = os.path.join(output_dir, "passive_tcn_feature_importances.csv")
    imp_df.to_csv(imp_path, index=False)
    print(f"  Saved {imp_path}")

    session_matrix = []
    labels = []
    for record in records:
        session_means = np.nanmean(record["sequence"], axis=0)
        session_means = np.where(np.isfinite(session_means), session_means, 0.0)
        session_matrix.append(session_means)
        labels.append(record["label"])
    corr_path = os.path.join(output_dir, "passive_tcn_feature_correlations.csv")
    _save_correlation_table(feature_cols, np.asarray(session_matrix, dtype=np.float32), np.asarray(labels, dtype=np.float32), corr_path)

    final_train_records, final_val_records = split_records_for_validation(records, seed=TCN_CONFIG["seed"])
    final_stats = compute_preprocessing_stats(final_train_records, len(feature_cols))
    final_train_norm = apply_preprocessing(final_train_records, final_stats)
    final_val_norm = apply_preprocessing(final_val_records, final_stats)
    final_model, _ = fit_tcn_model(final_train_norm, final_val_norm, len(feature_cols), device, seed=TCN_CONFIG["seed"])
    save_passive_artifacts(final_model, feature_cols, output_dir, final_stats["median"], final_stats["mean"], final_stats["std"])
    return mean_mae, loocv_rows


def _save_loocv(rows_passive: list, rows_event: list, alpha: float, output_dir: str):
    event_lookup = {(row["participant"], row["session"]): row["predicted"] for row in rows_event}
    combined_rows = []
    for row in rows_passive:
        key = (row["participant"], row["session"])
        pred_passive = row["predicted"]
        pred_event = event_lookup.get(key, None)
        if pred_event is not None:
            pred_combined = alpha * pred_passive + (1.0 - alpha) * pred_event
        else:
            pred_combined = pred_passive
            pred_event = float("nan")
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

    out_path = os.path.join(output_dir, "loocv_results.csv")
    pd.DataFrame(combined_rows).to_csv(out_path, index=False)
    print(f"\nSaved LOOCV results to {out_path}")
    if combined_rows:
        combined_mae = pd.to_numeric(pd.DataFrame(combined_rows)["error_combined"], errors="coerce").mean()
        print(f"  Combined MAE: {combined_mae:.2f}")


def load_training_data(data_dir: str, labels_path: str) -> Tuple[List[dict], List[str], pd.DataFrame]:
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    labels = pd.read_csv(labels_path)
    required_cols = ["participant_id", "session_id", "expresso_score_0_100"]
    missing = [col for col in required_cols if col not in labels.columns]
    if missing:
        raise ValueError(f"Labels CSV missing columns: {missing}")

    passive_feature_cols, diagnostics = build_shared_core_feature_list_with_diagnostics(labels, data_dir)
    diag_path = os.path.join(data_dir, "_tcn_shared_core_debug.json")
    with open(diag_path, "w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, indent=2)
    print(f"Saved shared-core diagnostics to {diag_path}")
    print(
        "Shared-core scan:",
        f"{len(diagnostics['full_session_ids'])} full,",
        f"{len(diagnostics['lightweight_session_ids'])} lightweight,",
        f"{len(diagnostics['excluded_session_ids'])} excluded",
    )
    if not passive_feature_cols:
        raise ValueError(
            "No shared passive feature core found across available sessions. "
            f"See {diag_path} for scanned sessions and feature intersections."
        )
    records, event_df = build_tcn_session_records(labels, data_dir, passive_feature_cols)
    if not records:
        raise ValueError(f"No valid sessions found in data_dir. See {diag_path} for scan details.")
    print(f"Loaded {len(records)} session-label pairs from {len(labels)} labels")
    return records, passive_feature_cols, event_df


def main():
    ap = argparse.ArgumentParser(description="Train cognitive predictor (TCN passive + XGBoost event)")
    ap.add_argument("--data_dir", required=True, help="Directory containing session output folders")
    ap.add_argument("--labels_csv", required=True, help="Path to labels.csv")
    ap.add_argument("--output_model_dir", default="./models", help="Where to save trained models")
    args = ap.parse_args()

    os.makedirs(args.output_model_dir, exist_ok=True)

    records, passive_feats, event_df = load_training_data(args.data_dir, args.labels_csv)
    print(f"\nPassive shared-core features ({len(passive_feats)}): {passive_feats}")
    event_feats = select_event_features(event_df.columns.tolist(), event_df) if not event_df.empty else []
    print(f"Event features ({len(event_feats)}): {event_feats}")

    mae_passive, rows_passive = train_passive_tcn(records, passive_feats, args.output_model_dir)
    if event_feats:
        mae_event, rows_event = _train_single_model(
            event_df,
            event_feats,
            "event_predictor",
            args.output_model_dir,
            use_zscores=False,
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

    alpha_path = os.path.join(args.output_model_dir, "blend_weight.txt")
    with open(alpha_path, "w", encoding="utf-8") as handle:
        handle.write(f"{alpha:.6f}\n")
    print(f"\nBlend weight alpha = {alpha:.4f} (saved to {alpha_path})")

    _save_loocv(rows_passive, rows_event, alpha, args.output_model_dir)
    print("\n[OK] TCN training complete.")


if __name__ == "__main__":
    main()
