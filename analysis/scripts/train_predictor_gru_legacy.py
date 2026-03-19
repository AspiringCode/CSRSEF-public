"""
train_predictor_gru_legacy.py. Last edited: 2026-03-16
Legacy two-model cognitive training: GRU-passive sequences + XGBoost-event aggregates.

Trains:
  1. PassiveGRU on ordered context_30s.csv sequences
  2. Event XGBoost on session-level event aggregates
Then computes the same inverse-MAE blend weight alpha used previously.

Usage:
    python -m analysis.scripts.train_predictor_gru_legacy \
        --data_dir ./output \
        --labels_csv ./labels.csv \
        --output_model_dir ./models

Labels CSV schema:
    participant_id, session_id, date, expresso_score_0_100, test_index
"""

import os
import json
import copy
import random
import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from torch.utils.data import Dataset, DataLoader

from analysis.event_detector import compute_modality_features


# Feature exclusion lists -----------------------------------------------------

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


# Model/training config -------------------------------------------------------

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

GRU_CONFIG = {
    "hidden_size": 64,
    "num_layers": 1,
    "dropout": 0.3,
    "learning_rate": 0.001,
    "weight_decay": 0.01,
    "epochs": 150,
    "patience": 20,
    "batch_size": 8,
    "seed": 42,
}


# Passive GRU model -----------------------------------------------------------

class PassiveGRU(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x, lengths=None):
        if lengths is not None:
            packed = pack_padded_sequence(
                x,
                lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _, h_n = self.gru(packed)
        else:
            _, h_n = self.gru(x)
        last_hidden = h_n[-1]
        return self.head(self.dropout(last_hidden)).squeeze(-1)


class PassiveSequenceDataset(Dataset):
    def __init__(self, records: List[dict], sequence_key: str = "sequence"):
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


# Shared preprocessing --------------------------------------------------------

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
    """
    Per-participant z-score normalization for the session-level event model.
    Raw features are kept alongside z-scored ones.
    """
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


def _is_confound(col: str) -> bool:
    if col in CONFOUND_FEATURES:
        return True
    return any(col.startswith(prefix) for prefix in CONFOUND_PREFIXES)


def _sort_context_df(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["window_idx", "minute_idx", "window_start_ms", "t_start_ms"]:
        if col in df.columns:
            return df.sort_values(col).reset_index(drop=True)
    return df.reset_index(drop=True)


def _load_passive_context(session_dir: str) -> Tuple[pd.DataFrame, str]:
    preferred = [
        ("context_30s.csv", "context_30s.csv"),
        ("context_60s.csv", "context_60s.csv"),
    ]
    for filename, label in preferred:
        path = os.path.join(session_dir, filename)
        if os.path.exists(path):
            return pd.read_csv(path), label
    return pd.DataFrame(), ""


def _build_passive_source_flags(df: pd.DataFrame, context_source: str) -> dict:
    cols = set(df.columns)
    return {
        "src__context_30s": float(context_source == "context_30s.csv"),
        "src__context_60s": float(context_source == "context_60s.csv"),
        "src__has_multimodal_context": float(bool(cols & MULTIMODAL_SIGNATURE_COLS)),
        "src__has_sensor_summary": float(bool(cols & SENSOR_SIGNATURE_COLS)),
    }


def _select_passive_feature_cols(df: pd.DataFrame) -> List[str]:
    numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
    return [
        col
        for col in numeric_cols
        if col not in METADATA_COLS
        and col not in ORDERING_COLS
        and col not in MIC_FEATURES
        and not col.startswith("evt_")
        and not _is_confound(col)
    ]


def _aggregate_event_features(session_dir: str) -> Dict[str, float]:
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
        and not _is_confound(col)
    ]


def load_training_data(data_dir: str, labels_path: str) -> Tuple[List[dict], List[str], pd.DataFrame]:
    """
    Load per-session passive sequences and session-level event features.

    Passive path:
      - prefer context_30s.csv
      - fall back to context_60s.csv if needed
      - keep ordered window sequences intact

    Event path:
      - aggregate event_responses.csv to session-level features
    """
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    labels = pd.read_csv(labels_path)
    required_cols = ["participant_id", "session_id", "expresso_score_0_100"]
    missing = [col for col in required_cols if col not in labels.columns]
    if missing:
        raise ValueError(f"Labels CSV missing columns: {missing}")

    raw_passive_feature_cols: List[str] = []
    seen_passive_cols = set()
    temp_records: List[dict] = []
    event_rows: List[dict] = []

    for row in labels.to_dict("records"):
        session_id = row["session_id"]
        session_dir = os.path.join(data_dir, session_id)
        context_df, context_source = _load_passive_context(session_dir)

        if context_df.empty:
            print(f"Warning: No context_30s.csv/context_60s.csv for session {session_id}, skipping")
            continue

        context_df = _sort_context_df(context_df)
        context_cols = _select_passive_feature_cols(context_df)
        for col in context_cols:
            if col not in seen_passive_cols:
                raw_passive_feature_cols.append(col)
                seen_passive_cols.add(col)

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

        temp_records.append(
            {
                "participant_id": row["participant_id"],
                "session_id": session_id,
                "date": row.get("date", ""),
                "test_index": row.get("test_index", np.nan),
                "label": float(row["expresso_score_0_100"]),
                "context_df": context_df[context_cols].copy(),
                "context_source": context_source,
                "source_flags": _build_passive_source_flags(context_df, context_source),
            }
        )

    if not temp_records:
        raise ValueError("No valid sessions found in data_dir")
    if not raw_passive_feature_cols:
        raise ValueError("No passive feature columns found in context windows")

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
        sequence = seq_df.to_numpy(dtype=np.float32)
        records.append(
            {
                "participant_id": record["participant_id"],
                "session_id": record["session_id"],
                "date": record["date"],
                "test_index": record["test_index"],
                "label": record["label"],
                "sequence": sequence,
                "context_source": record["context_source"],
                "raw_feature_names": raw_passive_feature_cols,
            }
        )

    print(f"Loaded {len(records)} session-label pairs from {len(labels)} labels")
    event_df = pd.DataFrame(event_rows)
    return records, passive_feature_cols, event_df


# Passive normalization/training helpers -------------------------------------

def collate_passive_batch(batch: list) -> dict:
    sequences = [item["sequence"] for item in batch]
    lengths = torch.tensor([item["length"] for item in batch], dtype=torch.long)
    labels = torch.stack([item["label"] for item in batch])
    padded = pad_sequence(sequences, batch_first=True)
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


def compute_fold_normalization(records: List[dict], feature_count: int) -> dict:
    if not records:
        zero = np.zeros(feature_count, dtype=np.float32)
        one = np.ones(feature_count, dtype=np.float32)
        return {"participant": {}, "global_mean": zero, "global_std": one}

    all_windows = np.concatenate([record["sequence"] for record in records], axis=0)
    global_mean = all_windows.mean(axis=0).astype(np.float32)
    global_std = all_windows.std(axis=0).astype(np.float32)

    participant_stats = {}
    by_pid: Dict[str, List[np.ndarray]] = {}
    for record in records:
        by_pid.setdefault(record["participant_id"], []).append(record["sequence"])

    for pid, sequences in by_pid.items():
        windows = np.concatenate(sequences, axis=0)
        participant_stats[pid] = {
            "mean": windows.mean(axis=0).astype(np.float32),
            "std": windows.std(axis=0).astype(np.float32),
        }

    return {
        "participant": participant_stats,
        "global_mean": global_mean,
        "global_std": global_std,
    }


def compute_global_normalization(records: List[dict], feature_count: int) -> Tuple[np.ndarray, np.ndarray]:
    if not records:
        return np.zeros(feature_count, dtype=np.float32), np.ones(feature_count, dtype=np.float32)

    windows = np.concatenate([record["sequence"] for record in records], axis=0)
    return windows.mean(axis=0).astype(np.float32), windows.std(axis=0).astype(np.float32)


def normalize_sequence(sequence: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    safe_std = np.where(std < 1e-8, 1.0, std)
    normalized = (sequence - mean) / safe_std
    normalized[:, std < 1e-8] = 0.0
    return normalized.astype(np.float32)


def apply_fold_normalization(records: List[dict], stats: dict) -> List[dict]:
    normalized_records = []
    for record in records:
        participant_stats = stats["participant"].get(record["participant_id"])
        if participant_stats is None:
            mean = stats["global_mean"]
            std = stats["global_std"]
        else:
            mean = participant_stats["mean"]
            std = participant_stats["std"]

        normalized_records.append(
            {
                **record,
                "sequence_norm": normalize_sequence(record["sequence"], mean, std),
            }
        )
    return normalized_records


def apply_global_normalization(records: List[dict], mean: np.ndarray, std: np.ndarray) -> List[dict]:
    return [
        {
            **record,
            "sequence_norm": normalize_sequence(record["sequence"], mean, std),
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


def fit_gru_model(
    train_records: List[dict],
    val_records: List[dict],
    input_size: int,
    device: torch.device,
    seed: int,
) -> Tuple[PassiveGRU, List[dict]]:
    set_deterministic_seed(seed)

    model = PassiveGRU(
        input_size=input_size,
        hidden_size=GRU_CONFIG["hidden_size"],
        num_layers=GRU_CONFIG["num_layers"],
        dropout=GRU_CONFIG["dropout"],
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=GRU_CONFIG["learning_rate"],
        weight_decay=GRU_CONFIG["weight_decay"],
    )

    train_loader = DataLoader(
        PassiveSequenceDataset(train_records, sequence_key="sequence_norm"),
        batch_size=GRU_CONFIG["batch_size"],
        shuffle=True,
        collate_fn=collate_passive_batch,
        generator=torch.Generator().manual_seed(seed),
    )

    val_loader = None
    if val_records:
        val_loader = DataLoader(
            PassiveSequenceDataset(val_records, sequence_key="sequence_norm"),
            batch_size=GRU_CONFIG["batch_size"],
            shuffle=False,
            collate_fn=collate_passive_batch,
        )

    curves = []
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience_left = GRU_CONFIG["patience"]

    for epoch in range(1, GRU_CONFIG["epochs"] + 1):
        model.train()
        train_loss = _epoch_loss(model, train_loader, criterion, device, optimizer=optimizer)

        model.eval()
        with torch.no_grad():
            if val_loader is not None:
                val_loss = _epoch_loss(model, val_loader, criterion, device, optimizer=None)
            else:
                val_loss = train_loss

        curves.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
            }
        )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_left = GRU_CONFIG["patience"]
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    model.load_state_dict(best_state)
    return model, curves


def predict_passive_records(model: PassiveGRU, records: List[dict], device: torch.device) -> List[float]:
    predictions = []
    model.eval()
    with torch.no_grad():
        for record in records:
            seq = torch.tensor(record["sequence_norm"], dtype=torch.float32, device=device).unsqueeze(0)
            lengths = torch.tensor([record["sequence_norm"].shape[0]], dtype=torch.long, device=device)
            pred = float(model(seq, lengths).item())
            predictions.append(pred)
    return predictions


def compute_gradient_importances(model: PassiveGRU, records: List[dict], device: torch.device) -> Tuple[np.ndarray, int]:
    feature_count = model.gru.input_size
    total_importance = np.zeros(feature_count, dtype=np.float64)
    total_samples = 0

    model.eval()
    # cuDNN RNN backward doesn't work in eval mode, so disable cuDNN here
    with torch.backends.cudnn.flags(enabled=False):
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


def save_passive_artifacts(
    model: PassiveGRU,
    feature_cols: List[str],
    output_dir: str,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
) -> None:
    model_path = os.path.join(output_dir, "passive_gru_legacy.pt")
    config_path = os.path.join(output_dir, "passive_gru_legacy_config.json")
    features_path = os.path.join(output_dir, "passive_gru_legacy_features.txt")

    torch.save(model.state_dict(), model_path)

    config = {
        "input_size": len(feature_cols),
        "hidden_size": GRU_CONFIG["hidden_size"],
        "num_layers": GRU_CONFIG["num_layers"],
        "dropout": GRU_CONFIG["dropout"],
        "normalization_mean": norm_mean.tolist(),
        "normalization_std": norm_std.tolist(),
        "preferred_context_files": ["context_30s.csv", "context_60s.csv"],
        "seed": GRU_CONFIG["seed"],
    }
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    with open(features_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(feature_cols))

    print(f"  Saved {model_path}")
    print(f"  Saved {config_path}")
    print(f"  Saved {features_path}")


def train_passive_gru(records: List[dict], feature_cols: List[str], output_dir: str) -> Tuple[float, list]:
    """
    Train the passive GRU with leave-one-participant-out CV, then train a final
    deployable model on all sessions with global normalization stats.
    """
    from sklearn.metrics import mean_absolute_error

    unique_pids = sorted({record["participant_id"] for record in records})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\nTraining passive GRU")
    print(f"  Features: {len(feature_cols)}")
    print(f"  Samples:  {len(records)}")
    print(f"  Participants: {len(unique_pids)}")
    print(f"  Device: {device}")

    loocv_rows = []
    fold_maes = []
    curve_rows = []
    importance_sum = np.zeros(len(feature_cols), dtype=np.float64)
    importance_count = 0

    if len(unique_pids) >= 2:
        for fold_i, hold_pid in enumerate(unique_pids, start=1):
            fold_seed = GRU_CONFIG["seed"] + fold_i
            train_pool = [record for record in records if record["participant_id"] != hold_pid]
            test_records = [record for record in records if record["participant_id"] == hold_pid]
            train_records, val_records = split_records_for_validation(train_pool, seed=fold_seed)

            fold_stats = compute_fold_normalization(train_records, len(feature_cols))
            train_norm = apply_fold_normalization(train_records, fold_stats)
            val_norm = apply_fold_normalization(val_records, fold_stats)
            test_norm = apply_fold_normalization(test_records, fold_stats)

            model, curves = fit_gru_model(train_norm, val_norm, len(feature_cols), device, seed=fold_seed)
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
    else:
        print("  Only 1 participant: skipping LOO-CV and training final model only")

    mean_mae = float(np.mean(fold_maes)) if fold_maes else float("nan")
    if fold_maes:
        print(f"\n  Mean MAE (passive_gru_legacy): {mean_mae:.2f} +/- {np.std(fold_maes):.2f}")

    curves_path = os.path.join(output_dir, "passive_gru_legacy_training_curves.csv")
    pd.DataFrame(curve_rows, columns=["fold", "epoch", "train_loss", "val_loss"]).to_csv(curves_path, index=False)
    print(f"  Saved {curves_path}")

    if importance_count > 0:
        importances = importance_sum / importance_count
    else:
        importances = np.zeros(len(feature_cols), dtype=np.float64)

    importance_total = float(importances.sum())
    if importance_total > 0:
        importance_pct = importances / importance_total * 100.0
    else:
        importance_pct = np.zeros_like(importances)

    imp_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": importances,
            "importance_pct": np.round(importance_pct, 4),
        }
    ).sort_values("importance", ascending=False)
    imp_path = os.path.join(output_dir, "passive_gru_legacy_feature_importances.csv")
    imp_df.to_csv(imp_path, index=False)
    print(f"  Saved {imp_path}")

    final_train_records, final_val_records = split_records_for_validation(records, seed=GRU_CONFIG["seed"])
    norm_mean, norm_std = compute_global_normalization(final_train_records, len(feature_cols))
    final_train_norm = apply_global_normalization(final_train_records, norm_mean, norm_std)
    final_val_norm = apply_global_normalization(final_val_records, norm_mean, norm_std)
    final_model, _ = fit_gru_model(
        final_train_norm,
        final_val_norm,
        len(feature_cols),
        device,
        seed=GRU_CONFIG["seed"],
    )
    save_passive_artifacts(final_model, feature_cols, output_dir, norm_mean, norm_std)

    return mean_mae, loocv_rows


# Event XGBoost training ------------------------------------------------------

def _save_feature_meta(feature_cols: list, model_path: str):
    meta_path = model_path.replace(".joblib", "_features.txt")
    with open(meta_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(feature_cols))
    print(f"  Saved feature list to {meta_path}")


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

    corrs = []
    for idx, feat in enumerate(feature_cols):
        col_vals = X[:, idx]
        if np.std(col_vals) < 1e-12:
            corr = 0.0
        else:
            corr = float(np.corrcoef(col_vals, y)[0, 1])
            if np.isnan(corr):
                corr = 0.0
        corrs.append({"feature": feat, "pearson_r": round(corr, 4)})

    corr_df = pd.DataFrame(corrs).sort_values("pearson_r", key=abs, ascending=False)
    corr_path = os.path.join(output_dir, f"{model_name}_feature_correlations.csv")
    corr_df.to_csv(corr_path, index=False)
    print(f"  Saved {corr_path}")


def _train_single_model(
    merged_df: pd.DataFrame,
    feature_cols: list,
    model_name: str,
    output_dir: str,
) -> Tuple[float, list]:
    from sklearn.metrics import mean_absolute_error
    import xgboost as xgb
    import joblib

    target_col = "expresso_score_0_100"
    z_cols = [f"z_{col}" for col in feature_cols if f"z_{col}" in merged_df.columns]
    all_feat_cols = feature_cols + z_cols

    X = merged_df[all_feat_cols].fillna(0).to_numpy(dtype=np.float32)
    y = merged_df[target_col].to_numpy(dtype=np.float32)
    groups = merged_df["participant_id"].to_numpy()
    sessions = merged_df["session_id"].to_numpy()
    unique_pids = sorted(set(groups))

    print(f"\nTraining {model_name}")
    print(f"  Features: {len(all_feat_cols)} ({len(feature_cols)} raw + {len(z_cols)} z-scored)")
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


# LOOCV merge/output ----------------------------------------------------------

def _save_loocv(rows_passive: list, rows_event: list, alpha: float, output_dir: str):
    event_lookup = {
        (row["participant"], row["session"]): row["predicted"]
        for row in rows_event
    }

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

    out_path = os.path.join(output_dir, "loocv_results_gru_legacy.csv")
    pd.DataFrame(combined_rows).to_csv(out_path, index=False)
    print(f"\nSaved LOOCV results to {out_path}")

    if combined_rows:
        combined_mae = pd.to_numeric(pd.DataFrame(combined_rows)["error_combined"], errors="coerce").mean()
        print(f"  Combined MAE: {combined_mae:.2f}")


# Main orchestration ----------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Train legacy cognitive predictor (GRU passive + XGBoost event)")
    ap.add_argument("--data_dir", required=True, help="Directory containing session output folders")
    ap.add_argument("--labels_csv", required=True, help="Path to labels.csv")
    ap.add_argument("--output_model_dir", default="./models", help="Where to save trained models")
    args = ap.parse_args()

    os.makedirs(args.output_model_dir, exist_ok=True)

    records, passive_feats, event_df = load_training_data(args.data_dir, args.labels_csv)
    print(f"\nPassive sequence features ({len(passive_feats)}): {passive_feats}")

    event_feats = select_event_features(event_df.columns.tolist(), event_df) if not event_df.empty else []
    if event_feats:
        event_df = apply_participant_zscores(event_df, event_feats)
    print(f"Event features ({len(event_feats)}): {event_feats}")

    mae_passive, rows_passive = train_passive_gru(records, passive_feats, args.output_model_dir)

    if event_feats:
        mae_event, rows_event = _train_single_model(
            event_df,
            event_feats,
            "event_predictor_gru_legacy",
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

    alpha_path = os.path.join(args.output_model_dir, "blend_weight_gru_legacy.txt")
    with open(alpha_path, "w", encoding="utf-8") as handle:
        handle.write(f"{alpha:.6f}\n")
    print(f"\nBlend weight alpha = {alpha:.4f} (saved to {alpha_path})")

    _save_loocv(rows_passive, rows_event, alpha, args.output_model_dir)
    print("\n[OK] Legacy GRU training complete.")


if __name__ == "__main__":
    main()
