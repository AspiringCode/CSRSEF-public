"""
cognitive_predictor.py. Last edited: 2026-03-16
Two-model cognitive prediction: TCN-passive sequences + XGBoost-event aggregates + heuristic confidence.
"""

from __future__ import annotations

import json
import os
from typing import Tuple

import numpy as np
import torch

from analysis.cognitive_predictor_gru_legacy import EventXGBPredictor, HeuristicPredictor, PredictionResult
from analysis.models.passive_tcn import PassiveTCN


class PassivePredictor:
    """
    TCN model on session-level passive sequences using the shared-core feature set.
    """

    def __init__(self, model_path: str = None, config_path: str = None, features_path: str = None):
        self.model = None
        self.feature_names = []
        self.imputation_median = None
        self.norm_mean = None
        self.norm_std = None
        self.prediction_history = []
        if model_path:
            self._load(model_path, config_path, features_path)

    def _load(self, model_path: str, config_path: str = None, features_path: str = None):
        if config_path is None:
            config_path = model_path.replace(".pt", "_config.json")
        if features_path is None:
            features_path = model_path.replace(".pt", "_features.txt")

        try:
            with open(config_path, encoding="utf-8") as handle:
                config = json.load(handle)
        except Exception as exc:
            print(f"PassivePredictor config not loaded: {exc}")
            return

        if os.path.exists(features_path):
            with open(features_path, encoding="utf-8") as handle:
                self.feature_names = [line.strip() for line in handle if line.strip()]
        else:
            self.feature_names = [f"feature_{idx}" for idx in range(int(config["input_size"]))]

        self.imputation_median = np.asarray(config.get("imputation_median", []), dtype=np.float32)
        self.norm_mean = np.asarray(config.get("normalization_mean", []), dtype=np.float32)
        self.norm_std = np.asarray(config.get("normalization_std", []), dtype=np.float32)

        self.model = PassiveTCN(
            input_size=int(config["input_size"]),
            hidden_channels=int(config.get("hidden_channels", 64)),
            num_blocks=int(config.get("num_blocks", 3)),
            kernel_size=int(config.get("kernel_size", 3)),
            dropout=float(config.get("dropout", 0.15)),
        )

        try:
            state_dict = torch.load(model_path, map_location="cpu")
            self.model.load_state_dict(state_dict)
            self.model.eval()
            print(f"Loaded PassivePredictor from {model_path}")
        except Exception as exc:
            print(f"PassivePredictor not loaded: {exc}")
            self.model = None

    def is_trained(self) -> bool:
        return self.model is not None

    def _prepare_sequence(self, passive_sequence, raw_feature_names: list[str] | None) -> np.ndarray | None:
        sequence = np.asarray(passive_sequence, dtype=np.float32)
        if sequence.ndim != 2 or not self.feature_names:
            return None
        if raw_feature_names is None:
            if sequence.shape[1] != len(self.feature_names):
                return None
            aligned = sequence
        else:
            raw_feature_names = list(raw_feature_names)
            raw_idx = {name: idx for idx, name in enumerate(raw_feature_names)}
            if any(name not in raw_idx for name in self.feature_names):
                return None
            aligned = np.zeros((sequence.shape[0], len(self.feature_names)), dtype=np.float32)
            for col_idx, expected_name in enumerate(self.feature_names):
                vals = sequence[:, raw_idx[expected_name]]
                aligned[:, col_idx] = vals.astype(np.float32)

        if self.imputation_median is None or self.norm_mean is None or self.norm_std is None:
            return aligned

        filled = np.where(np.isfinite(aligned), aligned, self.imputation_median).astype(np.float32)
        safe_std = np.where(self.norm_std < 1e-8, 1.0, self.norm_std)
        normalized = (filled - self.norm_mean) / safe_std
        normalized[:, self.norm_std < 1e-8] = 0.0
        return normalized.astype(np.float32)

    def predict(self, passive_sequence) -> Tuple[float, float]:
        if not self.is_trained():
            return 0.0, 0.0

        raw_feature_names = None
        if isinstance(passive_sequence, dict):
            raw_feature_names = passive_sequence.get("passive_feature_names")
            passive_sequence = passive_sequence.get("passive_sequence")

        sequence = self._prepare_sequence(passive_sequence, raw_feature_names)
        if sequence is None or sequence.shape[0] == 0:
            return 0.0, 0.0

        seq_tensor = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0)
        lengths = torch.tensor([sequence.shape[0]], dtype=torch.long)
        with torch.no_grad():
            pred = float(self.model(seq_tensor, lengths).item())

        pred = max(0.0, min(100.0, pred))
        self.prediction_history.append(pred)
        recent = self.prediction_history[-5:]
        if len(recent) >= 2:
            confidence = 1.0 - (float(np.std(recent)) / 10.0)
            confidence = max(0.3, min(1.0, confidence))
        else:
            confidence = 1.0
        return pred, confidence


class StackedPredictor:
    """
    Combines passive TCN and event XGBoost predictions with heuristic confidence.
    """

    def __init__(
        self,
        passive_model_path: str = None,
        event_model_path: str = None,
        blend_weight_path: str = None,
    ):
        self.heuristic = HeuristicPredictor()
        self.passive = PassivePredictor(passive_model_path)
        self.event = EventXGBPredictor(event_model_path)
        self.alpha = self._load_alpha(blend_weight_path)

    @staticmethod
    def _load_alpha(path: str) -> float:
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as handle:
                    return float(handle.read().strip())
            except Exception:
                pass
        return 1.0

    def predict(self, features: dict) -> PredictionResult:
        h_result = self.heuristic.predict(features)

        passive_ready = self.passive.is_trained() and features.get("passive_sequence") is not None
        event_ready = self.event.is_trained()

        if not passive_ready and not event_ready:
            return h_result

        passive_score = None
        passive_conf = 0.0
        if passive_ready:
            passive_score, passive_conf = self.passive.predict(
                {
                    "passive_sequence": features.get("passive_sequence"),
                    "passive_feature_names": features.get("passive_feature_names"),
                }
            )
            if passive_conf <= 0.0:
                passive_ready = False
                passive_score = None

        if event_ready:
            event_score, event_conf = self.event.predict(features)
        else:
            event_score, event_conf = None, 0.0

        if passive_ready and event_ready:
            final_score = self.alpha * passive_score + (1.0 - self.alpha) * event_score
            ml_conf = min(passive_conf, event_conf)
        elif passive_ready:
            final_score = passive_score
            ml_conf = passive_conf
        elif event_ready:
            final_score = event_score
            ml_conf = event_conf
        else:
            return h_result

        final_conf = ml_conf * h_result.confidence
        return PredictionResult(
            expresso_score=round(max(0.0, min(100.0, final_score)), 1),
            confidence=round(max(0.1, min(1.0, final_conf)), 3),
            heuristics_fired=h_result.heuristics_fired,
            quality_flags=h_result.quality_flags,
            explanation=(
                h_result.explanation
                + f" | ML models: passive_tcn={passive_ready}, event={event_ready}, alpha={self.alpha:.3f}"
            ),
        )
