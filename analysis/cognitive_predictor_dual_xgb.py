"""
File: cognitive_predictor_dual_xgb.py
Last edited: 2026-03-26
Description: Alternative cognitive predictor using passive XGBoost + event XGBoost. This is intentionally separate from `analysis.cognitive_predictor` so the current GRU + XGBoost hybrid remains the default path
"""

import os
from typing import Tuple

import numpy as np

from analysis.cognitive_predictor import EventXGBPredictor, HeuristicPredictor, PredictionResult


class PassiveXGBPredictor:
    """
    Passive XGBoost model on session-level passive aggregates.

    Expected feature names match the session-level means produced by
    `train_predictor_dual_xgb.py`.
    """

    def __init__(self, model_path: str = None, features_path: str = None):
        self.model = None
        self.feature_names = []
        if model_path:
            self._load(model_path, features_path)

    def _load(self, model_path: str, features_path: str = None) -> None:
        try:
            import joblib

            self.model = joblib.load(model_path)
            print(f"Loaded PassiveXGBPredictor from {model_path}")
        except Exception as exc:
            print(f"PassiveXGBPredictor not loaded: {exc}")
            self.model = None

        if features_path is None:
            features_path = model_path.replace(".joblib", "_features.txt")
        if os.path.exists(features_path):
            with open(features_path, encoding="utf-8") as handle:
                self.feature_names = [line.strip() for line in handle if line.strip()]

    def is_trained(self) -> bool:
        return self.model is not None

    @staticmethod
    def _aggregate_sequence(sequence: np.ndarray, feature_names: list) -> dict:
        if sequence.ndim != 2 or sequence.shape[1] != len(feature_names):
            return {}
        means = np.nanmean(sequence, axis=0)
        means = np.where(np.isfinite(means), means, 0.0)
        return {name: float(means[idx]) for idx, name in enumerate(feature_names)}

    def _prepare_features(self, features: dict) -> np.ndarray:
        values = {}

        passive_session_features = features.get("passive_session_features")
        if isinstance(passive_session_features, dict):
            values.update(passive_session_features)

        for name in self.feature_names:
            if name in features:
                values[name] = features[name]

        if "passive_sequence" in features and "passive_feature_names" in features:
            seq = np.asarray(features["passive_sequence"], dtype=np.float32)
            seq_feature_names = list(features["passive_feature_names"])
            if seq.ndim == 2 and seq.shape[1] == len(seq_feature_names):
                seq_means = np.nanmean(seq, axis=0)
                for idx, feat_name in enumerate(seq_feature_names):
                    values.setdefault(feat_name, float(seq_means[idx]))

        return np.array([values.get(name, 0.0) for name in self.feature_names], dtype=np.float64).reshape(1, -1)

    def predict(self, features: dict) -> Tuple[float, float]:
        if not self.is_trained():
            return 0.0, 0.0
        arr = self._prepare_features(features)
        pred = float(self.model.predict(arr)[0])
        return max(0.0, min(100.0, pred)), 0.8


class StackedPredictorDualXGB:
    """
    Alternative stacked predictor that combines passive XGBoost and event
    XGBoost, leaving the GRU-based stack untouched.
    """

    def __init__(
        self,
        passive_model_path: str = None,
        event_model_path: str = None,
        blend_weight_path: str = None,
    ):
        self.heuristic = HeuristicPredictor()
        self.passive = PassiveXGBPredictor(passive_model_path)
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

        passive_ready = self.passive.is_trained()
        event_ready = self.event.is_trained()

        if not passive_ready and not event_ready:
            return h_result

        passive_score = None
        passive_conf = 0.0
        if passive_ready:
            passive_score, passive_conf = self.passive.predict(features)
            if passive_conf <= 0.0:
                passive_score = None
                passive_ready = False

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
                + f" | ML models: passive_xgb={passive_ready}, event_xgb={event_ready}, alpha={self.alpha:.3f}"
            ),
        )

