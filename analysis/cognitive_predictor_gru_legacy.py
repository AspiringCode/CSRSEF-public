"""
cognitive_predictor.py. Last edited: 2026-03-11
Two-model cognitive prediction: GRU-passive sequences + XGBoost-event aggregates + heuristic confidence.

Architecture:
  1. HeuristicPredictor: literature-derived rules (H1-H7), works without training
  2. PassivePredictor: GRU on ordered passive context windows
  3. EventXGBPredictor: XGBoost on session-level cue-response aggregates
  4. StackedPredictor: alpha * passive + (1 - alpha) * event, heuristics as confidence modifier only

Target: ExpressO MoCA score (0-100)
  - 70+ = Normal
  - 40-69 = MCI range
  - <40 = Concern
"""

import os
import json
from typing import Tuple
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MASK_PREFIX = "mask__"
PASSIVE_SOURCE_FLAGS = {
    "src__context_30s",
    "src__context_60s",
    "src__has_multimodal_context",
    "src__has_sensor_summary",
}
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


@dataclass
class PredictionResult:
    """Output of the cognitive predictor."""

    expresso_score: float
    confidence: float
    heuristics_fired: list
    quality_flags: dict
    explanation: str


# Heuristic predictor ---------------------------------------------------------

class HeuristicPredictor:
    """
    Implements heuristics H1-H7.

    Philosophy:
      - Start from a neutral prior (ExpressO 75 = healthy baseline)
      - Each heuristic adjusts the score up or down
      - Quality issues reduce confidence, not score
    """

    BASELINE_SCORE = 75.0
    MIN_SCORE = 0.0
    MAX_SCORE = 100.0

    def predict(self, features: dict) -> PredictionResult:
        score = self.BASELINE_SCORE
        confidence = 1.0
        fired = []

        loco = features.get("locomotion_conf", 0.0)
        # Removed because microphone features don't work too well.
        # speech = features.get("mean_p_speech", 0.0)
        speech = 0.0
        # Removed because microphone features don't work too well.
        # if loco > 0.3 and speech > 0.35:
        #     score -= 3.0
        #     fired.append("H1: Dual-task (walking+speaking)")

        gait_var = features.get("gait_stability_var", 0.0)
        # Removed because microphone features don't work too well.
        # if loco > 0.3 and speech > 0.35 and gait_var > 0.5:
        #     score -= 5.0
        #     fired.append("H2: Gait instability under dual-task load")

        is_prompted = features.get("is_prompted_task", False)
        # Removed because microphone features don't work too well.
        # if is_prompted:
        #     ss_ratio = features.get("speech_silence_ratio", 1.0)
        #     if ss_ratio < 0.15:
        #         score -= 4.0
        #         fired.append("H3: Low verbal output during prompted task")

        env_entropy = features.get("env_entropy", 0.0)
        act_entropy = features.get("act_entropy", 0.0)
        quality_issues = sum(
            [
                # Removed because microphone features don't work too well.
                # features.get("audio_clipped", False),
                features.get("camera_blocked", False),
                features.get("imu_dropout", False),
                features.get("physio_artifact", False),
            ]
        )

        if env_entropy > 1.0 or act_entropy > 1.0:
            confidence *= 0.7
            fired.append("H4: High context entropy -> reduced confidence")
        if quality_issues > 0:
            confidence *= max(0.3, 1.0 - quality_issues * 0.15)
            fired.append(f"H4: {quality_issues} quality issue(s) -> reduced confidence")

        habituation = features.get("habituation_index", None)
        if habituation is not None:
            if habituation > 0.1:
                confidence *= 0.8
                fired.append("H5: Sensitization (no habituation) -> reduced confidence")
            elif habituation < -0.5:
                confidence *= 0.9
                fired.append("H5: Rapid habituation -> mildly reduced confidence")

        blink = features.get("mean_blink_rate", 15.0)
        if blink > 0 and (blink < 8 or blink > 40):
            confidence *= 0.85
            fired.append(f"H6: Blink rate extreme ({blink:.0f}/min) -> reduced confidence")

        # Removed because microphone features don't work too well.
        # noise_loud_pct = features.get("noise_loud_pct", 0.0)
        noise_loud_pct = 0.0
        mean_p_indoor = features.get("mean_p_indoor", 0.5)
        # Removed because microphone features don't work too well.
        # if noise_loud_pct > 0.5 and mean_p_indoor < 0.3 and loco > 0.3:
        #     score -= 1.5
        #     fired.append("H7: Noisy outdoor locomotion -> mild load increase")

        score = max(self.MIN_SCORE, min(self.MAX_SCORE, score))
        confidence = max(0.1, min(1.0, confidence))
        if not fired:
            explanation = "No heuristic rules fired. Score reflects healthy baseline."
        else:
            explanation = "Heuristics applied: " + "; ".join(fired)

        return PredictionResult(
            expresso_score=round(score, 1),
            confidence=round(confidence, 3),
            heuristics_fired=fired,
            quality_flags={
                # Removed because microphone features don't work too well.
                # "audio_clipped": features.get("audio_clipped", False),
                "audio_clipped": False,
                "camera_blocked": features.get("camera_blocked", False),
                "imu_dropout": features.get("imu_dropout", False),
                "physio_artifact": features.get("physio_artifact", False),
            },
            explanation=explanation,
        )


# ML predictors ---------------------------------------------------------------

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
        return self.head(self.dropout(h_n[-1])).squeeze(-1)


class PassivePredictor:
    """
    GRU model on session-level passive sequences.
    Expects a passive sequence with shape (num_windows, num_features).
    """

    def __init__(self, model_path: str = None, config_path: str = None, features_path: str = None):
        self.model = None
        self.feature_names = []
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

        self.norm_mean = np.asarray(config.get("normalization_mean", []), dtype=np.float32)
        self.norm_std = np.asarray(config.get("normalization_std", []), dtype=np.float32)

        self.model = PassiveGRU(
            input_size=int(config["input_size"]),
            hidden_size=int(config.get("hidden_size", 64)),
            num_layers=int(config.get("num_layers", 1)),
            dropout=float(config.get("dropout", 0.3)),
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

    @staticmethod
    def _infer_source_flags(raw_feature_names: list, context_source: str = None) -> dict:
        raw_cols = set(raw_feature_names)
        return {
            "src__context_30s": float(context_source == "context_30s.csv"),
            "src__context_60s": float(context_source == "context_60s.csv"),
            "src__has_multimodal_context": float(bool(raw_cols & MULTIMODAL_SIGNATURE_COLS)),
            "src__has_sensor_summary": float(bool(raw_cols & SENSOR_SIGNATURE_COLS)),
        }

    def _expand_raw_sequence(self, sequence: np.ndarray, raw_feature_names: list, context_source: str = None) -> np.ndarray:
        if sequence.ndim != 2 or len(raw_feature_names) != sequence.shape[1]:
            return None

        raw_idx = {name: idx for idx, name in enumerate(raw_feature_names)}
        source_flags = self._infer_source_flags(raw_feature_names, context_source=context_source)
        expanded = np.zeros((sequence.shape[0], len(self.feature_names)), dtype=np.float32)

        for col_idx, expected_name in enumerate(self.feature_names):
            if expected_name in raw_idx:
                vals = sequence[:, raw_idx[expected_name]]
                vals = np.where(np.isfinite(vals), vals, 0.0)
                expanded[:, col_idx] = vals.astype(np.float32)
            elif expected_name.startswith(MASK_PREFIX):
                base_name = expected_name[len(MASK_PREFIX):]
                if base_name in raw_idx:
                    vals = sequence[:, raw_idx[base_name]]
                    expanded[:, col_idx] = np.isfinite(vals).astype(np.float32)
            elif expected_name in PASSIVE_SOURCE_FLAGS:
                expanded[:, col_idx] = np.float32(source_flags.get(expected_name, 0.0))

        return expanded

    def _prepare_sequence(self, passive_sequence) -> np.ndarray:
        sequence = np.asarray(passive_sequence, dtype=np.float32)
        if sequence.ndim != 2:
            return None
        if not self.feature_names:
            return None
        if sequence.shape[1] != len(self.feature_names):
            return None
        if self.norm_mean is None or self.norm_std is None:
            return sequence

        safe_std = np.where(self.norm_std < 1e-8, 1.0, self.norm_std)
        normalized = (sequence - self.norm_mean) / safe_std
        normalized[:, self.norm_std < 1e-8] = 0.0
        return normalized.astype(np.float32)

    def predict(self, passive_sequence) -> Tuple[float, float]:
        if not self.is_trained():
            return 0.0, 0.0

        context_source = None
        raw_feature_names = None
        if isinstance(passive_sequence, dict):
            context_source = passive_sequence.get("passive_context_source")
            raw_feature_names = passive_sequence.get("passive_feature_names")
            passive_sequence = passive_sequence.get("passive_sequence")

        sequence = np.asarray(passive_sequence, dtype=np.float32)
        if raw_feature_names is not None and sequence.ndim == 2 and sequence.shape[1] != len(self.feature_names):
            sequence = self._expand_raw_sequence(sequence, list(raw_feature_names), context_source=context_source)

        sequence = self._prepare_sequence(sequence)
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


class EventXGBPredictor:
    """
    XGBoost model on session-level event/cue-response aggregates.
    Predicts ExpressO score from cue-response features.
    """

    def __init__(self, model_path: str = None, features_path: str = None):
        self.model = None
        self.feature_names = []
        if model_path:
            self._load(model_path, features_path)

    def _load(self, model_path: str, features_path: str = None):
        try:
            import joblib

            self.model = joblib.load(model_path)
            print(f"Loaded EventXGBPredictor from {model_path}")
        except Exception as exc:
            print(f"EventXGBPredictor not loaded: {exc}")
            self.model = None

        if features_path is None:
            features_path = model_path.replace(".joblib", "_features.txt")
        if os.path.exists(features_path):
            with open(features_path, encoding="utf-8") as handle:
                self.feature_names = [line.strip() for line in handle if line.strip()]

    def is_trained(self) -> bool:
        return self.model is not None

    def predict(self, features: dict) -> Tuple[float, float]:
        if not self.is_trained():
            return 0.0, 0.0

        arr = np.array([features.get(name, 0.0) for name in self.feature_names], dtype=np.float64).reshape(1, -1)
        pred = float(self.model.predict(arr)[0])
        return max(0.0, min(100.0, pred)), 0.8


# Stacked predictor -----------------------------------------------------------

class StackedPredictor:
    """
    Combines passive GRU and event XGBoost predictions with heuristic confidence.

    When ML models are loaded:
      final_score = alpha * passive_score + (1 - alpha) * event_score
      heuristics modify confidence only

    When no usable ML path is available:
      falls back to heuristic-only mode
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

        passive_sequence = features.get("passive_sequence")
        if passive_sequence is not None and (
            "passive_feature_names" in features or "passive_context_source" in features
        ):
            passive_sequence = {
                "passive_sequence": passive_sequence,
                "passive_feature_names": features.get("passive_feature_names"),
                "passive_context_source": features.get("passive_context_source"),
            }
        passive_ready = self.passive.is_trained() and passive_sequence is not None
        event_ready = self.event.is_trained()

        if not passive_ready and not event_ready:
            return h_result

        passive_score = None
        passive_conf = 0.0
        if passive_ready:
            passive_score, passive_conf = self.passive.predict(passive_sequence)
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
                + f" | ML models: passive={passive_ready}, event={event_ready}, alpha={self.alpha:.3f}"
            ),
        )
