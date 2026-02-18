"""
Gap 5: Cognitive Predictor — The Main AI Model.

Architecture:
  1. HeuristicPredictor: Literature-derived weights (H1-H7), works Day 1
  2. PassivePredictor: XGBoost on 60s window aggregates (trains on data)
  3. EventPredictor: GRU on cue-response sequences (trains on data)
  4. StackedPredictor: Combines all three + isotonic calibration

Target: ExpressO MoCA score (0-100).
  - 70+ = Normal
  - 40-69 = MCI range
  - <40 = Concern

Note on the other AI's heuristic philosophy:
  Physio signals (HR, GSR, Blink) are used as STATE MODIFIERS
  (confidence adjusters), NOT as direct cognition scalers.
  This avoids confounds from caffeine, fitness, and medication.
"""

import numpy as np
from typing import Optional, Dict, Tuple
from dataclasses import dataclass, field


@dataclass
class PredictionResult:
    """Output of the cognitive predictor."""
    expresso_score: float           # 0-100
    confidence: float               # 0-1 (how much to trust this prediction)
    heuristics_fired: list          # Which H1-H7 rules activated
    quality_flags: dict             # Quality issues from this session
    explanation: str                # Human-readable "why" diagnostic


# ── Heuristic Predictor (Literature-Derived) ─────────────────────


class HeuristicPredictor:
    """
    Implements H1-H7 from the other AI's specification.
    These are "soft nudges" on a logit scale, not hard score adjustments.

    Philosophy:
      - Start from a neutral prior (ExpressO 75 = healthy baseline)
      - Each heuristic adjusts the score up or down
      - Quality issues reduce CONFIDENCE, not the score itself
    """

    BASELINE_SCORE = 75.0  # Healthy adult baseline
    MIN_SCORE = 0.0
    MAX_SCORE = 100.0

    def predict(self, features: dict) -> PredictionResult:
        """
        Args:
            features: Dict containing at minimum:
                Passive: mean_hr, mean_gsr, mean_blink_rate, mean_acc_var,
                         mean_p_speech, locomotion_conf, head_jitter,
                         gait_stability_var, env_entropy, act_entropy
                Event: delta_hr_bpm, habituation_index, head_response_deg_s
                Quality: audio_clipped, camera_blocked, imu_dropout, etc.
        """
        score = self.BASELINE_SCORE
        confidence = 1.0
        fired = []

        # ─── H1: Dual-task interference ─────────────────────
        # If locomotion AND speech are both present, that's higher cognitive load.
        # In cognitively impaired participants, performance degrades under dual-task.
        loco = features.get("locomotion_conf", 0.0)
        speech = features.get("mean_p_speech", 0.0)
        if loco > 0.3 and speech > 0.35:
            # Dual-task detected. Mild risk nudge.
            score -= 3.0
            fired.append("H1: Dual-task (walking+speaking)")

        # ─── H2: Instability-under-load ─────────────────────
        # If gait stability WORSENS during dual-task contexts,
        # this is the #1 dual-task conversion marker in literature.
        gait_var = features.get("gait_stability_var", 0.0)
        if loco > 0.3 and speech > 0.35 and gait_var > 0.5:
            # Gait became unstable while talking + walking
            score -= 5.0
            fired.append("H2: Gait instability under dual-task load")

        # ─── H3: Output-per-time (prompted task only) ───────
        # During prompted tasks, low output rate = word-finding difficulty.
        # Only fires during known "task" windows (if flagged).
        is_prompted = features.get("is_prompted_task", False)
        if is_prompted:
            ss_ratio = features.get("speech_silence_ratio", 1.0)
            if ss_ratio < 0.15:
                score -= 4.0
                fired.append("H3: Low verbal output during prompted task")

        # ─── H4: Uncertainty gate ────────────────────────────
        # Bad sensor data or mixed context → reduce confidence, NOT score.
        env_entropy = features.get("env_entropy", 0.0)
        act_entropy = features.get("act_entropy", 0.0)
        quality_issues = sum([
            features.get("audio_clipped", False),
            features.get("camera_blocked", False),
            features.get("imu_dropout", False),
            features.get("physio_artifact", False),
        ])

        if env_entropy > 1.0 or act_entropy > 1.0:
            confidence *= 0.7
            fired.append("H4: High context entropy → reduced confidence")
        if quality_issues > 0:
            confidence *= max(0.3, 1.0 - quality_issues * 0.15)
            fired.append(f"H4: {quality_issues} quality issue(s) → reduced confidence")

        # ─── H5: Cue-response consistency ────────────────────
        # Erratic cue responses reduce confidence.
        # Reasonable habituation (negative slope) is normal.
        habituation = features.get("habituation_index", None)
        if habituation is not None:
            if habituation > 0.1:
                # Sensitization instead of habituation → unstable arousal
                confidence *= 0.8
                fired.append("H5: Sensitization (no habituation) → reduced confidence")
            elif habituation < -0.5:
                # Very rapid habituation → possibly disengaged
                confidence *= 0.9
                fired.append("H5: Rapid habituation → mildly reduced confidence")

        # ─── H6: Blink rate extremes ─────────────────────────
        # Extreme blink rate modifies confidence, not score.
        blink = features.get("mean_blink_rate", 15.0)
        if blink > 0:  # Only if we actually have blink data
            if blink < 8 or blink > 40:
                confidence *= 0.85
                fired.append(f"H6: Blink rate extreme ({blink:.0f}/min) → reduced confidence")

        # ─── H7: Loud noisy outdoor navigation ───────────────
        # Environmental challenge → small score nudge (weak).
        noise_loud_pct = features.get("noise_loud_pct", 0.0)
        mean_p_indoor = features.get("mean_p_indoor", 0.5)
        if noise_loud_pct > 0.5 and mean_p_indoor < 0.3 and loco > 0.3:
            score -= 1.5
            fired.append("H7: Noisy outdoor locomotion → mild load increase")

        # Clamp
        score = max(self.MIN_SCORE, min(self.MAX_SCORE, score))
        confidence = max(0.1, min(1.0, confidence))

        # Build explanation
        if not fired:
            explanation = "No heuristic rules fired. Score reflects healthy baseline."
        else:
            explanation = "Heuristics applied: " + "; ".join(fired)

        return PredictionResult(
            expresso_score=round(score, 1),
            confidence=round(confidence, 3),
            heuristics_fired=fired,
            quality_flags={
                "audio_clipped": features.get("audio_clipped", False),
                "camera_blocked": features.get("camera_blocked", False),
                "imu_dropout": features.get("imu_dropout", False),
                "physio_artifact": features.get("physio_artifact", False),
            },
            explanation=explanation,
        )


# ── ML Predictors (Placeholders until training data exists) ──────


class PassivePredictor:
    """
    XGBoost model on daily/session-level aggregates.
    Trains on: Table B4 features (passive window aggregates).
    Predicts: ExpressO score (0-100).
    """

    def __init__(self, model_path: str = None):
        self.model = None
        self.model_path = model_path
        if model_path:
            self._load(model_path)

    def _load(self, path: str):
        try:
            import joblib
            self.model = joblib.load(path)
            print(f"Loaded PassivePredictor from {path}")
        except Exception as e:
            print(f"PassivePredictor not loaded: {e}")
            self.model = None

    def is_trained(self) -> bool:
        return self.model is not None

    def predict(self, features_array: np.ndarray) -> Tuple[float, float]:
        """Returns (predicted_score, confidence)."""
        if not self.is_trained():
            return 0.0, 0.0
        pred = float(self.model.predict(features_array.reshape(1, -1))[0])
        return max(0, min(100, pred)), 0.8  # Fixed confidence for now


class EventPredictor:
    """
    GRU/LSTM model on cue-response sequences.
    Trains on: event_responses.csv (event-locked features).
    Predicts: Event-based risk modifier.
    """

    def __init__(self, model_path: str = None):
        self.model = None
        self.model_path = model_path

    def is_trained(self) -> bool:
        return self.model is not None

    def predict(self, event_sequence: np.ndarray) -> Tuple[float, float]:
        """Returns (risk_modifier, confidence)."""
        if not self.is_trained():
            return 0.0, 0.0
        return 0.0, 0.0  # Placeholder


# ── Stacked Predictor (Final combiner) ───────────────────────────

class StackedPredictor:
    """
    Combines Heuristic + Passive + Event predictions.

    Priority:
      1. If ML models are trained → use ML (weighted average)
      2. If no ML models → use Heuristic only
      3. Always apply H4 (uncertainty gate) to final confidence
    """

    def __init__(
        self,
        passive_model_path: str = None,
        event_model_path: str = None,
    ):
        self.heuristic = HeuristicPredictor()
        self.passive = PassivePredictor(passive_model_path)
        self.event = EventPredictor(event_model_path)

    def predict(self, features: dict) -> PredictionResult:
        """
        Full prediction pipeline.

        Args:
            features: Combined dict of passive + event + quality features.
        """
        # Always run heuristic
        h_result = self.heuristic.predict(features)

        if not self.passive.is_trained() and not self.event.is_trained():
            # No ML → heuristic only
            return h_result

        # If ML is available, blend
        final_score = h_result.expresso_score
        final_conf = h_result.confidence
        weights = {"heuristic": 0.2}  # Heuristic gets small weight when ML exists

        if self.passive.is_trained():
            # Build feature array from dict (would need column mapping)
            # For now, placeholder
            p_score, p_conf = self.passive.predict(np.zeros(10))
            weights["passive"] = 0.5
            final_score = (
                weights["heuristic"] * h_result.expresso_score
                + weights["passive"] * p_score
            )
            final_conf = min(final_conf, p_conf)

        if self.event.is_trained():
            e_modifier, e_conf = self.event.predict(np.zeros((10, 5)))
            weights["event"] = 0.3
            final_score += weights["event"] * e_modifier

        # Normalize weights
        total_weight = sum(weights.values())
        if total_weight > 0:
            final_score /= total_weight

        # Apply confidence from H4
        final_conf *= h_result.confidence

        return PredictionResult(
            expresso_score=round(max(0, min(100, final_score)), 1),
            confidence=round(max(0.1, min(1.0, final_conf)), 3),
            heuristics_fired=h_result.heuristics_fired,
            quality_flags=h_result.quality_flags,
            explanation=h_result.explanation + f" | ML models: passive={self.passive.is_trained()}, event={self.event.is_trained()}",
        )
