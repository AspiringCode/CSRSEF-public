"""
cognitive_predictor.py. Last edited: 2026-03-01
Two-model cognitive prediction: XGBoost-Passive + XGBoost-Event + Heuristic confidence.

Architecture:
  1. HeuristicPredictor: Literature-derived weights (H1-H7), works Day 1
  2. PassivePredictor: XGBoost on session-level passive features (IMU, PPG, GSR, temp, CLIP/CLAP)
  3. EventXGBPredictor: XGBoost on session-level event features (light cue responses)
  4. StackedPredictor: α·passive + (1-α)·event, heuristics as confidence modifier ONLY

Target: ExpressO MoCA score (0-100).
  - 70+ = Normal
  - 40-69 = MCI range
  - <40 = Concern

Note on heuristic philosophy:
  Physio signals (HR, GSR, Blink) are used as STATE MODIFIERS
  (confidence adjusters), NOT as direct cognition scalers.
  This avoids confounds from caffeine, fitness, and medication.
"""

import os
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
    Implements heuristics H1-H7.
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


# ── ML Predictors ────────────────────────────────────────────────


class PassivePredictor:
    """
    XGBoost model on session-level passive aggregates.
    Trains on: IMU, PPG, GSR, temp, CLIP/CLAP features (no mic, no event).
    Predicts: ExpressO score (0-100).
    """

    def __init__(self, model_path: str = None, features_path: str = None):
        self.model = None
        self.feature_names = []
        self.model_path = model_path
        if model_path:
            self._load(model_path, features_path)

    def _load(self, model_path: str, features_path: str = None):
        try:
            import joblib
            self.model = joblib.load(model_path)
            print(f"Loaded PassivePredictor from {model_path}")
        except Exception as e:
            print(f"PassivePredictor not loaded: {e}")
            self.model = None

        if features_path is None:
            features_path = model_path.replace(".joblib", "_features.txt")
        if os.path.exists(features_path):
            with open(features_path) as f:
                self.feature_names = [line.strip() for line in f if line.strip()]

    def is_trained(self) -> bool:
        return self.model is not None

    def predict(self, features: dict) -> Tuple[float, float]:
        """
        Predict from a feature dict.
        Returns (predicted_score, confidence).
        """
        if not self.is_trained():
            return 0.0, 0.0

        arr = np.array([features.get(f, 0.0) for f in self.feature_names],
                       dtype=np.float64).reshape(1, -1)
        pred = float(self.model.predict(arr)[0])
        return max(0, min(100, pred)), 0.8


class EventXGBPredictor:
    """
    XGBoost model on session-level event/cue-response aggregates.
    Trains on: light cue response features (jitter, GSR, head movement, habituation).
    Predicts: ExpressO score (0-100).
    """

    def __init__(self, model_path: str = None, features_path: str = None):
        self.model = None
        self.feature_names = []
        self.model_path = model_path
        if model_path:
            self._load(model_path, features_path)

    def _load(self, model_path: str, features_path: str = None):
        try:
            import joblib
            self.model = joblib.load(model_path)
            print(f"Loaded EventXGBPredictor from {model_path}")
        except Exception as e:
            print(f"EventXGBPredictor not loaded: {e}")
            self.model = None

        if features_path is None:
            features_path = model_path.replace(".joblib", "_features.txt")
        if os.path.exists(features_path):
            with open(features_path) as f:
                self.feature_names = [line.strip() for line in f if line.strip()]

    def is_trained(self) -> bool:
        return self.model is not None

    def predict(self, features: dict) -> Tuple[float, float]:
        """
        Predict from a feature dict.
        Returns (predicted_score, confidence).
        """
        if not self.is_trained():
            return 0.0, 0.0

        arr = np.array([features.get(f, 0.0) for f in self.feature_names],
                       dtype=np.float64).reshape(1, -1)
        pred = float(self.model.predict(arr)[0])
        return max(0, min(100, pred)), 0.8


# ── Stacked Predictor (Final combiner) ───────────────────────────

class StackedPredictor:
    """
    Combines Passive + Event XGBoost predictions with heuristic confidence.

    When ML models are loaded:
      final_score = α · passive_score + (1-α) · event_score
      Heuristics modify CONFIDENCE only (no score changes).

    When no ML models are loaded:
      Falls back to heuristic-only mode.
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
        """Load blend weight α from file. Defaults to 1.0 (passive-only)."""
        if path and os.path.exists(path):
            try:
                with open(path) as f:
                    return float(f.read().strip())
            except Exception:
                pass
        return 1.0

    def predict(self, features: dict) -> PredictionResult:
        """
        Full prediction pipeline.

        Args:
            features: Combined dict of passive + event + quality features.
        """
        # Always run heuristic (for confidence modifiers)
        h_result = self.heuristic.predict(features)

        has_passive = self.passive.is_trained()
        has_event = self.event.is_trained()

        if not has_passive and not has_event:
            # No ML models → heuristic-only fallback
            return h_result

        # ML models available → compute blended score
        if has_passive and has_event:
            p_score, p_conf = self.passive.predict(features)
            e_score, e_conf = self.event.predict(features)
            final_score = self.alpha * p_score + (1 - self.alpha) * e_score
            ml_conf = min(p_conf, e_conf)
        elif has_passive:
            p_score, p_conf = self.passive.predict(features)
            final_score = p_score
            ml_conf = p_conf
        else:
            e_score, e_conf = self.event.predict(features)
            final_score = e_score
            ml_conf = e_conf

        # Heuristics modify CONFIDENCE only when ML models are available
        final_conf = ml_conf * h_result.confidence

        return PredictionResult(
            expresso_score=round(max(0, min(100, final_score)), 1),
            confidence=round(max(0.1, min(1.0, final_conf)), 3),
            heuristics_fired=h_result.heuristics_fired,
            quality_flags=h_result.quality_flags,
            explanation=(
                h_result.explanation
                + f" | ML models: passive={has_passive}, event={has_event}"
                + f", α={self.alpha:.3f}"
            ),
        )
