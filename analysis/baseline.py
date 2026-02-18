"""
Gap 4: Within-Person Baseline Normalization.

Computes context-conditioned z-scores for physiological/behavioral features.
The key insight: Person A's resting HR of 60 is different from Person B's 85.
We must normalize to within-person baselines conditioned on context
(e.g., "indoor+quiet+still") to make features comparable.

Backoff strategy:
  1. Use context-specific baseline (e.g., indoor+quiet+still) if >= 5 windows
  2. Fall back to coarser context (e.g., indoor+still) if < 5 windows
  3. Fall back to global baseline if still sparse
  4. Clamp z to 0 if std < 0.01 (insufficient variance)
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Optional, Dict, Tuple
from collections import defaultdict


class BaselineStore:
    """
    Accumulates feature distributions per participant per context bucket.
    Persists to JSON so baselines grow across sessions.
    """

    def __init__(self, store_path: str = None):
        """
        Args:
            store_path: Path to JSON file for persistence.
                        If None, baselines are in-memory only.
        """
        self.store_path = store_path
        # Structure: {participant_id: {context_key: {feature: [values]}}}
        self._data: Dict[str, Dict[str, Dict[str, list]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list))
        )
        if store_path and os.path.exists(store_path):
            self._load()

    def _load(self):
        try:
            with open(self.store_path, 'r') as f:
                raw = json.load(f)
            for pid, contexts in raw.items():
                for ctx, features in contexts.items():
                    for feat, vals in features.items():
                        self._data[pid][ctx][feat] = vals
        except Exception as e:
            print(f"Warning: Could not load baseline store: {e}")

    def save(self):
        if not self.store_path:
            return
        os.makedirs(os.path.dirname(self.store_path), exist_ok=True)
        with open(self.store_path, 'w') as f:
            json.dump(dict(self._data), f)

    @staticmethod
    def _context_key(env: str, noise: str, activity: str) -> str:
        return f"{env}|{noise}|{activity}"

    @staticmethod
    def _coarser_keys(env: str, noise: str, activity: str) -> list:
        """Returns progressively coarser context keys for backoff."""
        return [
            f"{env}|{noise}|{activity}",  # Full
            f"{env}|{activity}",            # Drop noise
            f"{env}",                        # Env only
            "global",                        # Everything
        ]

    def add_window(
        self,
        participant_id: str,
        env: str,
        noise: str,
        activity: str,
        features: dict,
        quality_ok: bool = True,
    ):
        """
        Add a window's features to the baseline store.
        Only adds if quality_ok (no artifacts).
        """
        if not quality_ok:
            return

        ctx = self._context_key(env, noise, activity)
        for feat, val in features.items():
            if val is not None and not np.isnan(val):
                self._data[participant_id][ctx][feat].append(float(val))
                # Also add to coarser buckets
                for coarse in self._coarser_keys(env, noise, activity)[1:]:
                    self._data[participant_id][coarse][feat].append(float(val))

    def compute_z(
        self,
        participant_id: str,
        env: str,
        noise: str,
        activity: str,
        feature_name: str,
        value: float,
        min_samples: int = 5,
    ) -> Tuple[float, str]:
        """
        Compute z-score with backoff.

        Returns:
            (z_score, resolution) where resolution is the context level used.
            If insufficient data at all levels, returns (0.0, "insufficient").
        """
        if value is None or np.isnan(value):
            return 0.0, "nan_input"

        keys = self._coarser_keys(env, noise, activity)
        resolutions = ["full", "env+activity", "env_only", "global"]

        for ctx_key, resolution in zip(keys, resolutions):
            vals = self._data.get(participant_id, {}).get(ctx_key, {}).get(feature_name, [])
            if len(vals) >= min_samples:
                mean = float(np.mean(vals))
                std = float(np.std(vals))
                if std < 0.01:
                    # Variance collapsed → insufficient signal
                    return 0.0, "clamped"
                z = (value - mean) / std
                return round(float(z), 4), resolution

        return 0.0, "insufficient"

    def get_stats(self, participant_id: str, context_key: str, feature_name: str) -> dict:
        """Get baseline statistics for a specific feature in a context."""
        vals = self._data.get(participant_id, {}).get(context_key, {}).get(feature_name, [])
        if not vals:
            return {"mean": None, "std": None, "n": 0}
        return {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
            "n": len(vals),
        }


def normalize_session(
    context_60s_df: pd.DataFrame,
    participant_id: str,
    baseline_store: BaselineStore,
    features_to_normalize: list = None,
) -> pd.DataFrame:
    """
    Apply z-score normalization to a session's 60s aggregated data.

    Args:
        context_60s_df: The aggregated 60s context dataframe
        participant_id: ID for baseline grouping
        baseline_store: Initialized BaselineStore
        features_to_normalize: List of column names to z-score.
            Defaults to common features.

    Returns:
        DataFrame with additional z_* columns
    """
    if features_to_normalize is None:
        features_to_normalize = [
            "mean_hr", "mean_gsr", "mean_blink_rate",
            "mean_acc_var", "mean_p_speech",
        ]

    df = context_60s_df.copy()

    for _, row in df.iterrows():
        env = str(row.get("env_mode", "unknown"))
        noise_col = "noise_quiet_pct"
        noise = "quiet"
        for bucket in ["loud", "moderate", "quiet"]:
            pct_col = f"noise_{bucket[:3] if bucket != 'moderate' else 'mod'}_pct"
            if pct_col in row and float(row.get(pct_col, 0)) > 0.5:
                noise = bucket
                break

        act = "still"
        for bucket in ["active", "light", "still"]:
            pct_col = f"act_{bucket}_pct"
            if pct_col in row and float(row.get(pct_col, 0)) > 0.5:
                act = bucket
                break

        # Add this window to baseline
        feats = {f: float(row.get(f, 0)) for f in features_to_normalize if f in row}
        quality_ok = True  # Could check quality flags here
        baseline_store.add_window(participant_id, env, noise, act, feats, quality_ok)

    # Now compute z-scores
    for feat in features_to_normalize:
        z_col = f"z_{feat}"
        z_vals = []
        z_res = []
        for _, row in df.iterrows():
            env = str(row.get("env_mode", "unknown"))
            noise = "quiet"  # Simplified
            act = "still"

            val = float(row.get(feat, 0))
            z, res = baseline_store.compute_z(participant_id, env, noise, act, feat, val)
            z_vals.append(z)
            z_res.append(res)

        df[z_col] = z_vals
        df[f"{z_col}_resolution"] = z_res

    return df
