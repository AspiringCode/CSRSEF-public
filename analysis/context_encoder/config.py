"""
File: config.py
Last edited: 2026-03-26
Description: Implements config functionality for the analysis package.
"""

from dataclasses import dataclass

@dataclass
class ContextConfig:
    # Windowing
    subwindow_len_s: float = 10.0   # Phase 1.1: 10s subwindows
    agg_len_s: float = 30.0         # Canonical passive-model aggregation
    compat_agg_len_s: float = 60.0  # Backward-compatible legacy aggregation
    hop_len_s: float = 10.0         # Non-overlapping for simplicity in subwindows
    
    # Audio
    sample_rate: int = 16000
    vad_energy_threshold: float = 0.05  # RMS threshold
    vad_speech_frac_thresholds: tuple = (0.05, 0.35) # (low_min, high_min) -> none/low/high
    noise_thresholds_db: tuple = (-40.0, -20.0) # (quiet_max, moderate_max) -> else loud
    
    # IMU
    imu_activity_thresholds: tuple = (0.02, 0.5) # (still_max, light_max) -> else active (re-tuned for 10s variance)
    locomotion_band_hz: tuple = (0.8, 3.0) # Step frequency range
    locomotion_thresh: float = 0.3 # Power ratio or peak prominence threshold
    
    # Fusion
    confidence_tau: float = 0.6
    fusion_alpha: float = 0.6  # p_indoor = alpha * vis + (1-alpha) * aud (if both confident)
    
    # Models
    clip_model_name: str = "openai/clip-vit-base-patch32"
    clap_model_name: str = "laion/clap-htsat-unfused"
    seed: int = 42

DEFAULT_CONFIG = ContextConfig()

