"""
event_detector.py. Last edited: 2026-02-28, Brief overview: Module to extract event-locked physiological and behavioral features.
Summary: This file detects and extracts short-window features immediately around timestamped cues like lights and vibrations. It loads related physiological IMU data, gauges baseline behavior beforehand, and processes the HR, GSR, and gyro responses right after the cue, as well as tracking habituation slopes to test the participant's responsiveness across the session.
"""

import os
import numpy as np
import pandas as pd
from typing import Optional, Tuple


# ── Configuration ────────────────────────────────────────────────
PRE_CUE_S = 5.0    # seconds before cue to establish baseline
POST_CUE_S = 10.0  # seconds after cue to measure response
MIN_SAMPLES = 5    # minimum data points in a window to compute stats


def _load_csv(path: str) -> pd.DataFrame:
    if path and os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            pass
    return pd.DataFrame()


def _slice_by_time(df: pd.DataFrame, ts_col: str, t_start_ms: float, t_end_ms: float) -> pd.DataFrame:
    if df.empty or ts_col not in df.columns:
        return pd.DataFrame()
    mask = (df[ts_col] >= t_start_ms) & (df[ts_col] < t_end_ms)
    return df[mask]


def _delta_hr(ppg_df: pd.DataFrame, ts_col: str, cue_ms: float) -> dict:
    """
    Compute HR change around a cue.
    Uses pre-cue median as baseline, finds peak HR in post-cue window.
    """
    result = {"delta_hr_bpm": None, "delta_hr_latency_ms": None, "pre_hr_median": None}

    pre = _slice_by_time(ppg_df, ts_col, cue_ms - PRE_CUE_S * 1000, cue_ms)
    post = _slice_by_time(ppg_df, ts_col, cue_ms, cue_ms + POST_CUE_S * 1000)

    if 'hr_bpm' not in ppg_df.columns:
        return result

    pre_hr = pre['hr_bpm'].dropna()
    post_hr = post['hr_bpm'].dropna()

    if len(pre_hr) < MIN_SAMPLES or len(post_hr) < MIN_SAMPLES:
        return result

    baseline = float(pre_hr.median())
    result["pre_hr_median"] = baseline

    # Find peak deviation in post-cue
    post_vals = post_hr.values
    post_ts = post[ts_col].values
    peak_idx = int(np.argmax(np.abs(post_vals - baseline)))
    peak_val = float(post_vals[peak_idx])

    result["delta_hr_bpm"] = round(peak_val - baseline, 3)
    result["delta_hr_latency_ms"] = int(post_ts[peak_idx] - cue_ms)

    return result


def _delta_gsr(gsr_df: pd.DataFrame, ts_col: str, cue_ms: float) -> dict:
    """
    Compute GSR/EDA change around a cue.
    """
    result = {"delta_gsr_amplitude": None, "pre_gsr_median": None}

    pre = _slice_by_time(gsr_df, ts_col, cue_ms - PRE_CUE_S * 1000, cue_ms)
    post = _slice_by_time(gsr_df, ts_col, cue_ms, cue_ms + POST_CUE_S * 1000)

    val_col = None
    for c in ['gsr_kohm', 'volts', 'conductance_uS']:
        if c in gsr_df.columns:
            val_col = c
            break
    if val_col is None:
        return result

    pre_vals = pre[val_col].dropna()
    post_vals = post[val_col].dropna()

    if len(pre_vals) < MIN_SAMPLES or len(post_vals) < MIN_SAMPLES:
        return result

    baseline = float(pre_vals.median())
    result["pre_gsr_median"] = baseline

    peak_deviation = float(np.max(np.abs(post_vals.values - baseline)))
    result["delta_gsr_amplitude"] = round(peak_deviation, 6)

    return result


def _head_micro_response(imu_df: pd.DataFrame, ts_col: str, cue_ms: float) -> dict:
    """
    Compute head movement response (gyro jerk) around a cue.
    People involuntarily turn/flinch toward a stimulus.
    """
    result = {"head_response_deg_s": None}

    pre = _slice_by_time(imu_df, ts_col, cue_ms - PRE_CUE_S * 1000, cue_ms)
    post = _slice_by_time(imu_df, ts_col, cue_ms, cue_ms + 3000)  # Short window: 3s

    gyro_cols = [c for c in ['gx_dps', 'gy_dps', 'gz_dps'] if c in imu_df.columns]
    if not gyro_cols:
        # Fallback to old naming
        gyro_cols = [c for c in ['gx', 'gy', 'gz'] if c in imu_df.columns]
    if not gyro_cols:
        return result

    def _gyro_rms(chunk):
        if chunk.empty or len(chunk) < 3:
            return None
        vals = chunk[gyro_cols].dropna().values
        if len(vals) < 3:
            return None
        mag = np.sqrt(np.sum(vals ** 2, axis=1))
        return float(np.sqrt(np.mean(mag ** 2)))

    pre_rms = _gyro_rms(pre)
    post_rms = _gyro_rms(post)

    if pre_rms is not None and post_rms is not None:
        result["head_response_deg_s"] = round(post_rms - pre_rms, 4)

    return result


def _habituation_index(response_magnitudes: list) -> Optional[float]:
    """
    Compute habituation slope: how response magnitude changes across
    sequential cues. Negative slope = habituation (normal).
    Near-zero or positive = failure to habituate (concern).
    """
    if len(response_magnitudes) < 3:
        return None
    # Simple linear regression slope
    x = np.arange(len(response_magnitudes), dtype=float)
    y = np.array(response_magnitudes, dtype=float)
    # Remove NaN
    mask = ~np.isnan(y)
    if mask.sum() < 3:
        return None
    x, y = x[mask], y[mask]
    slope = float(np.polyfit(x, y, 1)[0])
    return round(slope, 6)


def compute_modality_features(event_df: pd.DataFrame) -> dict:
    """
    Aggregate per-event responses into session-level features, grouped by modality.

    Args:
        event_df: DataFrame from event_responses.csv with columns:
            modality, jitter_ms, delta_gsr_amplitude, head_response_deg_s, etc.

    Returns:
        Dict of session-level features:
            Per-modality: {mod}_mean_jitter_ms, {mod}_std_jitter_ms,
                          {mod}_mean_delta_gsr, {mod}_std_delta_gsr,
                          {mod}_mean_head_response, {mod}_habituation_slope,
                          {mod}_event_count
            General: valid_response_rate, total_event_count
    """
    features = {}

    if event_df is None or event_df.empty:
        features["valid_response_rate"] = 0.0
        features["total_event_count"] = 0
        return features

    features["total_event_count"] = len(event_df)

    # Valid response = has a measurable GSR or head response
    has_gsr = event_df.get("delta_gsr_amplitude", pd.Series(dtype=float)).notna()
    has_head = event_df.get("head_response_deg_s", pd.Series(dtype=float)).notna()
    valid_mask = has_gsr | has_head
    features["valid_response_rate"] = round(float(valid_mask.mean()), 4)

    # Per-modality aggregates
    modality_col = "modality"
    if modality_col not in event_df.columns:
        # No modality info — treat all events as a single unknown group
        event_df = event_df.copy()
        event_df[modality_col] = "unknown"

    modalities = event_df[modality_col].dropna().unique().tolist()
    habituation_slopes = {}  # Store for cross-modal comparison

    for mod in modalities:
        mod_df = event_df[event_df[modality_col] == mod]
        prefix = f"{mod}"

        # Jitter
        jitter = mod_df["jitter_ms"].dropna() if "jitter_ms" in mod_df.columns else pd.Series(dtype=float)
        features[f"{prefix}_mean_jitter_ms"] = round(float(jitter.mean()), 3) if len(jitter) > 0 else None
        features[f"{prefix}_std_jitter_ms"] = round(float(jitter.std()), 3) if len(jitter) > 1 else None

        # GSR delta
        gsr = mod_df["delta_gsr_amplitude"].dropna() if "delta_gsr_amplitude" in mod_df.columns else pd.Series(dtype=float)
        features[f"{prefix}_mean_delta_gsr"] = round(float(gsr.mean()), 6) if len(gsr) > 0 else None
        features[f"{prefix}_std_delta_gsr"] = round(float(gsr.std()), 6) if len(gsr) > 1 else None

        # Head response
        head = mod_df["head_response_deg_s"].dropna() if "head_response_deg_s" in mod_df.columns else pd.Series(dtype=float)
        features[f"{prefix}_mean_head_response"] = round(float(head.mean()), 4) if len(head) > 0 else None

        # Habituation slope — linear regression of delta_gsr across sequential cues
        # Negative = normal habituation, zero/positive = impaired (Hultsch et al. 2002)
        gsr_sequence = gsr.values.tolist() if len(gsr) > 0 else []
        slope = _habituation_index(gsr_sequence)
        features[f"{prefix}_habituation_slope"] = slope
        habituation_slopes[mod] = slope

        # Event count for this modality
        features[f"{prefix}_event_count"] = len(mod_df)

    # ── Cross-modal features (future-proofing for vibration) ────────
    if "vibration" in modalities and "light" in modalities:
        light_slope = habituation_slopes.get("light")
        vibration_slope = habituation_slopes.get("vibration")
        if light_slope is not None and vibration_slope is not None:
            features["modality_habituation_diff"] = round(light_slope - vibration_slope, 6)
        else:
            features["modality_habituation_diff"] = None

        # Cross-modal GSR enhancement: does adding a second modality
        # amplify or suppress the GSR response?
        light_gsr = features.get("light_mean_delta_gsr")
        vib_gsr = features.get("vibration_mean_delta_gsr")
        if light_gsr is not None and vib_gsr is not None and light_gsr > 0:
            features["cross_modal_gsr_enhancement"] = round(vib_gsr / light_gsr, 4)
        else:
            features["cross_modal_gsr_enhancement"] = None

    return features


def process_cues(
    session_dir: str,
    output_dir: str,
    ppg_df: pd.DataFrame = None,
    gsr_df: pd.DataFrame = None,
    imu_df: pd.DataFrame = None,
) -> Optional[str]:
    """
    Main entry point. Reads cue logs, computes event-locked features,
    writes event_responses.csv.

    Args:
        session_dir: Path to raw session folder (contains light_cues.csv)
        output_dir: Where to write event_responses.csv
        ppg_df: Pre-loaded PPG/HR dataframe (with t_unix_ms or t_ms column)
        gsr_df: Pre-loaded GSR dataframe
        imu_df: Pre-loaded IMU dataframe
    """
    # Find cue logs
    cue_files = []
    for name in ["light_cues.csv", "vibration_cues.csv"]:
        path = os.path.join(session_dir, name)
        if os.path.exists(path):
            cue_files.append(path)

    if not cue_files:
        print("No cue logs found. Skipping event detection.")
        return None

    # Load all cue events
    all_cues = []
    for cf in cue_files:
        df = _load_csv(cf)
        if not df.empty:
            all_cues.append(df)

    if not all_cues:
        return None

    cues = pd.concat(all_cues, ignore_index=True)
    # Only process fired cues
    if 'status' in cues.columns:
        cues = cues[cues['status'] == 'fired']

    if cues.empty:
        print("No fired cues found.")
        return None

    # Determine timestamp column for each sensor
    ppg_ts = None
    if ppg_df is not None and not ppg_df.empty:
        for c in ['t_unix_ms', 't_unix_ms_read', 't_ms']:
            if c in ppg_df.columns:
                ppg_ts = c
                break

    gsr_ts = None
    if gsr_df is not None and not gsr_df.empty:
        for c in ['t_unix_ms', 't_ms']:
            if c in gsr_df.columns:
                gsr_ts = c
                break

    imu_ts = None
    if imu_df is not None and not imu_df.empty:
        for c in ['t_unix_ms', 't_ms']:
            if c in imu_df.columns:
                imu_ts = c
                break

    # Process each cue
    rows = []
    response_magnitudes = []  # For habituation calculation

    for _, cue in cues.iterrows():
        cue_ms = float(cue.get('fired_t_unix_ms', 0))
        if cue_ms <= 0:
            continue

        row = {
            "event_id": int(cue.get('event_id', 0)),
            "modality": str(cue.get('modality', 'unknown')),
            "fired_t_unix_ms": int(cue_ms),
            "jitter_ms": int(cue.get('jitter_ms', 0)),
        }

        # HR response
        if ppg_df is not None and ppg_ts:
            hr_resp = _delta_hr(ppg_df, ppg_ts, cue_ms)
            row.update(hr_resp)

        # GSR response
        if gsr_df is not None and gsr_ts:
            gsr_resp = _delta_gsr(gsr_df, gsr_ts, cue_ms)
            row.update(gsr_resp)

        # Head micro-response
        if imu_df is not None and imu_ts:
            head_resp = _head_micro_response(imu_df, imu_ts, cue_ms)
            row.update(head_resp)

        # Track response magnitude for habituation
        mag = 0.0
        if row.get('delta_hr_bpm') is not None:
            mag += abs(row['delta_hr_bpm'])
        if row.get('head_response_deg_s') is not None:
            mag += abs(row['head_response_deg_s'])
        response_magnitudes.append(mag if mag > 0 else float('nan'))

        rows.append(row)

    # Add habituation index to all rows
    hab_idx = _habituation_index(response_magnitudes)
    for r in rows:
        r["habituation_index"] = hab_idx

    # Save
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "event_responses.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(rows)} events)")
    return out_path
