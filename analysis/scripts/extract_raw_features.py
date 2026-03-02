"""
Direct Feature Extraction from Raw Sensor CSVs.

Bypasses the full pipeline (which requires audio/vision models) and
produces context_60s.csv directly from IMU, PPG, GSR, and temp CSVs.

Usage:
    python -m analysis.scripts.extract_raw_features \
        --sessions_dir ./testdata/raw/sessions \
        --output_dir ./output \
        --labels_csv ./labels.csv
"""

import os
import argparse
import numpy as np
import pandas as pd

from analysis.event_detector import process_cues, compute_modality_features


def compute_imu_features(imu_path: str) -> dict:
    """Extract movement features from raw IMU data."""
    df = pd.read_csv(imu_path)
    if len(df) < 10:
        return {}

    features = {}
    # Acceleration magnitude
    ax, ay, az = df["ax_g"].values, df["ay_g"].values, df["az_g"].values
    accel_mag = np.sqrt(ax**2 + ay**2 + az**2)
    features["mean_accel_mag"] = float(np.mean(accel_mag))
    features["std_accel_mag"] = float(np.std(accel_mag))

    # Gyroscope magnitude (head movement)
    gx, gy, gz = df["gx_dps"].values, df["gy_dps"].values, df["gz_dps"].values
    gyro_mag = np.sqrt(gx**2 + gy**2 + gz**2)
    features["mean_gyro_mag"] = float(np.mean(gyro_mag))
    features["std_gyro_mag"] = float(np.std(gyro_mag))
    features["max_gyro_mag"] = float(np.max(gyro_mag))

    # Jerk (derivative of acceleration)
    dt = np.diff(df["t_unix_ms"].values) / 1000.0  # seconds
    dt[dt == 0] = 0.001  # avoid division by zero
    jerk = np.diff(accel_mag) / dt
    features["mean_jerk"] = float(np.mean(np.abs(jerk)))
    features["std_jerk"] = float(np.std(jerk))

    # IMU variance per axis (stability proxy)
    features["var_ax"] = float(np.var(ax))
    features["var_ay"] = float(np.var(ay))
    features["var_az"] = float(np.var(az))
    features["var_gx"] = float(np.var(gx))
    features["var_gy"] = float(np.var(gy))
    features["var_gz"] = float(np.var(gz))

    # Locomotion confidence (simple: high accel variance = moving)
    total_var = features["var_ax"] + features["var_ay"] + features["var_az"]
    features["locomotion_conf"] = float(min(1.0, total_var * 50))

    # Gait stability variance (gyro variance under movement)
    features["gait_stability_var"] = float(np.var(gyro_mag))

    return features


def compute_ppg_features(ppg_path: str) -> dict:
    """Extract heart-related features from raw PPG data."""
    df = pd.read_csv(ppg_path)
    if len(df) < 20:
        return {}

    features = {}
    # Filter out empty/error rows
    valid = df.dropna(subset=["red_raw_18b", "ir_raw_18b"])
    if "empty" in valid.columns:
        valid = valid[valid["empty"] == 0]

    if len(valid) < 20:
        return {}

    ir = valid["ir_raw_18b"].values.astype(float)
    red = valid["red_raw_18b"].values.astype(float)
    ts = valid["t_unix_ms_read"].values.astype(float)

    features["mean_ir"] = float(np.mean(ir))
    features["std_ir"] = float(np.std(ir))
    features["mean_red"] = float(np.mean(red))
    features["std_red"] = float(np.std(red))

    # Pulse ratio (proxy for SpO2 calculation)
    if np.mean(ir) > 0:
        features["red_ir_ratio"] = float(np.mean(red) / np.mean(ir))
    else:
        features["red_ir_ratio"] = 0.0

    # PPG variability (proxy for HRV)
    ir_detrended = ir - np.convolve(ir, np.ones(50)/50, mode="same")
    features["ppg_variability"] = float(np.std(ir_detrended))

    # Duration in seconds
    if len(ts) > 1:
        duration_s = (ts[-1] - ts[0]) / 1000.0
        features["ppg_duration_s"] = float(duration_s)
    else:
        features["ppg_duration_s"] = 0.0

    return features


def compute_gsr_features(gsr_path: str) -> dict:
    """Extract galvanic skin response features."""
    df = pd.read_csv(gsr_path)
    if len(df) < 5:
        return {}

    features = {}
    volts = df["volts"].values.astype(float)
    features["mean_gsr_volts"] = float(np.mean(volts))
    features["std_gsr_volts"] = float(np.std(volts))
    features["max_gsr_volts"] = float(np.max(volts))
    features["min_gsr_volts"] = float(np.min(volts))
    features["gsr_range"] = float(np.max(volts) - np.min(volts))

    # Skin conductance level (inverse of resistance)
    features["mean_scl"] = float(1.0 / np.mean(volts)) if np.mean(volts) > 0 else 0.0

    # Number of GSR peaks (simple threshold crossing)
    mean_v = np.mean(volts)
    std_v = np.std(volts)
    if std_v > 0:
        peaks = np.sum(volts > mean_v + 1.5 * std_v)
        features["gsr_peaks"] = int(peaks)
    else:
        features["gsr_peaks"] = 0

    return features


def compute_temp_features(temp_path: str) -> dict:
    """Extract temperature features."""
    df = pd.read_csv(temp_path)
    if len(df) < 5:
        return {}

    features = {}
    ambient = df["temp_ambient_c"].values.astype(float)
    obj = df["temp_object_c"].values.astype(float)

    features["mean_temp_ambient"] = float(np.mean(ambient))
    features["std_temp_ambient"] = float(np.std(ambient))
    features["mean_temp_object"] = float(np.mean(obj))
    features["std_temp_object"] = float(np.std(obj))
    features["temp_diff"] = float(np.mean(obj) - np.mean(ambient))

    return features


def compute_mic_features(mic_path: str) -> dict:
    """Extract microphone-level features from mic.csv."""
    try:
        df = pd.read_csv(mic_path)
    except Exception:
        return {}
    if len(df) < 5:
        return {}

    features = {}

    # Handle different mic.csv schemas
    if "rms" in df.columns:
        rms = df["rms"].values.astype(float)
        features["mean_rms"] = float(np.mean(rms))
        features["std_rms"] = float(np.std(rms))
        features["max_rms"] = float(np.max(rms))
        speech_threshold = 0.01
        features["est_speech_frac"] = float(np.mean(rms > speech_threshold))
    if "peak" in df.columns:
        peak = df["peak"].values.astype(float)
        features["mean_peak"] = float(np.mean(peak))

    # If mic.csv only has timestamps + frames (no rms/peak), derive basic stats
    if "frames" in df.columns and "mean_rms" not in features:
        features["mic_frames_total"] = int(df["frames"].sum())
        if "overflowed" in df.columns:
            features["mic_overflow_frac"] = float(df["overflowed"].mean())

    return features


def process_session(session_dir: str, session_id: str) -> dict:
    """Extract all available features from a single session."""
    features = {"session_id": session_id}

    # IMU
    imu_path = os.path.join(session_dir, "imu.csv")
    if os.path.exists(imu_path) and os.path.getsize(imu_path) > 100:
        features.update(compute_imu_features(imu_path))

    # PPG
    ppg_path = os.path.join(session_dir, "ppg.csv")
    if os.path.exists(ppg_path) and os.path.getsize(ppg_path) > 100:
        features.update(compute_ppg_features(ppg_path))

    # GSR
    gsr_path = os.path.join(session_dir, "gsr.csv")
    if os.path.exists(gsr_path) and os.path.getsize(gsr_path) > 100:
        features.update(compute_gsr_features(gsr_path))

    # Temperature
    temp_path = os.path.join(session_dir, "temp.csv")
    if os.path.exists(temp_path) and os.path.getsize(temp_path) > 100:
        features.update(compute_temp_features(temp_path))

    # TODO: Re-enable when microphone hardware is ready
    # mic_path = os.path.join(session_dir, "mic.csv")
    # if os.path.exists(mic_path) and os.path.getsize(mic_path) > 100:
    #     features.update(compute_mic_features(mic_path))

    # ── Event features (light cue responses) ─────────────────────
    # Load sensor DataFrames for event detection
    imu_df = None
    imu_path = os.path.join(session_dir, "imu.csv")
    if os.path.exists(imu_path) and os.path.getsize(imu_path) > 100:
        try:
            imu_df = pd.read_csv(imu_path)
        except Exception:
            pass

    gsr_df = None
    gsr_path = os.path.join(session_dir, "gsr.csv")
    if os.path.exists(gsr_path) and os.path.getsize(gsr_path) > 100:
        try:
            gsr_df = pd.read_csv(gsr_path)
        except Exception:
            pass

    ppg_df = None
    ppg_path = os.path.join(session_dir, "ppg.csv")
    if os.path.exists(ppg_path) and os.path.getsize(ppg_path) > 100:
        try:
            ppg_df = pd.read_csv(ppg_path)
        except Exception:
            pass

    # Generate event_responses.csv and compute session-level aggregates
    evt_output_dir = os.path.join(os.path.dirname(session_dir), "..", "output", session_id)
    evt_path = process_cues(
        session_dir=session_dir,
        output_dir=evt_output_dir,
        ppg_df=ppg_df,
        gsr_df=gsr_df,
        imu_df=imu_df,
    )

    if evt_path and os.path.exists(evt_path):
        try:
            event_df = pd.read_csv(evt_path)
            evt_features = compute_modality_features(event_df)
            # Prefix all event features with evt_
            for k, v in evt_features.items():
                features[f"evt_{k}"] = v
        except Exception as e:
            print(f"  WARN: Event feature extraction failed: {e}")
    else:
        # No cue data — still add empty event features
        evt_features = compute_modality_features(pd.DataFrame())
        for k, v in evt_features.items():
            features[f"evt_{k}"] = v

    return features


def main():
    ap = argparse.ArgumentParser(description="Extract features from raw sensor CSVs")
    ap.add_argument("--sessions_dir", required=True, help="Path to raw sessions directory")
    ap.add_argument("--output_dir", required=True, help="Where to write context_60s.csv per session")
    ap.add_argument("--labels_csv", required=True, help="Path to labels.csv (only process listed sessions)")
    args = ap.parse_args()

    labels = pd.read_csv(args.labels_csv)
    session_ids = labels["session_id"].unique()

    print(f"Processing {len(session_ids)} sessions from labels...")

    for sid in session_ids:
        session_dir = os.path.join(args.sessions_dir, sid)
        if not os.path.isdir(session_dir):
            print(f"  SKIP {sid}: directory not found")
            continue

        features = process_session(session_dir, sid)
        n_features = len(features) - 1  # exclude session_id
        if n_features < 3:
            print(f"  SKIP {sid}: only {n_features} features extracted")
            continue

        # Write as a single-row context_60s.csv (whole session = one window)
        out_dir = os.path.join(args.output_dir, sid)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "context_60s.csv")

        df = pd.DataFrame([features])
        df.to_csv(out_path, index=False)
        print(f"  OK  {sid}: {n_features} features -> {out_path}")

    print("\nDone. Now run train_predictor.py:")
    print(f"  python -m analysis.scripts.train_predictor \\")
    print(f"    --data_dir {args.output_dir} \\")
    print(f"    --labels_csv {args.labels_csv} \\")
    print(f"    --output_model_dir ./models")


if __name__ == "__main__":
    main()
