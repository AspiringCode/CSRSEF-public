"""
extract_raw_features.py. Last edited: 2026-03-11
Direct feature extraction from raw sensor CSVs.

Bypasses the full pipeline and produces ordered passive context windows:
  - context_30s.csv (canonical passive-model input)
  - context_60s.csv (backward-compatible aggregate)
It also writes event_responses.csv for the session when cue logs exist.

Usage:
    python -m analysis.scripts.extract_raw_features \
        --sessions_dir ./testdata/raw/sessions \
        --output_dir ./output \
        --labels_csv ./labels.csv
"""

import os
import argparse
import math
import numpy as np
import pandas as pd

from analysis.event_detector import process_cues


PASSIVE_WINDOW_S = 30.0
LEGACY_WINDOW_S = 60.0


def _clean_timestamp_series(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return vals

    positive = vals[vals > 0]
    if positive.empty:
        return positive

    # Keep rows close to the dominant timestamp magnitude so stray truncated
    # values cannot create absurd session spans during window construction.
    digit_counts = positive.astype("int64").astype(str).str.len()
    target_digits = int(digit_counts.mode().iloc[0])
    cleaned = positive[digit_counts == target_digits]
    if cleaned.empty:
        cleaned = positive

    median_val = float(cleaned.median())
    lower = median_val * 0.1
    upper = median_val * 10.0
    cleaned = cleaned[(cleaned >= lower) & (cleaned <= upper)]
    return cleaned


def _read_csv(path: str) -> pd.DataFrame:
    if path and os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def _slice_window(df: pd.DataFrame, ts_col: str, start_ms: float, end_ms: float) -> pd.DataFrame:
    if df.empty or ts_col not in df.columns:
        return pd.DataFrame()
    ts = pd.to_numeric(df[ts_col], errors="coerce")
    mask = ts.notna() & (ts >= start_ms) & (ts < end_ms)
    return df[mask].copy()


def _session_bounds(sensor_frames: list) -> tuple:
    starts = []
    ends = []
    for df, ts_col in sensor_frames:
        if df.empty or ts_col not in df.columns:
            continue
        vals = _clean_timestamp_series(df[ts_col])
        if vals.empty:
            continue
        starts.append(float(vals.min()))
        ends.append(float(vals.max()))
    if not starts or not ends:
        return None, None
    return min(starts), max(ends)


def _build_session_index(sessions_dir: str) -> dict:
    """
    Map session folder name -> full path, including nested participant folders.
    A raw session is recognized by the presence of at least one expected sensor file.
    """
    expected = {"imu.csv", "ppg.csv", "gsr.csv", "temp.csv", "light_cues.csv"}
    index = {}
    for root, _, files in os.walk(sessions_dir):
        if not files:
            continue
        if expected.isdisjoint(set(files)):
            continue
        session_id = os.path.basename(root)
        index.setdefault(session_id, root)
    return index


def compute_imu_features(df: pd.DataFrame) -> dict:
    """Extract movement features from an IMU chunk."""
    if len(df) < 10:
        return {}

    features = {}
    ax = df["ax_g"].to_numpy(dtype=float)
    ay = df["ay_g"].to_numpy(dtype=float)
    az = df["az_g"].to_numpy(dtype=float)
    accel_mag = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
    features["mean_accel_mag"] = float(np.mean(accel_mag))
    features["std_accel_mag"] = float(np.std(accel_mag))

    gx = df["gx_dps"].to_numpy(dtype=float)
    gy = df["gy_dps"].to_numpy(dtype=float)
    gz = df["gz_dps"].to_numpy(dtype=float)
    gyro_mag = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
    features["mean_gyro_mag"] = float(np.mean(gyro_mag))
    features["std_gyro_mag"] = float(np.std(gyro_mag))
    features["max_gyro_mag"] = float(np.max(gyro_mag))

    ts = pd.to_numeric(df["t_unix_ms"], errors="coerce").to_numpy(dtype=float)
    dt = np.diff(ts) / 1000.0
    if len(dt) > 0:
        dt[dt == 0] = 0.001
        jerk = np.diff(accel_mag) / dt
        features["mean_jerk"] = float(np.mean(np.abs(jerk)))
        features["std_jerk"] = float(np.std(jerk))
    else:
        features["mean_jerk"] = 0.0
        features["std_jerk"] = 0.0

    features["var_ax"] = float(np.var(ax))
    features["var_ay"] = float(np.var(ay))
    features["var_az"] = float(np.var(az))
    features["var_gx"] = float(np.var(gx))
    features["var_gy"] = float(np.var(gy))
    features["var_gz"] = float(np.var(gz))

    total_var = features["var_ax"] + features["var_ay"] + features["var_az"]
    features["locomotion_conf"] = float(min(1.0, total_var * 50.0))
    features["gait_stability_var"] = float(np.var(gyro_mag))
    return features


def compute_ppg_features(df: pd.DataFrame) -> dict:
    """Extract heart-related features from a PPG chunk."""
    if len(df) < 20:
        return {}

    valid = df.dropna(subset=["red_raw_18b", "ir_raw_18b"])
    if "empty" in valid.columns:
        valid = valid[valid["empty"] == 0]
    if len(valid) < 20:
        return {}

    ir = valid["ir_raw_18b"].to_numpy(dtype=float)
    red = valid["red_raw_18b"].to_numpy(dtype=float)
    ts = pd.to_numeric(valid["t_unix_ms_read"], errors="coerce").to_numpy(dtype=float)

    features = {
        "mean_ir": float(np.mean(ir)),
        "std_ir": float(np.std(ir)),
        "mean_red": float(np.mean(red)),
        "std_red": float(np.std(red)),
        "red_ir_ratio": float(np.mean(red) / np.mean(ir)) if np.mean(ir) > 0 else 0.0,
    }

    ir_detrended = ir - np.convolve(ir, np.ones(50) / 50, mode="same")
    features["ppg_variability"] = float(np.std(ir_detrended))
    features["ppg_duration_s"] = float((ts[-1] - ts[0]) / 1000.0) if len(ts) > 1 else 0.0
    return features


def compute_gsr_features(df: pd.DataFrame) -> dict:
    """Extract galvanic skin response features from a GSR chunk."""
    if len(df) < 5:
        return {}

    volts = df["volts"].to_numpy(dtype=float)
    mean_v = float(np.mean(volts))
    std_v = float(np.std(volts))
    features = {
        "mean_gsr_volts": mean_v,
        "std_gsr_volts": std_v,
        "max_gsr_volts": float(np.max(volts)),
        "min_gsr_volts": float(np.min(volts)),
        "gsr_range": float(np.max(volts) - np.min(volts)),
        "mean_scl": float(1.0 / mean_v) if mean_v > 0 else 0.0,
    }

    if std_v > 0:
        features["gsr_peaks"] = int(np.sum(volts > mean_v + 1.5 * std_v))
    else:
        features["gsr_peaks"] = 0
    return features


def compute_temp_features(df: pd.DataFrame) -> dict:
    """Extract temperature features from a temperature chunk."""
    if len(df) < 5:
        return {}

    ambient = df["temp_ambient_c"].to_numpy(dtype=float)
    obj = df["temp_object_c"].to_numpy(dtype=float)
    return {
        "mean_temp_ambient": float(np.mean(ambient)),
        "std_temp_ambient": float(np.std(ambient)),
        "mean_temp_object": float(np.mean(obj)),
        "std_temp_object": float(np.std(obj)),
        "temp_diff": float(np.mean(obj) - np.mean(ambient)),
    }


def build_passive_windows(
    session_id: str,
    imu_df: pd.DataFrame,
    ppg_df: pd.DataFrame,
    gsr_df: pd.DataFrame,
    temp_df: pd.DataFrame,
    window_s: float,
    index_col: str,
) -> pd.DataFrame:
    sensor_frames = [
        (imu_df, "t_unix_ms"),
        (ppg_df, "t_unix_ms_read"),
        (gsr_df, "t_unix_ms"),
        (temp_df, "t_unix_ms"),
    ]
    session_start_ms, session_end_ms = _session_bounds(sensor_frames)
    if session_start_ms is None or session_end_ms is None:
        return pd.DataFrame()

    window_ms = window_s * 1000.0
    num_windows = max(1, int(math.ceil((session_end_ms - session_start_ms) / window_ms)))
    rows = []

    for window_idx in range(num_windows):
        start_ms = session_start_ms + window_idx * window_ms
        end_ms = start_ms + window_ms

        imu_chunk = _slice_window(imu_df, "t_unix_ms", start_ms, end_ms)
        ppg_chunk = _slice_window(ppg_df, "t_unix_ms_read", start_ms, end_ms)
        gsr_chunk = _slice_window(gsr_df, "t_unix_ms", start_ms, end_ms)
        temp_chunk = _slice_window(temp_df, "t_unix_ms", start_ms, end_ms)

        if imu_chunk.empty and ppg_chunk.empty and gsr_chunk.empty and temp_chunk.empty:
            continue

        row = {
            "session_id": session_id,
            index_col: int(window_idx),
            "window_start_ms": int(start_ms),
            "window_end_ms": int(end_ms),
        }
        row.update(compute_imu_features(imu_chunk))
        row.update(compute_ppg_features(ppg_chunk))
        row.update(compute_gsr_features(gsr_chunk))
        row.update(compute_temp_features(temp_chunk))
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values(index_col).reset_index(drop=True)


def process_session(session_dir: str, session_id: str, output_session_dir: str) -> tuple:
    """Extract passive windows and event responses for a single session."""
    imu_df = _read_csv(os.path.join(session_dir, "imu.csv"))
    ppg_df = _read_csv(os.path.join(session_dir, "ppg.csv"))
    gsr_df = _read_csv(os.path.join(session_dir, "gsr.csv"))
    temp_df = _read_csv(os.path.join(session_dir, "temp.csv"))

    context_30s = build_passive_windows(
        session_id=session_id,
        imu_df=imu_df,
        ppg_df=ppg_df,
        gsr_df=gsr_df,
        temp_df=temp_df,
        window_s=PASSIVE_WINDOW_S,
        index_col="window_idx",
    )
    context_60s = build_passive_windows(
        session_id=session_id,
        imu_df=imu_df,
        ppg_df=ppg_df,
        gsr_df=gsr_df,
        temp_df=temp_df,
        window_s=LEGACY_WINDOW_S,
        index_col="minute_idx",
    )

    process_cues(
        session_dir=session_dir,
        output_dir=output_session_dir,
        ppg_df=ppg_df if not ppg_df.empty else None,
        gsr_df=gsr_df if not gsr_df.empty else None,
        imu_df=imu_df if not imu_df.empty else None,
    )

    return context_30s, context_60s


def main():
    ap = argparse.ArgumentParser(description="Extract passive context windows from raw sensor CSVs")
    ap.add_argument("--sessions_dir", required=True, help="Path to raw sessions directory")
    ap.add_argument(
        "--output_dir",
        required=True,
        help="Where to write context_30s.csv and context_60s.csv per session",
    )
    ap.add_argument("--labels_csv", required=True, help="Path to labels.csv (only process listed sessions)")
    args = ap.parse_args()

    labels = pd.read_csv(args.labels_csv)
    session_ids = labels["session_id"].unique()
    session_index = _build_session_index(args.sessions_dir)

    print(f"Processing {len(session_ids)} sessions from labels...")

    for sid in session_ids:
        session_dir = os.path.join(args.sessions_dir, sid)
        if not os.path.isdir(session_dir):
            session_dir = session_index.get(sid, "")
        if not os.path.isdir(session_dir):
            print(f"  SKIP {sid}: directory not found")
            continue

        out_dir = os.path.join(args.output_dir, sid)
        os.makedirs(out_dir, exist_ok=True)

        context_30s, context_60s = process_session(session_dir, sid, out_dir)
        if context_30s.empty:
            print(f"  SKIP {sid}: no passive windows extracted")
            continue

        out_30s = os.path.join(out_dir, "context_30s.csv")
        context_30s.to_csv(out_30s, index=False)
        print(f"  OK  {sid}: {len(context_30s)} passive 30s windows -> {out_30s}")

        if not context_60s.empty:
            out_60s = os.path.join(out_dir, "context_60s.csv")
            context_60s.to_csv(out_60s, index=False)
            print(f"      wrote {len(context_60s)} legacy 60s windows -> {out_60s}")

    print("\nDone. Train the predictor with:")
    print("  python -m analysis.scripts.train_predictor \\")
    print(f"    --data_dir {args.output_dir} \\")
    print(f"    --labels_csv {args.labels_csv} \\")
    print("    --output_model_dir ./models")


if __name__ == "__main__":
    main()
