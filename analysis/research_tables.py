"""
File: research_tables.py
Last edited: 2026-03-26
Description: Implements research tables functionality for the analysis package.
"""

import json
import math
import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from analysis.event_detector import compute_modality_features


def _load_csv_if_exists(path: str) -> pd.DataFrame:
    if not path or not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _first_existing(base_dir: str, names) -> Optional[str]:
    for name in names:
        p = os.path.join(base_dir, name)
        if os.path.exists(p):
            return p
    return None


def _to_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _rms(values: np.ndarray) -> Optional[float]:
    if values.size == 0:
        return None
    return float(np.sqrt(np.mean(np.square(values))))


def _safe_spo2(red: np.ndarray, ir: np.ndarray) -> Optional[float]:
    if red.size < 8 or ir.size < 8:
        return None
    red_mean = float(np.mean(red))
    ir_mean = float(np.mean(ir))
    red_std = float(np.std(red))
    ir_std = float(np.std(ir))
    if red_mean <= 0 or ir_mean <= 0 or red_std <= 0 or ir_std <= 0:
        return None
    ratio = (red_std / red_mean) / (ir_std / ir_mean)
    spo2 = 110.0 - 25.0 * ratio
    return float(np.clip(spo2, 70.0, 100.0))


def _safe_hr_from_ir(ir: np.ndarray, t_ms: np.ndarray) -> Optional[float]:
    if ir.size < 20 or t_ms.size < 20:
        return None
    duration_s = max(1e-3, (float(t_ms[-1]) - float(t_ms[0])) / 1000.0)
    fs = ir.size / duration_s
    if fs < 2.0:
        return None
    sig = ir.astype(np.float64) - float(np.mean(ir))
    prom = max(1.0, np.std(sig) * 0.2)
    min_dist = max(1, int(fs * 0.35))
    peaks, _ = find_peaks(sig, distance=min_dist, prominence=prom)
    if peaks.size < 2:
        return None
    hr = peaks.size * 60.0 / duration_s
    if hr < 30.0 or hr > 220.0:
        return None
    return float(hr)


def _safe_gsr_uS(volts: np.ndarray, vcc: float = 3.3, r_ref_ohms: Optional[float] = None) -> Optional[float]:
    if volts.size == 0 or r_ref_ohms is None or r_ref_ohms <= 0:
        return None
    v = np.clip(volts, 1e-6, vcc - 1e-6)
    r_skin = r_ref_ohms * v / (vcc - v)
    conductance = 1e6 / r_skin
    return float(np.mean(conductance))


def _speech_silence_ratio_from_context(context_2s_minute: pd.DataFrame, threshold: float = 0.5) -> Optional[float]:
    if context_2s_minute.empty or "p_speech" not in context_2s_minute.columns:
        return None
    p = _to_num(context_2s_minute["p_speech"]).dropna()
    if p.empty:
        return None
    speech = int((p >= threshold).sum())
    silence = int((p < threshold).sum())
    if silence == 0:
        return float(speech) if speech > 0 else None
    return float(speech / silence)


def _environment_tag(context_60_row: pd.Series) -> str:
    if context_60_row is None or context_60_row.empty:
        return ""
    p_indoor = float(context_60_row.get("mean_p_indoor", 0.5))
    place = "indoor" if p_indoor >= 0.5 else "outdoor"

    noise_vals = {
        "quiet": float(context_60_row.get("noise_quiet_pct", 0.0)),
        "moderate": float(context_60_row.get("noise_mod_pct", 0.0)),
        "loud": float(context_60_row.get("noise_loud_pct", 0.0)),
    }
    act_vals = {
        "still": float(context_60_row.get("act_still_pct", 0.0)),
        "light": float(context_60_row.get("act_light_pct", 0.0)),
        "active": float(context_60_row.get("act_active_pct", 0.0)),
    }
    dom_noise = max(noise_vals, key=noise_vals.get)
    dom_act = max(act_vals, key=act_vals.get)
    return f"{place}|noise:{dom_noise}|activity:{dom_act}"


def build_b4_table(
    session_dir: str,
    context_dir: str,
    output_dir: str,
    window_s: int = 60,
    gsr_ref_ohms: Optional[float] = None,
) -> str:
    imu = _load_csv_if_exists(_first_existing(session_dir, ["imu.csv"]))
    ppg = _load_csv_if_exists(_first_existing(session_dir, ["ppg.csv"]))
    gsr = _load_csv_if_exists(_first_existing(session_dir, ["gsr.csv"]))
    context_2s = _load_csv_if_exists(_first_existing(context_dir, ["context_2s.csv"]))
    context_60s = _load_csv_if_exists(_first_existing(context_dir, ["context_60s.csv"]))

    event_responses = _load_csv_if_exists(_first_existing(context_dir, ["event_responses.csv"]))
    evt_features = compute_modality_features(event_responses)

    for df, ts_col in ((imu, "t_unix_ms"), (ppg, "t_unix_ms_read"), (gsr, "t_unix_ms")):
        if ts_col in df.columns:
            df[ts_col] = _to_num(df[ts_col])
            df.dropna(subset=[ts_col], inplace=True)

    t0_candidates = []
    if not imu.empty and "t_unix_ms" in imu.columns:
        t0_candidates.append(float(imu["t_unix_ms"].min()))
    if not ppg.empty and "t_unix_ms_read" in ppg.columns:
        t0_candidates.append(float(ppg["t_unix_ms_read"].min()))
    if not gsr.empty and "t_unix_ms" in gsr.columns:
        t0_candidates.append(float(gsr["t_unix_ms"].min()))
    t0_ms = min(t0_candidates) if t0_candidates else 0.0

    def _add_minute(df: pd.DataFrame, ts_col: str):
        if not df.empty and ts_col in df.columns:
            df["minute_index"] = ((_to_num(df[ts_col]) - t0_ms) / (window_s * 1000.0)).astype(int)

    _add_minute(imu, "t_unix_ms")
    _add_minute(ppg, "t_unix_ms_read")
    _add_minute(gsr, "t_unix_ms")

    if not context_2s.empty and "t_start_ms" in context_2s.columns:
        context_2s["minute_index"] = (_to_num(context_2s["t_start_ms"]) / (window_s * 1000.0)).astype(int)
    if not context_60s.empty and "minute_idx" in context_60s.columns:
        context_60s["minute_index"] = _to_num(context_60s["minute_idx"]).astype(int)

    minute_sets = []
    if "minute_index" in imu.columns:
        minute_sets.append(set(imu["minute_index"].dropna().astype(int).tolist()))
    if "minute_index" in ppg.columns:
        minute_sets.append(set(ppg["minute_index"].dropna().astype(int).tolist()))
    if "minute_index" in gsr.columns:
        minute_sets.append(set(gsr["minute_index"].dropna().astype(int).tolist()))
    if "minute_index" in context_2s.columns:
        minute_sets.append(set(context_2s["minute_index"].dropna().astype(int).tolist()))
    if "minute_index" in context_60s.columns:
        minute_sets.append(set(context_60s["minute_index"].dropna().astype(int).tolist()))
    minute_indices = sorted(set().union(*minute_sets)) if minute_sets else []

    rows = []
    for minute in minute_indices:
        imu_m = imu[imu["minute_index"] == minute] if "minute_index" in imu.columns else pd.DataFrame()
        ppg_m = ppg[ppg["minute_index"] == minute] if "minute_index" in ppg.columns else pd.DataFrame()
        gsr_m = gsr[gsr["minute_index"] == minute] if "minute_index" in gsr.columns else pd.DataFrame()
        c2_m = context_2s[context_2s["minute_index"] == minute] if "minute_index" in context_2s.columns else pd.DataFrame()
        c60_m = context_60s[context_60s["minute_index"] == minute] if "minute_index" in context_60s.columns else pd.DataFrame()
        c60_row = c60_m.iloc[0] if not c60_m.empty else pd.Series(dtype=float)

        head_jitter = None
        gait_stability = None
        if not imu_m.empty:
            gx = _to_num(imu_m.get("gx_dps", pd.Series(dtype=float))).dropna().values
            gy = _to_num(imu_m.get("gy_dps", pd.Series(dtype=float))).dropna().values
            gz = _to_num(imu_m.get("gz_dps", pd.Series(dtype=float))).dropna().values
            n = min(gx.size, gy.size, gz.size)
            if n > 0:
                gmag = np.sqrt(np.square(gx[:n]) + np.square(gy[:n]) + np.square(gz[:n]))
                head_jitter = _rms(gmag)

            ax = _to_num(imu_m.get("ax_g", pd.Series(dtype=float))).dropna().values
            ay = _to_num(imu_m.get("ay_g", pd.Series(dtype=float))).dropna().values
            az = _to_num(imu_m.get("az_g", pd.Series(dtype=float))).dropna().values
            m = min(ax.size, ay.size, az.size)
            if m > 1:
                accmag = np.sqrt(np.square(ax[:m]) + np.square(ay[:m]) + np.square(az[:m]))
                gait_stability = float(1.0 / (1.0 + np.std(accmag)))

        hr_bpm = None
        spo2_pct = None
        if not ppg_m.empty:
            red_col = "red_raw_18b" if "red_raw_18b" in ppg_m.columns else ("red_raw_16b" if "red_raw_16b" in ppg_m.columns else None)
            ir_col = "ir_raw_18b" if "ir_raw_18b" in ppg_m.columns else ("ir_raw_16b" if "ir_raw_16b" in ppg_m.columns else None)
            if red_col and ir_col:
                red = _to_num(ppg_m[red_col]).dropna().values
                ir = _to_num(ppg_m[ir_col]).dropna().values
                ts = _to_num(ppg_m.get("t_unix_ms_read", pd.Series(dtype=float))).dropna().values
                k = min(red.size, ir.size, ts.size)
                if k > 0:
                    red = red[:k]
                    ir = ir[:k]
                    ts = ts[:k]
                    spo2_pct = _safe_spo2(red, ir)
                    hr_bpm = _safe_hr_from_ir(ir, ts)

        gsr_uS = None
        if not gsr_m.empty:
            volts = _to_num(gsr_m.get("volts", pd.Series(dtype=float))).dropna().values
            gsr_uS = _safe_gsr_uS(volts, r_ref_ohms=gsr_ref_ohms)

        ss_ratio = _speech_silence_ratio_from_context(c2_m, threshold=0.5)
        env_tag = _environment_tag(c60_row)
        notes = "" if gsr_ref_ohms else "GSR_uS blank (no resistor calibration set)"

        rows.append(
            {
                "minute_index": int(minute),
                "Mean_HR_bpm": "" if hr_bpm is None else round(hr_bpm, 3),
                "SpO2_pct": "" if spo2_pct is None else round(spo2_pct, 3),
                "GSR_Mean_uS": "" if gsr_uS is None else round(gsr_uS, 3),
                "Gait_Stability_unitless": "" if gait_stability is None else round(gait_stability, 4),
                "Head_Jitter_degps_RMS": "" if head_jitter is None else round(head_jitter, 4),
                "Blink_Rate_per_min": "",
                "Speech_Silence_Ratio": "" if ss_ratio is None else round(ss_ratio, 4),
                "Environmental_Context_Tag": env_tag,
                # Session-level event features (same across all minutes)
                "Light_Habituation_Slope": evt_features.get("light_habituation_slope", ""),
                "Light_Mean_Jitter_ms": evt_features.get("light_mean_jitter_ms", ""),
                "Light_Mean_GSR_Delta": evt_features.get("light_mean_delta_gsr", ""),
                "Light_Mean_Head_Response": evt_features.get("light_mean_head_response", ""),
                "Light_Valid_Events": evt_features.get("light_event_count", ""),
                "Notes": notes,
            }
        )

    out_path = os.path.join(output_dir, f"table_b4_windows_{window_s}s.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def build_c2_table(context_dir: str, output_dir: str) -> str:
    context_2s = _load_csv_if_exists(_first_existing(context_dir, ["context_2s.csv"]))
    context_60s = _load_csv_if_exists(_first_existing(context_dir, ["context_60s.csv"]))

    if context_60s.empty:
        out_path = os.path.join(output_dir, "table_c2_context_60s.csv")
        pd.DataFrame(
            columns=[
                "minute_index",
                "mean_p_indoor",
                "mean_p_speech",
                "dominant_noise_bucket",
                "dominant_activity_bucket",
                "noise_transitions",
                "activity_transitions",
                "speech_silence_ratio",
                "environmental_context_tag",
                "embedding_l2_norm",
            ]
        ).to_csv(out_path, index=False)
        return out_path

    if "minute_idx" in context_60s.columns:
        context_60s["minute_index"] = _to_num(context_60s["minute_idx"]).astype(int)
    else:
        context_60s["minute_index"] = np.arange(len(context_60s), dtype=int)

    if not context_2s.empty and "t_start_ms" in context_2s.columns:
        context_2s["minute_index"] = (_to_num(context_2s["t_start_ms"]) / 60000.0).astype(int)

    rows = []
    for _, r in context_60s.iterrows():
        minute = int(r["minute_index"])
        noise_vals = {
            "quiet": float(r.get("noise_quiet_pct", 0.0)),
            "moderate": float(r.get("noise_mod_pct", 0.0)),
            "loud": float(r.get("noise_loud_pct", 0.0)),
        }
        act_vals = {
            "still": float(r.get("act_still_pct", 0.0)),
            "light": float(r.get("act_light_pct", 0.0)),
            "active": float(r.get("act_active_pct", 0.0)),
        }
        dom_noise = max(noise_vals, key=noise_vals.get)
        dom_act = max(act_vals, key=act_vals.get)
        env_tag = _environment_tag(r)

        ss_ratio = None
        if not context_2s.empty:
            c2m = context_2s[context_2s["minute_index"] == minute]
            ss_ratio = _speech_silence_ratio_from_context(c2m, threshold=0.5)

        emb_norm = None
        emb = r.get("embedding_summary", "")
        if isinstance(emb, str) and emb.strip():
            try:
                emb_v = np.array(json.loads(emb), dtype=np.float64)
                emb_norm = float(np.linalg.norm(emb_v))
            except Exception:
                emb_norm = None

        rows.append(
            {
                "minute_index": minute,
                "mean_p_indoor": round(float(r.get("mean_p_indoor", 0.0)), 6),
                "mean_p_speech": round(float(r.get("mean_p_speech", 0.0)), 6),
                "dominant_noise_bucket": dom_noise,
                "dominant_activity_bucket": dom_act,
                "noise_transitions": int(r.get("noise_transitions", 0)),
                "activity_transitions": int(r.get("activity_transitions", 0)),
                "speech_silence_ratio": "" if ss_ratio is None else round(ss_ratio, 4),
                "environmental_context_tag": env_tag,
                "embedding_l2_norm": "" if emb_norm is None else round(emb_norm, 6),
            }
        )

    out_path = os.path.join(output_dir, "table_c2_context_60s.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def build_b4_c2_tables(
    session_dir: str,
    context_dir: str,
    output_dir: str,
    window_s: int = 60,
    gsr_ref_ohms: Optional[float] = None,
) -> Tuple[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    b4_path = build_b4_table(
        session_dir=session_dir,
        context_dir=context_dir,
        output_dir=output_dir,
        window_s=window_s,
        gsr_ref_ohms=gsr_ref_ohms,
    )
    c2_path = build_c2_table(context_dir=context_dir, output_dir=output_dir)
    return b4_path, c2_path

