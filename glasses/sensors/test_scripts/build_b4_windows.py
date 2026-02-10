#!/usr/bin/env python3
import csv, math, os
from collections import defaultdict

WINDOW_S = 60  # you can change to 30 to match “30–60s context windows” later:contentReference[oaicite:9]{index=9}

def rms(values):
    if not values:
        return None
    return math.sqrt(sum(v*v for v in values) / len(values))

def mean(values):
    if not values:
        return None
    return sum(values) / len(values)

def stdev(values):
    if len(values) < 2:
        return None
    m = mean(values)
    return math.sqrt(sum((v-m)**2 for v in values) / (len(values)-1))

def main(raw_csv_path: str):
    # Read rows and bucket into windows
    buckets = defaultdict(lambda: {"gx": [], "gy": [], "gz": [], "accmag": []})

    with open(raw_csv_path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        first_t = None
        for row in r:
            t = int(row["t_unix_ms"])
            if first_t is None:
                first_t = t
            # window index relative to start
            win = int((t - first_t) / (WINDOW_S * 1000))

            gx = float(row["gx_dps"]); gy = float(row["gy_dps"]); gz = float(row["gz_dps"])
            ax = float(row["ax_g"]);  ay = float(row["ay_g"]);  az = float(row["az_g"])

            buckets[win]["gx"].append(gx)
            buckets[win]["gy"].append(gy)
            buckets[win]["gz"].append(gz)

            accmag = math.sqrt(ax*ax + ay*ay + az*az)
            buckets[win]["accmag"].append(accmag)

    out_path = os.path.join(os.path.dirname(raw_csv_path), f"table_b4_windows_{WINDOW_S}s.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        # Table B4 columns (we fill what we can now):contentReference[oaicite:10]{index=10}
        w.writerow([
            "minute_index",
            "Mean_HR_bpm",
            "SpO2_pct",
            "GSR_Mean_uS",
            "Gait_Stability_unitless",
            "Head_Jitter_degps_RMS",
            "Blink_Rate_per_min",
            "Speech_Silence_Ratio",
            "Environmental_Context_Tag",
            "Notes"
        ])

        for win in sorted(buckets.keys()):
            b = buckets[win]

            # Head jitter: RMS of gyro magnitude (deg/s)
            gmag = [math.sqrt(x*x + y*y + z*z) for x, y, z in zip(b["gx"], b["gy"], b["gz"])]
            head_jitter = rms(gmag)

            # Gait stability (placeholder): higher = steadier
            # accel magnitude near 1g when steady; more variance => less stable
            acc_sd = stdev(b["accmag"])
            gait_stability = None if acc_sd is None else (1.0 / (1.0 + acc_sd))

            # Unknown sensors for now:
            w.writerow([
                win,
                "", "", "",                      # HR, SpO2, GSR
                f"{gait_stability:.4f}" if gait_stability is not None else "",
                f"{head_jitter:.4f}" if head_jitter is not None else "",
                "", "", "", ""                   # blink, speech, context, notes
            ])

    print("Wrote:", out_path)

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python3 build_b4_windows.py /path/to/imu_temp_switch.csv")
        raise SystemExit(2)
    main(sys.argv[1])
