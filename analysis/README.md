# Context Encoder - Offline Analysis (Seperate from Raspberry Pi Code file)

This tool processes raw session data (Video, Audio, IMU) from the CSRSEF Smart Glasses and generates semantic context logs and embeddings.

## Installation

```bash
pip install -r requirements.txt
# Ensure ffmpeg is installed and on your PATH
```

## Usage

Run the module as a script:

```bash
python -m context_encoder --session_dir "path/to/data/raw/sessions/session_id" --output_dir "path/to/output"
```

If `--output_dir` is omitted, input `session_dir` is used.

## Outputs

1. **`context_2s.csv`**: Granular 2-second window predictions.

   * `t_start_ms`, `t_end_ms`: Timestamp
   * `p_indoor`: Probability (0-1) of being indoors (Audio+Vis Fusion)
   * `p_speech`: Probability (0-1) of speech presence
   * `noise_bucket`: `quiet` | `moderate` | `loud`
   * `activity_bucket`: `still` | `light` | `active`
   * `e_ctx`: 256-dim embedding vector (JSON list)
2. **`context_60s.csv`**: aggregated 1-minute summaries.

   * `mean_p_indoor`, `mean_p_speech`
   * Percentage of time in noise/activity buckets
   * Transition counts (stability metric)
   * `embedding_summary`: Mean embedding for the minute
3. **`debug/`**:

   * Snapshots (images) and JSON stats per minute for visualization.
4. **`table_b4_windows_60s.csv`**:

   * Research Table B4 export with per-minute physiological/context fields.
   * Populates from `imu.csv`, `ppg.csv`, `gsr.csv`, and context outputs where available.
   * `Blink_Rate_per_min` is left blank unless a blink detector is added.
   * `GSR_Mean_uS` is left blank unless resistor calibration is configured in code.
5. **`table_c2_context_60s.csv`**:

   * Research Table C2-style minute-level context summary derived from `context_2s.csv` and `context_60s.csv`.
   * Includes dominant noise/activity buckets, transitions, speech/silence ratio, and context tag.
