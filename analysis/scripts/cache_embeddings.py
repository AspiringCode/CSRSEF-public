"""
File: cache_embeddings.py
Last edited: 2026-03-26
Description: Script to cache embeddings (Vision, Audio, IMU)
"""

import os
import argparse
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm
import torch

from analysis.context_encoder.config import DEFAULT_CONFIG
from analysis.context_encoder.io_utils import IOHandler, VideoReader
from analysis.context_encoder.models import VisionModel, AudioModel
from analysis.context_encoder.features import compute_imu_features

def cache_session(session_dir, output_dir, device="cpu"):
    print(f"Caching embeddings for: {session_dir}")
    os.makedirs(output_dir, exist_ok=True)
    
    config = DEFAULT_CONFIG
    # Use 10s subwindows matching config
    hop_len = config.subwindow_len_s
    win_len = config.subwindow_len_s
    
    # Models
    viz = VisionModel(config.clip_model_name, device=device)
    aud = AudioModel(config.clap_model_name, device=device)
    
    io = IOHandler(session_dir)
    audio_path = io.ensure_audio()
    
    y, sr = librosa.load(audio_path, sr=config.sample_rate) if audio_path else (np.zeros(0), config.sample_rate)
    duration_s = librosa.get_duration(y=y, sr=sr)
    
    imu_df = io.load_imu()
    video_reader = VideoReader(io.video_path) if io.video_path else None
    
    num_windows = int(duration_s // hop_len)
    
    index_rows = []
    
    for i in tqdm(range(num_windows)):
        t_start = i * hop_len
        t_end = t_start + win_len
        ts_str = f"{int(t_start*1000)}"
        
        # Paths
        vis_path = os.path.join(output_dir, f"vis_{ts_str}.npy")
        aud_path = os.path.join(output_dir, f"aud_{ts_str}.npy")
        imu_path = os.path.join(output_dir, f"imu_{ts_str}.npy")
        
        # 1. Vision
        if not os.path.exists(vis_path):
            frame = video_reader.get_frame_at(t_start + win_len/2) if video_reader else None
            if frame is not None:
                res = viz.predict(frame)
                np.save(vis_path, res['embedding'])
            else:
                np.save(vis_path, np.zeros(512))
        
        # 2. Audio
        if not os.path.exists(aud_path):
            s = int(t_start * sr)
            e = int(t_end * sr)
            chunk = y[s:e] if len(y) > 0 else np.zeros(int(win_len*sr))
            res = aud.predict(chunk, sr)
            np.save(aud_path, res['embedding'])
            
        # 3. IMU (Raw features vector)
        if not os.path.exists(imu_path):
            if not imu_df.empty:
                mask = (imu_df['t_ms'] >= t_start * 1000) & (imu_df['t_ms'] < t_end * 1000)
                ichunk = imu_df[mask]
                ifeats = compute_imu_features(ichunk)
                # Flatten dict to vector [var, jitter, loco_conf]
                vec = np.array([
                    ifeats.get('acc_mag_var', 0),
                    ifeats.get('head_jitter', 0),
                    ifeats.get('locomotion_conf', 0)
                ])
                np.save(imu_path, vec)
            else:
                np.save(imu_path, np.zeros(3))
        
        index_rows.append({
            "t_start_ms": int(t_start * 1000),
            "vis_file": os.path.basename(vis_path),
            "aud_file": os.path.basename(aud_path),
            "imu_file": os.path.basename(imu_path)
        })
        
    pd.DataFrame(index_rows).to_csv(os.path.join(output_dir, "embeddings_index.csv"), index=False)
    if video_reader: video_reader.close()
    print("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    
    cache_session(args.session_dir, args.output_dir, args.device)

