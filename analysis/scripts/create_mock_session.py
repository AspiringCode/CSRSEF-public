"""
Script to create a 'Mock Session' from an external video (e.g., Ego4D).
Generates a valid session structure:
  session_name/
    camera.mp4  (copy of input video)
    imu.csv     (synthesized dummy data)
    audio.wav   (pipeline will extract this from mp4 automatically)

Usage:
  python -m analysis.scripts.create_mock_session --video_path /path/to/ego4d.mp4 --session_name mock_cooking --motion_preset walking
"""
import os
import shutil
import argparse
import numpy as np
import pandas as pd
# Use moviepy or opencv to get duration if possible, else default to known or ask user
# We'll use context_encoder.io_utils if available, but that requires the session structure first.
# We'll try to just use raw ffmpeg or assumption.
import cv2 

def create_mock_session(video_path, output_root, session_name, motion="static"):
    if not os.path.exists(video_path):
        print(f"Error: Video not found at {video_path}")
        return

    session_dir = os.path.join(output_root, session_name)
    os.makedirs(session_dir, exist_ok=True)
    
    # 1. Copy Video
    target_vid = os.path.join(session_dir, "camera.mp4")
    print(f"Copying video to {target_vid}...")
    shutil.copy(video_path, target_vid)
    
    # 2. Get Duration
    try:
        cap = cv2.VideoCapture(target_vid)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration_s = frame_count / fps if fps > 0 else 60.0 # Default 60s
        cap.release()
    except Exception as e:
        print(f"Warning: Could not determine duration ({e}). Defaulting to 60s.")
        duration_s = 60.0
        
    print(f"Video duration: {duration_s:.1f}s")
    
    # 3. Generate Dummy IMU
    # Rate: 50 Hz
    t = np.arange(0, duration_s, 0.02) # 0.02s = 50Hz
    n_samples = len(t)
    
    # Initialize zero
    ax = np.zeros(n_samples)
    ay = np.zeros(n_samples) # Vertical-ish
    az = np.zeros(n_samples) # Forward-ish
    gx = np.zeros(n_samples)
    gy = np.zeros(n_samples)
    gz = np.zeros(n_samples)
    
    # Add Gravity? Usually ay or az is ~9.8. Let's say ay is down (head vertical)
    ay += 9.8
    
    if motion == "static":
        # Just noise
        scale = 0.05
        ax += np.random.normal(0, scale, n_samples)
        ay += np.random.normal(0, scale, n_samples)
        az += np.random.normal(0, scale, n_samples)
        gx += np.random.normal(0, 0.01, n_samples)
        gy += np.random.normal(0, 0.01, n_samples)
        gz += np.random.normal(0, 0.01, n_samples)
        
    elif motion == "walking":
        # Add Steps: ~2Hz Sin wave on AY (vertical) and AZ (forward)
        step_freq = 2.0
        amp = 3.0 # m/s^2 oscillation
        phase = t * 2 * np.pi * step_freq
        
        ay += amp * np.sin(phase)
        az += (amp * 0.5) * np.cos(phase) # Out of phase
        
        # Add head bob noise
        ax += np.random.normal(0, 0.5, n_samples)
        ay += np.random.normal(0, 0.5, n_samples)
        az += np.random.normal(0, 0.5, n_samples)
        
        # Add Gyro sway
        gx += 0.2 * np.sin(phase) # Pitch
        gy += 0.1 * np.cos(phase * 0.5) # Yaw (slower)
        
        gx += np.random.normal(0, 0.05, n_samples)
        gy += np.random.normal(0, 0.05, n_samples)
    
    mock_df = pd.DataFrame({
        "t_ms": (t * 1000).astype(int),
        "ax": ax, "ay": ay, "az": az,
        "gx": gx, "gy": gy, "gz": gz
    })
    
    imu_path = os.path.join(session_dir, "imu.csv")
    mock_df.to_csv(imu_path, index=False)
    print(f"Generated dummy IMU ({motion}) at {imu_path}")
    
    print(f"\n[Success] Mock Session Created: {session_dir}")
    print("Run analysis pipeline with:")
    print(f"python -m analysis.context_encoder --session_dir \"{session_dir}\"")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", required=True)
    parser.add_argument("--output_root", default="./sessions")
    parser.add_argument("--session_name", required=True)
    parser.add_argument("--motion_preset", choices=["static", "walking", "random"], default="static")
    args = parser.parse_args()
    
    create_mock_session(args.video_path, args.output_root, args.session_name, args.motion_preset)
