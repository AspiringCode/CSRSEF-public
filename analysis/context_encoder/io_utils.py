import os
import subprocess
import glob
import numpy as np
import pandas as pd
import librosa
import cv2
import ffmpeg
from typing import Optional, Tuple, List, Dict

class IOHandler:
    def __init__(self, session_dir: str):
        self.session_dir = session_dir
        self.video_path = self._find_file("video.mp4", ["*.mp4", "*.avi", "*.h264"])
        self.audio_path = self._find_file("audio.wav", ["*.wav"])
        self.imu_path = self._find_file("imu.csv", ["*imu*.csv"])
        self.physio_path = self._find_file("physio.csv", ["*physio*.csv", "max30102.csv"])
        self.eye_path = self._find_file("eye.csv", ["*eye*.csv", "blink.csv"])
        
        # Output paths
        self.extracted_audio_path = os.path.join(session_dir, "extracted_audio.wav")

    def _find_file(self, default_name: str, patterns: List[str]) -> Optional[str]:
        # Try exact match first
        exact_path = os.path.join(self.session_dir, default_name)
        if os.path.exists(exact_path):
            return exact_path
            
        # Try patterns
        for pattern in patterns:
            matches = glob.glob(os.path.join(self.session_dir, pattern))
            if matches:
                 return matches[0] # Return first match
        return None

    def ensure_audio(self) -> Optional[str]:
        """Ensures audio file exists. Extracts from video if needed."""
        if self.audio_path and os.path.exists(self.audio_path):
            return self.audio_path
            
        if self.video_path and os.path.exists(self.video_path):
            print(f"Extracting audio from {self.video_path}...")
            try:
                (
                    ffmpeg
                    .input(self.video_path)
                    .output(self.extracted_audio_path, ac=1, ar=16000, map_channel="0.0.0")
                    .overwrite_output()
                    .run(quiet=True)
                )
                self.audio_path = self.extracted_audio_path
                return self.audio_path
            except ffmpeg.Error as e:
                print(f"FFmpeg extraction failed: {e}")
                return None
        return None

    def load_imu(self) -> pd.DataFrame:
        if not self.imu_path:
            return pd.DataFrame() # Return empty if no IMU
            
        try:
            df = pd.read_csv(self.imu_path)
            # Ensure columns exist, flexible naming? 
            # Assuming user spec: t_ms, ax, ay, az, gx, gy, gz
            # Standardize names if possible
            column_map = {
                'time': 't_ms', 'timestamp': 't_ms',
                'acc_x': 'ax', 'accxl_x': 'ax',
                'acc_y': 'ay', 'accxl_y': 'ay',
                'acc_z': 'az', 'accxl_z': 'az',
                'gyro_x': 'gx', 
                'gyro_y': 'gy', 
                'gyro_z': 'gz'
            }
            df.rename(columns=column_map, inplace=True)
            return df
        except Exception as e:
            print(f"Error loading IMU: {e}")
            return pd.DataFrame()

    def load_physio(self) -> pd.DataFrame:
        """Loads HR, SpO2, GSR, Temp data."""
        if not self.physio_path:
            return pd.DataFrame()
        try:
            df = pd.read_csv(self.physio_path)
            # Normalize column names if possible, but keep flexible
            return df
        except Exception as e:
            print(f"Error loading Physio: {e}")
            return pd.DataFrame()

    def load_eye(self) -> pd.DataFrame:
        """Loads Eye tracking data (Blink Rate)."""
        if not self.eye_path:
            return pd.DataFrame()
        try:
            df = pd.read_csv(self.eye_path)
            return df
        except Exception as e:
            print(f"Error loading Eye data: {e}")
            return pd.DataFrame()

    def get_video_duration(self) -> float:
        if not self.video_path: return 0.0
        try:
             cap = cv2.VideoCapture(self.video_path)
             if not cap.isOpened(): return 0.0
             fps = cap.get(cv2.CAP_PROP_FPS)
             frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
             duration = frame_count / fps if fps > 0 else 0.0
             cap.release()
             return duration
        except:
            return 0.0

class VideoReader:
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # h264 files may return negative frame count
        if self.frame_count <= 0:
            self.frame_count = 0
        self.duration = self.frame_count / self.fps if self.fps > 0 and self.frame_count > 0 else 0

    def get_frame_at(self, time_s: float) -> Optional[np.ndarray]:
        if not self.video_path or not self.cap.isOpened(): return None
        
        frame_idx = int(time_s * self.fps)
        if frame_idx >= self.frame_count: return None
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        if ret:
            # Convert BGR to RGB
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return None

    def close(self):
        if self.cap.isOpened():
            self.cap.release()
