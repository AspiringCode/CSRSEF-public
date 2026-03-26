"""
File: io_utils.py
Last edited: 2026-03-26
Description: Implements io utils functionality for the analysis package.
"""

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
        self.decoded_video_path = os.path.join(session_dir, "decoded_video.mp4")
        self.video_candidates = self._find_video_candidates()
        self.video_validation_info: Dict[str, object] = {}
        self.video_path = self.ensure_decodable_video()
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

    def _find_video_candidates(self) -> List[str]:
        preferred_names = [
            "camera.mp4",
            "video.mp4",
            "camera.avi",
            "video.avi",
            "camera.h264",
            "video.h264",
        ]
        candidates: List[str] = []
        seen = set()

        for name in preferred_names:
            path = os.path.join(self.session_dir, name)
            if os.path.exists(path):
                resolved = os.path.abspath(path)
                if resolved not in seen:
                    candidates.append(resolved)
                    seen.add(resolved)

        for pattern in ("*.mp4", "*.avi", "*.h264"):
            for path in sorted(glob.glob(os.path.join(self.session_dir, pattern))):
                resolved = os.path.abspath(path)
                if resolved not in seen:
                    candidates.append(resolved)
                    seen.add(resolved)
        return candidates

    def _parse_frame_rate(self, rate: Optional[str]) -> float:
        if not rate or rate in {"0/0", "N/A"}:
            return 0.0
        try:
            num, den = rate.split("/")
            num_f = float(num)
            den_f = float(den)
            return num_f / den_f if den_f else 0.0
        except Exception:
            try:
                return float(rate)
            except Exception:
                return 0.0

    def _probe_video(self, video_path: str) -> Dict[str, object]:
        info: Dict[str, object] = {
            "path": video_path,
            "ok": False,
            "duration": 0.0,
            "width": 0,
            "height": 0,
            "fps": 0.0,
            "nb_frames": 0,
            "size_bytes": os.path.getsize(video_path) if os.path.exists(video_path) else 0,
            "error": "",
        }
        if not video_path or not os.path.exists(video_path):
            info["error"] = "missing"
            return info
        try:
            probe = ffmpeg.probe(video_path)
            streams = probe.get("streams", [])
            video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
            if not video_stream:
                info["error"] = "no_video_stream"
                return info

            duration = video_stream.get("duration") or probe.get("format", {}).get("duration") or 0.0
            fps = self._parse_frame_rate(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
            nb_frames = video_stream.get("nb_frames") or 0

            info.update({
                "duration": float(duration) if duration else 0.0,
                "width": int(video_stream.get("width") or 0),
                "height": int(video_stream.get("height") or 0),
                "fps": fps,
                "nb_frames": int(nb_frames) if str(nb_frames).isdigit() else 0,
                "ok": True,
            })
            return info
        except ffmpeg.Error as exc:
            stderr = ""
            try:
                stderr = exc.stderr.decode("utf-8", errors="ignore")
            except Exception:
                stderr = str(exc)
            info["error"] = stderr.strip() or "ffprobe_failed"
            return info

    def _cv2_can_read_frame(self, video_path: str, time_s: float = 0.0) -> bool:
        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                return False
            if time_s > 0:
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_s * 1000.0))
            ret, frame = cap.read()
            return bool(ret and frame is not None and frame.size > 0)
        finally:
            cap.release()

    def _is_video_usable(self, video_path: str, probe: Optional[Dict[str, object]] = None) -> bool:
        probe = probe or self._probe_video(video_path)
        if not probe.get("ok"):
            return False
        if probe.get("width", 0) <= 0 or probe.get("height", 0) <= 0:
            return False
        if probe.get("duration", 0.0) <= 0.0:
            return False
        if not self._cv2_can_read_frame(video_path, 0.0):
            return False
        mid_time = min(float(probe.get("duration", 0.0)) * 0.5, max(float(probe.get("duration", 0.0)) - 0.1, 0.0))
        return self._cv2_can_read_frame(video_path, mid_time)

    def _remux_video_to_mp4(self, source_path: str, target_path: str) -> bool:
        try:
            (
                ffmpeg
                .input(source_path)
                .output(target_path, c="copy", an=None, movflags="+faststart")
                .overwrite_output()
                .run(quiet=True)
            )
            if self._is_video_usable(target_path):
                return True
        except ffmpeg.Error:
            pass

        try:
            (
                ffmpeg
                .input(source_path)
                .output(target_path, vcodec="libx264", pix_fmt="yuv420p", an=None, movflags="+faststart")
                .overwrite_output()
                .run(quiet=True)
            )
            return self._is_video_usable(target_path)
        except ffmpeg.Error:
            return False

    def ensure_decodable_video(self) -> Optional[str]:
        container_candidates = [p for p in self.video_candidates if os.path.splitext(p)[1].lower() in {".mp4", ".avi"}]
        raw_h264_candidates = [p for p in self.video_candidates if os.path.splitext(p)[1].lower() == ".h264"]

        for candidate in container_candidates:
            probe = self._probe_video(candidate)
            if self._is_video_usable(candidate, probe):
                self.video_validation_info = {
                    "selected_path": candidate,
                    "selection_mode": "validated_container",
                    "probe": probe,
                }
                return candidate

        if os.path.exists(self.decoded_video_path):
            probe = self._probe_video(self.decoded_video_path)
            if self._is_video_usable(self.decoded_video_path, probe):
                self.video_validation_info = {
                    "selected_path": self.decoded_video_path,
                    "selection_mode": "cached_remux",
                    "probe": probe,
                }
                return self.decoded_video_path

        for candidate in raw_h264_candidates:
            if self._remux_video_to_mp4(candidate, self.decoded_video_path):
                probe = self._probe_video(self.decoded_video_path)
                self.video_validation_info = {
                    "selected_path": self.decoded_video_path,
                    "selection_mode": "remuxed_from_h264",
                    "source_path": candidate,
                    "probe": probe,
                }
                return self.decoded_video_path

        if container_candidates:
            self.video_validation_info = {
                "selected_path": None,
                "selection_mode": "container_candidates_invalid",
                "candidates": container_candidates,
            }
        elif raw_h264_candidates:
            self.video_validation_info = {
                "selected_path": None,
                "selection_mode": "h264_remux_failed",
                "candidates": raw_h264_candidates,
            }
        else:
            self.video_validation_info = {"selected_path": None, "selection_mode": "no_video_found"}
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
        if not self.video_path:
            return 0.0
        probe = self.video_validation_info.get("probe") if isinstance(self.video_validation_info, dict) else None
        if isinstance(probe, dict) and probe.get("duration", 0.0) > 0.0:
            return float(probe["duration"])
        try:
            probe = self._probe_video(self.video_path)
            if probe.get("duration", 0.0) > 0.0:
                return float(probe["duration"])
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                return 0.0
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            duration = frame_count / fps if fps > 0 else 0.0
            cap.release()
            return duration
        except Exception:
            return 0.0

class VideoReader:
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        probe = {}
        try:
            probe = ffmpeg.probe(video_path)
            video_stream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), None)
            if video_stream:
                if self.fps <= 0:
                    rate = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "0/0"
                    num, den = rate.split("/")
                    self.fps = (float(num) / float(den)) if float(den) else 0.0
                if self.frame_count <= 0:
                    nb_frames = video_stream.get("nb_frames") or 0
                    if str(nb_frames).isdigit():
                        self.frame_count = int(nb_frames)
        except Exception:
            probe = {}

        if self.frame_count <= 0:
            self.frame_count = 0
        format_duration = 0.0
        try:
            format_duration = float(probe.get("format", {}).get("duration") or 0.0)
        except Exception:
            format_duration = 0.0
        self.duration = self.frame_count / self.fps if self.fps > 0 and self.frame_count > 0 else format_duration

    def get_frame_at(self, time_s: float) -> Optional[np.ndarray]:
        if not self.video_path or not self.cap.isOpened():
            return None
        if self.duration > 0 and time_s > self.duration:
            return None

        self.cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_s * 1000.0))
        ret, frame = self.cap.read()
        if (not ret or frame is None) and self.fps > 0:
            frame_idx = int(time_s * self.fps)
            if self.frame_count > 0 and frame_idx >= self.frame_count:
                return None
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = self.cap.read()
        if ret:
            # Convert BGR to RGB
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return None

    def close(self):
        if self.cap.isOpened():
            self.cap.release()

