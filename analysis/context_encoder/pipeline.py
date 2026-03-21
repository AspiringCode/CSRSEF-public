"""
pipeline.py.
Last edited: 2026-03-11
Brief overview: Core pipeline for multimodal context feature extraction.
Summary: This file defines the ContextPipeline, which orchestrates the loading, synchronized temporal slicing, 
and inference of video, audio, IMU, and physiological data to produce aggregated environmental labels and 10-second
 and 30-second semantic embeddings for predicting cognitive scores while retaining a 60-second compatibility export.
"""
import os
import json
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
from scipy.stats import entropy as scipy_entropy # For entropy calc

# Import local modules
from .config import DEFAULT_CONFIG, ContextConfig
from .io_utils import IOHandler, VideoReader
from .features import compute_audio_features, compute_vad_frac, compute_imu_features, compute_quality_flags
from .models import VisionModel, AudioModel
import sys
# Add analysis root to path to find research_tables
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from research_tables import build_b4_c2_tables
import librosa

class ContextPipeline:
    def __init__(self, output_dir: str, config: ContextConfig = DEFAULT_CONFIG, device="cpu"):
        self.output_dir = output_dir
        self.config = config
        self.device = device
        
        # Load Models
        self.vision_model = VisionModel(self.config.clip_model_name, device=self.device)
        # Removed because microphone features don't work too well.
        # self.audio_model = AudioModel(self.config.clap_model_name, device=self.device)
        self.audio_model = None
        
        # Random projection matrix for a compact vision-only embedding summary (fixed seed).
        np.random.seed(self.config.seed)
        self.proj_matrix = np.random.randn(512, 256) / np.sqrt(256)

    def process_session(self, session_dir: str):
        print(f"Processing session: {session_dir}")
        io = IOHandler(session_dir)
        if not io.video_path:
            print(f"WARNING: No decodable video found. Validation info: {io.video_validation_info}")
        
        # Removed because microphone features don't work too well.
        # audio_path = io.ensure_audio()
        # if not audio_path:
        #     print("WARNING: No audio found or extraction failed.")

        # Removed because microphone features don't work too well.
        # y, sr = librosa.load(audio_path, sr=self.config.sample_rate) if audio_path else (np.zeros(0), self.config.sample_rate)
        sr = self.config.sample_rate
        y = np.zeros(0, dtype=np.float32)
        duration_s = io.get_video_duration()
        
        print("Loading IMU...")
        imu_df = io.load_imu()
        
        print("Loading Physio & Eye...")
        physio_df = io.load_physio()
        eye_df = io.load_eye()
        
        video_reader = VideoReader(io.video_path) if io.video_path else None
        
        # 3. Subwindow Loop (Phase 1.1: 10s windows)
        sub_results = []
        debug_dir = os.path.join(self.session_output_dir(session_dir), "debug")
        os.makedirs(debug_dir, exist_ok=True)
        
        # Configure subwindowing
        win_len = self.config.subwindow_len_s
        hop_len = self.config.subwindow_len_s # Non-overlapping
        num_windows = int(duration_s // hop_len)
        
        print(f"Running inference on {num_windows} subwindows ({win_len}s each)...")
        for i in tqdm(range(num_windows)):
            t_start = i * hop_len
            t_end = t_start + win_len
            
            # Removed because microphone features don't work too well.
            # audio_start_sample = int(t_start * sr)
            # audio_end_sample = int(t_end * sr)
            # audio_chunk = y[audio_start_sample:audio_end_sample] if len(y) > 0 else np.zeros(int(win_len * sr))
            # audio_feats = compute_audio_features(audio_chunk, sr)
            # speech_frac = compute_vad_frac(audio_chunk, sr, energy_thresh=self.config.vad_energy_threshold)
            # rms_db = audio_feats['rms_db']
            # if rms_db < self.config.noise_thresholds_db[0]:
            #     noise_bucket = "quiet"
            # elif rms_db < self.config.noise_thresholds_db[1]:
            #     noise_bucket = "moderate"
            # else:
            #     noise_bucket = "loud"
            # aud_pred = self.audio_model.predict(audio_chunk, sr)
            audio_chunk = None
            audio_feats = {"rms_db": 0.0, "spectral_flatness": 0.0, "spectral_entropy": 0.0}
            speech_frac = 0.0
            rms_db = 0.0
            noise_bucket = "quiet"
            aud_pred = {"p_indoor_aud": 0.5, "embedding": np.zeros(512), "confidence": 0.0}
            
            # --- Vision Processing ---
            # Sample middle frame
            frame = video_reader.get_frame_at(t_start + win_len / 2) if video_reader else None
            
            if frame is not None:
                vis_pred = self.vision_model.predict(frame)
            else:
                vis_pred = {"p_indoor": 0.5, "embedding": np.zeros(512), "confidence": 0.0}

            # --- IMU Processing ---
            if not imu_df.empty:
                mask = (imu_df['t_unix_ms'] >= imu_df['t_unix_ms'].iloc[0] + t_start * 1000) & (imu_df['t_unix_ms'] < imu_df['t_unix_ms'].iloc[0] + t_end * 1000)
                imu_chunk = imu_df[mask]
                imu_feats = compute_imu_features(imu_chunk)
            else:
                imu_feats = {"acc_mag_var": 0.0, "gyro_mag_var": 0.0, "head_jitter": 0.0, "locomotion_conf": 0.0}
            
            # --- Physio & Eye Processing ---
            physio_feats = {}
            if not physio_df.empty:
                # Assuming cols: t_unix_ms, hr, gsr, temp...
                mask_p = (physio_df['t_unix_ms'] >= physio_df['t_unix_ms'].iloc[0] + t_start * 1000) & (physio_df['t_unix_ms'] < physio_df['t_unix_ms'].iloc[0] + t_end * 1000)
                p_chunk = physio_df[mask_p]
                if not p_chunk.empty:
                    physio_feats['hr_mean'] = p_chunk['hr_bpm'].mean() if 'hr_bpm' in p_chunk else 0.0
                    physio_feats['gsr_mean'] = p_chunk['gsr_kohm'].mean() if 'gsr_kohm' in p_chunk else 0.0
                    physio_feats['temp_mean'] = p_chunk['temp_c'].mean() if 'temp_c' in p_chunk else 0.0
            
            eye_feats = {}
            if not eye_df.empty:
                # Assuming cols: t_unix_ms, blink_rate...
                mask_e = (eye_df['t_unix_ms'] >= eye_df['t_unix_ms'].iloc[0] + t_start * 1000) & (eye_df['t_unix_ms'] < eye_df['t_unix_ms'].iloc[0] + t_end * 1000)
                e_chunk = eye_df[mask_e]
                if not e_chunk.empty:
                     eye_feats['blink_rate'] = e_chunk['blink_rate'].mean() if 'blink_rate' in e_chunk else 0.0
                
            # --- Quality Gating ---
            q_flags = compute_quality_flags(
                # Removed because microphone features don't work too well.
                # audio_chunk=audio_chunk,
                audio_chunk=None,
                frame=frame,
                imu_chunk=imu_chunk if not imu_df.empty else None,
                physio_chunk=None,
                context_entropy=0.0,
            )

            # Removed because microphone features don't work too well.
            # spectral_flat = audio_feats.get('spectral_flatness', 0.5)
            # if speech_frac > 0.35 and spectral_flat < 0.3:
            #     social_label = "with_others"
            # elif speech_frac < 0.05:
            #     social_label = "alone"
            # else:
            #     social_label = "unknown"
            social_label = "unknown"

            # Activity Bucket & Locomotion
            acc_var = imu_feats['acc_mag_var']
            loco_conf = imu_feats.get('locomotion_conf', 0.0)
            
            loco_label = "no"
            if loco_conf > self.config.locomotion_thresh:
                loco_label = "yes"
            
            if acc_var < self.config.imu_activity_thresholds[0] and loco_label == "no":
                act_bucket = "still"
            elif acc_var < self.config.imu_activity_thresholds[1] and loco_label == "no":
                act_bucket = "light"
            elif loco_label == "yes":
                act_bucket = "active" # Force active if walking
            else:
                act_bucket = "active"

            # --- Fusion ---
            p_indoor_vis = vis_pred['p_indoor']
            vis_conf = vis_pred['confidence']

            # Removed because microphone features don't work too well.
            # p_indoor_aud = aud_pred['p_indoor_aud']
            # aud_conf = aud_pred['confidence']
            # tau = self.config.confidence_tau
            # if vis_conf < tau and aud_conf > tau:
            #     p_indoor = p_indoor_aud
            # elif aud_conf < tau and vis_conf > tau:
            #     p_indoor = p_indoor_vis
            # elif vis_conf < tau and aud_conf < tau:
            #     p_indoor = 0.5 * (p_indoor_vis + p_indoor_aud)
            # else:
            #     alpha = self.config.fusion_alpha
            #     p_indoor = alpha * p_indoor_vis + (1 - alpha) * p_indoor_aud
            p_indoor = p_indoor_vis

            env_label = "indoor" if p_indoor >= 0.5 else "outdoor"
            overall_conf = vis_conf
            if overall_conf < 0.45 or abs(p_indoor - 0.5) < 0.1:
                env_label = "unknown"

            # --- Embedding Construction ---
            vis_emb = vis_pred['embedding']
            if vis_emb.shape[0] != 512: vis_emb = np.resize(vis_emb, 512)
            # Removed because microphone features don't work too well.
            # The compact embedding summary is now derived from CLIP/vision only.
            e_ctx = vis_emb @ self.proj_matrix
            
            # Store Subwindow Result
            row = {
                "t_start_ms": t_start * 1000,
                "t_end_ms": t_end * 1000,
                "env_label": env_label,
                "env_p_indoor": p_indoor,
                "env_conf": overall_conf,
                # Removed because microphone features don't work too well.
                # These audio-derived placeholders are kept only for schema compatibility.
                "speech_frac": speech_frac,
                "noise_bucket": noise_bucket,
                "noise_rms_db": rms_db,
                "activity_bucket": act_bucket,
                "act_var": acc_var,
                "locomotion_label": loco_label,
                "locomotion_conf": loco_conf,
                "head_jitter_deg_s": float(imu_feats.get("head_jitter", 0.0)),
                "gait_stability_var": float(imu_feats.get("acc_mag_var", 0.0)), # Using var as proxy
                "hr_mean": float(physio_feats.get("hr_mean", 0.0)),
                "gsr_mean": float(physio_feats.get("gsr_mean", 0.0)),
                "temp_mean": float(physio_feats.get("temp_mean", 0.0)),
                "blink_rate": float(eye_feats.get("blink_rate", 0.0)),
                # Removed because microphone features don't work too well.
                "spectral_flatness": float(audio_feats.get("spectral_flatness", 0.0)),
                "spectral_entropy": float(audio_feats.get("spectral_entropy", 0.0)),
                "social_label": social_label,
                "quality_audio_clipped": q_flags["audio_clipped"],
                "quality_camera_blocked": q_flags["camera_blocked"],
                "quality_imu_dropout": q_flags["imu_dropout"],
                "quality_physio_artifact": q_flags["physio_artifact"],
                "e_ctx": list(e_ctx),
                "vision_embedding_summary": list(e_ctx),
            }
            sub_results.append(row)
            
            # --- Debug Snapshots (Every 60s align) ---
            # Save if this subwindow *starts* a minute (approx)
            if i % int(60.0 / hop_len) == 0:
                minute_idx = int(t_start // 60)
                if frame is not None:
                     thumb = Image.fromarray(frame)
                     thumb.thumbnail((320, 320))
                     thumb.save(os.path.join(debug_dir, f"frame_{int(t_start*1000)}.jpg"))
                
                stats = {
                    "minute": minute_idx,
                    "t_ms": t_start * 1000,
                    "env": env_label,
                    "speech": speech_frac,
                    "activity": act_bucket
                }
                with open(os.path.join(debug_dir, f"stats_{int(t_start*1000)}.json"), 'w') as f:
                    json.dump(stats, f)

        # 4. Aggregate to session context windows
        df_sub = pd.DataFrame(sub_results)
        if not df_sub.empty:
            # Handle embedding column serialization
            df_sub['e_ctx_str'] = df_sub['e_ctx'].apply(lambda x: json.dumps(x))
            
            # Output Clean Subwindow CSV
            out_sub_path = os.path.join(self.session_output_dir(session_dir), "context_10s.csv")
            # Drop the raw list col for CSV
            df_sub.drop(columns=['e_ctx'], inplace=False).to_csv(out_sub_path, index=False)
            print(f"Saved {out_sub_path}")
            
            # Save as context_2s.csv for compatibility (valid schema)
            compat_cols = {
                "env_p_indoor": "p_indoor",
                "speech_frac": "p_speech", 
                "e_ctx_str": "e_ctx"
            }
            df_compat = df_sub.rename(columns=compat_cols)
            out_2s_path = os.path.join(self.session_output_dir(session_dir), "context_2s.csv")
            # Ensure required columns exist
            df_compat.to_csv(out_2s_path, index=False)
            print(f"Saved {out_2s_path} (Backward Compat)")

            # Canonical passive input for the GRU plus 60s compatibility output.
            self.aggregate_context_robust(
                df_sub=df_sub,
                session_dir=session_dir,
                window_s=float(self.config.agg_len_s),
                out_name="context_30s.csv",
                index_col="window_idx",
            )
            self.aggregate_context_robust(
                df_sub=df_sub,
                session_dir=session_dir,
                window_s=float(self.config.compat_agg_len_s),
                out_name="context_60s.csv",
                index_col="minute_idx",
            )
        else:
            print("No subwindows processed.")

        # 6. Build research tables
        table_out_dir = self.session_output_dir(session_dir)
        try:
            b4_path, c2_path = build_b4_c2_tables(
                session_dir=session_dir,
                context_dir=table_out_dir,
                output_dir=table_out_dir,
                window_s=int(self.config.compat_agg_len_s),
                gsr_ref_ohms=None,
            )
            print(f"Saved {b4_path}")
            print(f"Saved {c2_path}")
        except Exception as e:
            print(f"Table Build Error: {e}")

        # 7. Event-Locked Feature Extraction
        try:
            from analysis.event_detector import process_cues
            # Load raw sensor files for event analysis
            ppg_path = os.path.join(session_dir, "ppg.csv")
            gsr_path = os.path.join(session_dir, "gsr.csv")
            ppg_raw = pd.read_csv(ppg_path) if os.path.exists(ppg_path) else None
            gsr_raw = pd.read_csv(gsr_path) if os.path.exists(gsr_path) else None

            evt_path = process_cues(
                session_dir=session_dir,
                output_dir=table_out_dir,
                ppg_df=ppg_raw,
                gsr_df=gsr_raw,
                imu_df=imu_df if not imu_df.empty else None,
            )
            if evt_path:
                print(f"Saved {evt_path}")
        except Exception as e:
            print(f"Event Detection Error: {e}")

        if video_reader: video_reader.close()

    def session_output_dir(self, session_dir):
        if self.output_dir:
            sess_name = os.path.basename(os.path.normpath(session_dir))
            path = os.path.join(self.output_dir, sess_name)
        else:
            path = session_dir
        os.makedirs(path, exist_ok=True)
        return path

    def aggregate_context_robust(self, df_sub, session_dir, window_s: float, out_name: str, index_col: str):
        aggregate_context_from_subwindows(df_sub, self.session_output_dir(session_dir), window_s, out_name, index_col)


def aggregate_context_from_subwindows(df_sub, output_dir: str, window_s: float, out_name: str, index_col: str):
        os.makedirs(output_dir, exist_ok=True)
        df_agg = df_sub.copy()
        df_agg[index_col] = (df_agg['t_start_ms'] / 1000 / window_s).astype(int)

        rows = []
        for window_idx, group in df_agg.groupby(index_col):
            # 1. Mode Labels + Confidence
            # Environment
            env_counts = group['env_label'].value_counts(normalize=True)
            env_mode = env_counts.idxmax()
            env_conf = env_counts.max()
            env_entropy = scipy_entropy(env_counts.values)
            
            # Removed because microphone features don't work too well.
            # Noise counts are kept as neutral placeholders for schema compatibility.
            if 'noise_bucket' in group.columns:
                noise_counts = group['noise_bucket'].value_counts(normalize=True)
            else:
                noise_counts = pd.Series({'quiet': 1.0})
            noise_mode = noise_counts.idxmax()
            
            # Activity
            act_counts = group['activity_bucket'].value_counts(normalize=True)
            act_mode = act_counts.idxmax()
            act_entropy = scipy_entropy(act_counts.values)
            
            # Locomotion
            loco_counts = group['locomotion_label'].value_counts(normalize=True)
            loco_mode = loco_counts.idxmax()

            # Social (Gap 2)
            # Removed because microphone features don't work too well.
            # Social inference is not treated as meaningful in the current vision-only path.
            social_counts = group['social_label'].value_counts(normalize=True) if 'social_label' in group.columns else pd.Series({'unknown': 1.0})
            social_mode = social_counts.idxmax()
            social_conf = social_counts.max()
            
            # 2. Continuous Averages
            mean_p_indoor = group['env_p_indoor'].mean()
            # Removed because microphone features don't work too well.
            mean_speech_frac = group['speech_frac'].mean() if 'speech_frac' in group.columns else 0.0
            mean_acc_var = group['act_var'].mean()
            
            # Physio Averages
            mean_hr = group['hr_mean'].mean()
            mean_gsr = group['gsr_mean'].mean()
            mean_blink = group['blink_rate'].mean()
            
            # 3. Embedding Summary
            # Parse from string if needed
            if 'e_ctx' in group.columns:
                # it's a list column in memory
                embs = np.stack(group['e_ctx'].values)
            else:
                # Fallback if using compat df
                embs = np.stack(group['e_ctx_str'].apply(json.loads).values)
            mean_emb = np.mean(embs, axis=0)
            
            window_start_ms = int(window_idx * window_s * 1000)
            window_end_ms = int((window_idx + 1) * window_s * 1000)

            row = {
                index_col: int(window_idx),
                "window_start_ms": window_start_ms,
                "window_end_ms": window_end_ms,
                
                # Uncertainty / Phase 1.1 Fields
                "env_mode": env_mode,
                "env_conf": env_conf,
                "env_entropy": env_entropy,
                "act_entropy": act_entropy,
                "locomotion_mode": loco_mode,
                "social_mode": social_mode,
                "social_conf": social_conf,
                
                # Averages
                "mean_p_indoor": mean_p_indoor,
                # Removed because microphone features don't work too well.
                "mean_p_speech": mean_speech_frac, # Maps to 'mean_p_speech'
                "mean_acc_var": mean_acc_var,
                "mean_hr": mean_hr,
                "mean_gsr": mean_gsr,
                "mean_blink_rate": mean_blink,
                
                # Distributions (Needed for legacy tag reconstruction)
                # Removed because microphone features don't work too well.
                "noise_quiet_pct": noise_counts.get("quiet", 0),
                "noise_mod_pct": noise_counts.get("moderate", 0),
                "noise_loud_pct": noise_counts.get("loud", 0),
                "act_still_pct": act_counts.get("still", 0),
                "act_light_pct": act_counts.get("light", 0),
                "act_active_pct": act_counts.get("active", 0),
                
                # Transitions
                # Removed because microphone features don't work too well.
                "noise_transitions": (group['noise_bucket'] != group['noise_bucket'].shift()).sum() - 1,
                "activity_transitions": (group['activity_bucket'] != group['activity_bucket'].shift()).sum() - 1,
                
                "embedding_summary": json.dumps(list(mean_emb)),
                "vision_embedding_summary": json.dumps(list(mean_emb)),
            }
            rows.append(row)

        df_out = pd.DataFrame(rows).sort_values(index_col).reset_index(drop=True)
        out_path = os.path.join(output_dir, out_name)
        df_out.to_csv(out_path, index=False)
        print(f"Saved {out_path} ({int(window_s)}s Agg)")
