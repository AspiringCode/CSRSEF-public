"""
features.py. Last edited: 2026-02-28, Brief overview: Utility functions for computing signal features from raw sensor data.
Summary: This file extracts low-level features—such as audio rms, vocal activity, IMU variances, and clipping quality metrics—from 10-second data subwindows to help the context encoder classify the user's current environment and activity state.
"""
import numpy as np
import scipy.stats
import librosa


def compute_quality_flags(
    audio_chunk: np.ndarray = None,
    frame: np.ndarray = None,
    imu_chunk=None,
    physio_chunk=None,
    context_entropy: float = 0.0,
) -> dict:
    """
    Quality Gating.
    Returns boolean flags for each quality issue detected.
    Windows with flags should be excluded from baseline estimation
    and should reduce model confidence.
    """
    flags = {
        "audio_clipped": False,
        "camera_blocked": False,
        "imu_dropout": False,
        "low_confidence": False,
        "physio_artifact": False,
    }

    # Audio: >5% of samples at max amplitude (clipping)
    if audio_chunk is not None and len(audio_chunk) > 0:
        max_abs = np.max(np.abs(audio_chunk))
        if max_abs > 0:
            clip_frac = np.mean(np.abs(audio_chunk) > 0.99 * max_abs)
            flags["audio_clipped"] = clip_frac > 0.05

    # Camera: mean pixel < 10 (blocked/covered lens) or > 245 (whiteout)
    if frame is not None:
        mean_pix = np.mean(frame)
        flags["camera_blocked"] = mean_pix < 10.0 or mean_pix > 245.0

    # IMU: check for timestamp gaps > 500ms (dropout)
    if imu_chunk is not None and hasattr(imu_chunk, 'empty') and not imu_chunk.empty:
        if 't_ms' in imu_chunk.columns and len(imu_chunk) > 1:
            diffs = np.diff(imu_chunk['t_ms'].values)
            flags["imu_dropout"] = bool(np.any(diffs > 500))

    # Context entropy too high -> uncertain classification
    flags["low_confidence"] = context_entropy > 1.0

    # Physio: HR spike > 40bpm in 2s (likely motion artifact, not real)
    if physio_chunk is not None and hasattr(physio_chunk, 'empty') and not physio_chunk.empty:
        if 'hr_bpm' in physio_chunk.columns and len(physio_chunk) > 2:
            hr = physio_chunk['hr_bpm'].dropna().values
            if len(hr) > 2:
                hr_diffs = np.abs(np.diff(hr))
                flags["physio_artifact"] = bool(np.any(hr_diffs > 40))

    return flags

def compute_audio_features(audio_chunk: np.ndarray, sr: int) -> dict:
    """Computes RMS, Spectral Entropy, Spectral Flatness."""
    
    # RMS Energy
    rms = np.sqrt(np.mean(audio_chunk**2))
    rms_db = 20 * np.log10(rms + 1e-9)
    
    # Spectral Features
    S = np.abs(librosa.stft(audio_chunk, n_fft=2048, hop_length=512))
    
    # Spectral Flatness
    flatness = np.mean(librosa.feature.spectral_flatness(S=S))
    
    # Spectral Entropy (approximate from power spectrum)
    power_spec = np.mean(S**2, axis=1)
    power_spec_norm = power_spec / (np.sum(power_spec) + 1e-9)
    entropy = scipy.stats.entropy(power_spec_norm)
    
    return {
        "rms_db": rms_db,
        "spectral_flatness": flatness,
        "spectral_entropy": entropy
    }

def compute_vad_frac(audio_chunk: np.ndarray, sr: int, energy_thresh: float = 0.02) -> float:
    """
    Computes fraction of frames that are likely speech.
    Uses simple Energy + Zero Crossing Rate heuristic for offline efficiency.
    """
    frame_len = int(sr * 0.03) # 30ms
    hop = int(sr * 0.01) # 10ms
    
    # Energy
    rms_frames = librosa.feature.rms(y=audio_chunk, frame_length=frame_len, hop_length=hop)[0]
    
    # Simple thresholding relative to noise floor
    noise_floor = np.percentile(rms_frames, 10) if len(rms_frames) > 0 else 0
    adaptive_thresh = max(energy_thresh, noise_floor * 2)
    
    speech_frames = np.sum(rms_frames > adaptive_thresh)
    total_frames = len(rms_frames)
    
    return float(speech_frames / total_frames) if total_frames > 0 else 0.0

def compute_imu_features(imu_chunk: object) -> dict:
    """
    imu_chunk: DataFrame with ax, ay, az, gx, gy, gz.
    Returns magnitude variance, gyro jitter, and locomotion confidence.
    """
    if imu_chunk.empty:
        return {"acc_mag_var": 0.0, "gyro_mag_var": 0.0, "head_jitter": 0.0, "locomotion_conf": 0.0}
        
    ax, ay, az = imu_chunk['ax_g'].values, imu_chunk['ay_g'].values, imu_chunk['az_g'].values
    
    # Magnitude
    acc_mag = np.sqrt(ax**2 + ay**2 + az**2)
    acc_mag_var = np.var(acc_mag)
    
    # Gyro magnitude and Jitter
    if 'gx_dps' in imu_chunk.columns:
        gx, gy, gz = imu_chunk['gx_dps'].values, imu_chunk['gy_dps'].values, imu_chunk['gz_dps'].values
        gyro_mag = np.sqrt(gx**2 + gy**2 + gz**2)
        gyro_mag_var = np.var(gyro_mag)
        head_jitter = np.sqrt(np.mean(gyro_mag**2))
    else:
        gyro_mag_var = 0.0
        head_jitter = 0.0
        
    # Locomotion / Step Detection (Periodicity in 0.8 - 3.0 Hz)
    # Simple FFT peak detection on Accel Magnitude
    locomotion_conf = 0.0
    if len(acc_mag) > 50: # Need enough samples
        # Remove DC
        acc_mag_ac = acc_mag - np.mean(acc_mag)
        # Power Spectrum
        fft_freqs = np.fft.rfftfreq(len(acc_mag_ac), d=1/50.0) # Assume ~50Hz
        fft_power = np.abs(np.fft.rfft(acc_mag_ac))**2
        
        # Band mask
        band_mask = (fft_freqs >= 0.8) & (fft_freqs <= 3.0)
        if np.sum(band_mask) > 0:
            peak_power = np.max(fft_power[band_mask])
            total_power = np.sum(fft_power) + 1e-9
            # Ratio of power in step band vs total
            locomotion_conf = peak_power / total_power
            # Boost if variance suggests movement
            if acc_mag_var < 0.01: locomotion_conf = 0.0

    return {
        "acc_mag_var": acc_mag_var,
        "gyro_mag_var": gyro_mag_var,
        "head_jitter": head_jitter,
        "locomotion_conf": locomotion_conf
    }
