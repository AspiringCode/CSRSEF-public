import numpy as np
import scipy.stats
import librosa

def compute_audio_features(audio_chunk: np.ndarray, sr: int) -> dict:
    """Computes RMS, Spectral Entropy, Spectral Flatness."""
    
    # RMS Energy
    rms = np.sqrt(np.mean(audio_chunk**2))
    rms_db = 20 * np.log10(rms + 1e-9)
    
    # Spectral Features
    # N_fft = 512 for short 2s chunks? 2048 default usually ok (128ms)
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
    
    # Simple thresholding
    # In real world, adaptive thresholding is better (e.g. relative to noise floor)
    # But for now, fixed + dynamic floor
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
        
    ax, ay, az = imu_chunk['ax'].values, imu_chunk['ay'].values, imu_chunk['az'].values
    
    # Magnitude
    acc_mag = np.sqrt(ax**2 + ay**2 + az**2)
    acc_mag_var = np.var(acc_mag)
    
    # Gyro magnitude and Jitter
    if 'gx' in imu_chunk.columns:
        gx, gy, gz = imu_chunk['gx'].values, imu_chunk['gy'].values, imu_chunk['gz'].values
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
