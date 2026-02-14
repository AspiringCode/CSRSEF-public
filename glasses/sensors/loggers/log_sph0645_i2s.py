import argparse, csv, wave, sys
import numpy as np
try:
    from ..drivers import sph0645_i2s
    from ._utils import unix_ms
except ImportError:
    from sensors.drivers import sph0645_i2s
    from sensors.loggers._utils import unix_ms

def _resolve_device(device, prefer_device_names):
    if device is None:
        return sph0645_i2s.pick_input_device(prefer_names=prefer_device_names)
    if isinstance(device, str) and device.isdigit():
        return int(device)
    return device

def run(
    session_dir: str,
    device,
    samplerate: int,
    channels: int,
    chunk_ms: int,
    shift_bits: int,
    prefer_device_names,
):
    wav_path = f"{session_dir}/mic.wav"
    csv_path = f"{session_dir}/mic.csv"
    samplerate = sph0645_i2s.DEFAULT_SAMPLERATE
    in_channels = sph0645_i2s.DEFAULT_CHANNELS
    frames = sph0645_i2s.frames_per_chunk(samplerate, chunk_ms)
    device = _resolve_device(device, prefer_device_names)
    print(f"MIC device: {device}", file=sys.stderr)

    with wave.open(wav_path, "wb") as wf, open(csv_path, "w", newline="", encoding="utf-8") as f:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(samplerate)

        w = csv.writer(f)
        w.writerow(["t_unix_ms","frames","overflowed","rms","peak"])

        with sph0645_i2s.open_stream(device, samplerate, in_channels, "int32", frames) as stream:
            while True:
                data, overflowed = stream.read(frames)
                if data.size:
                    if data.ndim == 2 and data.shape[1] >= 1:
                        left = data[:, 0]
                    else:
                        left = data
                    left_i16 = (left.astype(np.int32) >> shift_bits).astype(np.int16)
                    rms = float(np.sqrt(np.mean(left_i16.astype(np.float32) ** 2)))
                    peak = int(np.max(np.abs(left_i16)))
                else:
                    left_i16 = data.astype(np.int16)
                    rms = 0.0
                    peak = 0
                wf.writeframes(left_i16.tobytes())
                w.writerow([unix_ms(), len(left_i16), int(overflowed), rms, peak])
                f.flush()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session_dir", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--samplerate", type=int, default=48000)
    ap.add_argument("--channels", type=int, default=2)
    ap.add_argument("--chunk_ms", type=int, default=20)
    ap.add_argument("--shift_bits", type=int, default=16)
    ap.add_argument("--prefer_device_names", default="voicehat,google,snd_rpi")
    args = ap.parse_args()
    prefer_device_names = [s.strip().lower() for s in args.prefer_device_names.split(",") if s.strip()]
    run(args.session_dir, args.device, args.samplerate, args.channels, args.chunk_ms, args.shift_bits, prefer_device_names)

if __name__ == "__main__":
    main()
