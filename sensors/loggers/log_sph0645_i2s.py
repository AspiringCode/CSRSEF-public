import argparse, csv, wave
from sensors.drivers import sph0645_i2s
from sensors.loggers._utils import unix_ms

def run(session_dir: str, device, samplerate: int, channels: int, chunk_ms: int):
    wav_path = f"{session_dir}/mic.wav"
    csv_path = f"{session_dir}/mic.csv"
    frames = sph0645_i2s.frames_per_chunk(samplerate, chunk_ms)

    with wave.open(wav_path, "wb") as wf, open(csv_path, "w", newline="", encoding="utf-8") as f:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(samplerate)

        w = csv.writer(f)
        w.writerow(["t_unix_ms","frames","overflowed"])

        with sph0645_i2s.open_stream(device, samplerate, channels, "int16", frames) as stream:
            while True:
                data, overflowed = stream.read(frames)
                wf.writeframes(data.tobytes())
                w.writerow([unix_ms(), len(data), int(overflowed)])
                f.flush()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session_dir", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--samplerate", type=int, default=48000)
    ap.add_argument("--channels", type=int, default=1)
    ap.add_argument("--chunk_ms", type=int, default=20)
    args = ap.parse_args()
    run(args.session_dir, args.device, args.samplerate, args.channels, args.chunk_ms)

if __name__ == "__main__":
    main()
