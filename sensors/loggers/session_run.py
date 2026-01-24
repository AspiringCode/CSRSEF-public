import argparse, os, sys, subprocess, signal, time, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensors.loggers._utils import new_session_dir, write_session_json, logs_root

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enable_mic", action="store_true")
    ap.add_argument("--disable_mic", action="store_true")
    ap.add_argument("--mic_device", default=None)
    ap.add_argument("--mic_samplerate", type=int, default=48000)
    ap.add_argument("--mic_channels", type=int, default=1)
    ap.add_argument("--mic_chunk_ms", type=int, default=20)
    ap.add_argument("--enable_camera", action="store_true")
    ap.add_argument("--disable_camera", action="store_true")
    ap.add_argument("--cam_width", type=int, default=1280)
    ap.add_argument("--cam_height", type=int, default=720)
    ap.add_argument("--cam_fps", type=int, default=30)
    args = ap.parse_args()

    session_dir = new_session_dir(prefix="wear")
    os.makedirs(logs_root(), exist_ok=True)

    log_path = os.path.join(logs_root(), os.path.basename(session_dir) + ".log")
    log_f = open(log_path, "w", encoding="utf-8")

    meta = {
        "session_dir": session_dir,
        "log_path": log_path,
        "note": "Raw CSVs live in data/raw/sessions/<session>/",
    }
    write_session_json(session_dir, meta)

    print("SESSION DIR:", session_dir)
    print("RUNTIME LOG:", log_path)
    print("Ctrl+C to stop.")

    py = sys.executable
    procs = []

    # Adjust addresses if your i2cdetect differs (mpu may be 0x69)
    procs.append(subprocess.Popen(
        [py, "-m", "sensors.loggers.log_mpu6050", "--session_dir", session_dir, "--addr", "0x68", "--hz", "50"],
        stdout=log_f, stderr=log_f, cwd=str(ROOT)
    ))
    procs.append(subprocess.Popen(
        [py, "-m", "sensors.loggers.log_mlx90614", "--session_dir", session_dir, "--addr", "0x5A", "--hz", "10"],
        stdout=log_f, stderr=log_f, cwd=str(ROOT)
    ))
    procs.append(subprocess.Popen(
        [py, "-m", "sensors.loggers.log_max3010x", "--session_dir", session_dir, "--addr", "0x57", "--poll_hz", "25"],
        stdout=log_f, stderr=log_f, cwd=str(ROOT)
    ))
    procs.append(subprocess.Popen(
        [py, "-m", "sensors.loggers.log_gsr_ads1115", "--session_dir", session_dir, "--ads_addr", "0x48", "--hz", "10", "--channel", "0"],
        stdout=log_f, stderr=log_f, cwd=str(ROOT)
    ))
    use_mic = args.enable_mic or not args.disable_mic
    use_camera = args.enable_camera or not args.disable_camera

    if use_mic:
        mic_cmd = [
            py, "-m", "sensors.loggers.log_sph0645_i2s",
            "--session_dir", session_dir,
            "--samplerate", str(args.mic_samplerate),
            "--channels", str(args.mic_channels),
            "--chunk_ms", str(args.mic_chunk_ms),
        ]
        if args.mic_device is not None:
            mic_cmd += ["--device", args.mic_device]
        procs.append(subprocess.Popen(
            mic_cmd,
            stdout=log_f, stderr=log_f, cwd=str(ROOT)
        ))
    if use_camera:
        cam_bin = shutil.which("libcamera-vid")
        if cam_bin is None:
            raise FileNotFoundError("libcamera-vid not found in PATH. Install libcamera-apps or disable camera with --disable_camera.")
        cam_cmd = [
            cam_bin,
            "-t", "0",
            "--width", str(args.cam_width),
            "--height", str(args.cam_height),
            "--framerate", str(args.cam_fps),
            "-o", os.path.join(session_dir, "camera.mp4"),
        ]
        procs.append(subprocess.Popen(
            cam_cmd,
            stdout=log_f, stderr=log_f, cwd=str(ROOT)
        ))

    try:
        while True:
            for p in procs:
                if p.poll() is not None:
                    raise RuntimeError(f"Logger exited early with code {p.returncode}")
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            try: p.terminate()
            except: pass
        for p in procs:
            try: p.wait(timeout=2)
            except: 
                try: p.kill()
                except: pass
        log_f.close()
        print("\nStopped.")
        print("Session:", session_dir)

if __name__ == "__main__":
    main()
