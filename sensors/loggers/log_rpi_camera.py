import argparse, shutil, subprocess, signal

def run(session_dir: str, width: int, height: int, fps: int, duration_s: float):
    out_path = f"{session_dir}/camera.mp4"
    cam_bin = shutil.which("rpicam-vid") or shutil.which("libcamera-vid")
    if cam_bin is None:
        raise FileNotFoundError("No camera binary found. Install rpicam-apps or libcamera-apps.")
    duration_ms = int(max(0.0, duration_s) * 1000)
    cmd = [
        cam_bin,
        "-t", str(duration_ms),
        "--width", str(width),
        "--height", str(height),
        "--framerate", str(fps),
        "-o", out_path,
    ]
    proc = subprocess.Popen(cmd)
    try:
        proc.wait()
    except KeyboardInterrupt:
        pass
    finally:
        if proc.poll() is None:
            try:
                proc.send_signal(signal.SIGINT)
            except Exception:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session_dir", required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--duration_s", type=float, default=0.0)
    args = ap.parse_args()
    run(args.session_dir, args.width, args.height, args.fps, args.duration_s)

if __name__ == "__main__":
    main()
