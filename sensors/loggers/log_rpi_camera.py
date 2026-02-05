import argparse, shutil, subprocess, signal, sys, os

def _remux_to_mp4(raw_path: str, mp4_path: str, fps: int):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [ffmpeg, "-y", "-framerate", str(fps), "-i", raw_path, "-c", "copy", mp4_path]
        subprocess.run(cmd, check=True)
        return True
    mp4box = shutil.which("MP4Box")
    if mp4box:
        cmd = [mp4box, "-add", raw_path, mp4_path]
        subprocess.run(cmd, check=True)
        return True
    return False

def run(session_dir: str, width: int, height: int, fps: int, duration_s: float):
    raw_path = os.path.join(session_dir, "camera.h264")
    mp4_path = os.path.join(session_dir, "camera.mp4")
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
        "--codec", "h264",
        "--inline",
        "-o", raw_path,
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
        if os.path.exists(raw_path):
            try:
                if _remux_to_mp4(raw_path, mp4_path, fps):
                    return
                print("Warning: ffmpeg/MP4Box not found; leaving raw camera.h264.", file=sys.stderr)
            except Exception as e:
                print(f"Warning: remux failed: {e}", file=sys.stderr)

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
