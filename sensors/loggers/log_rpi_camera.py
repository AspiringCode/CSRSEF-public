import argparse, subprocess

def run(session_dir: str, width: int, height: int, fps: int):
    out_path = f"{session_dir}/camera.mp4"
    cmd = [
        "libcamera-vid",
        "-t", "0",
        "--width", str(width),
        "--height", str(height),
        "--framerate", str(fps),
        "-o", out_path,
    ]
    subprocess.run(cmd, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session_dir", required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()
    run(args.session_dir, args.width, args.height, args.fps)

if __name__ == "__main__":
    main()
