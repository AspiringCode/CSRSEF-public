import argparse, os, sys, subprocess, signal, time
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from ._utils import (
        new_session_dir,
        write_session_json,
        logs_root,
        validate_runtime_root,
    )
except ImportError:
    from sensors.loggers._utils import (
        new_session_dir,
        write_session_json,
        logs_root,
        validate_runtime_root,
    )

LOGGER_MODULES = {
    "mpu6050": "sensors.loggers.log_mpu6050",
    "mlx90614": "sensors.loggers.log_mlx90614",
    "max3010x": "sensors.loggers.log_max3010x",
    "gsr_ads1115": "sensors.loggers.log_gsr_ads1115",
    "mic": "sensors.loggers.log_sph0645_i2s",
    "camera": "sensors.loggers.log_rpi_camera",
}

def _spawn_module(py: str, module_name: str, module_args: List[str], log_f):
    return subprocess.Popen(
        [py, "-m", module_name, *module_args],
        stdout=log_f,
        stderr=log_f,
        cwd=str(ROOT),
    )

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
    ap.add_argument("--cam_duration_s", type=float, default=0.0)
    args = ap.parse_args()

    try:
        validate_runtime_root(require_cwd=True)
    except RuntimeError as e:
        raise SystemExit(str(e))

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
    procs.append(
        _spawn_module(
            py,
            LOGGER_MODULES["mpu6050"],
            ["--session_dir", session_dir, "--addr", "0x68", "--hz", "50"],
            log_f,
        )
    )
    procs.append(
        _spawn_module(
            py,
            LOGGER_MODULES["mlx90614"],
            ["--session_dir", session_dir, "--addr", "0x5A", "--hz", "10"],
            log_f,
        )
    )
    procs.append(
        _spawn_module(
            py,
            LOGGER_MODULES["max3010x"],
            ["--session_dir", session_dir, "--addr", "0x57", "--poll_hz", "25"],
            log_f,
        )
    )
    procs.append(
        _spawn_module(
            py,
            LOGGER_MODULES["gsr_ads1115"],
            ["--session_dir", session_dir, "--ads_addr", "0x48", "--hz", "10", "--channel", "0"],
            log_f,
        )
    )
    use_mic = args.enable_mic or not args.disable_mic
    use_camera = args.enable_camera or not args.disable_camera

    if use_mic:
        mic_cmd = [
            "--session_dir", session_dir,
            "--samplerate", str(args.mic_samplerate),
            "--channels", str(args.mic_channels),
            "--chunk_ms", str(args.mic_chunk_ms),
        ]
        if args.mic_device is not None:
            mic_cmd += ["--device", args.mic_device]
        procs.append(_spawn_module(py, LOGGER_MODULES["mic"], mic_cmd, log_f))
    if use_camera:
        procs.append(
            _spawn_module(
                py,
                LOGGER_MODULES["camera"],
                [
                    "--session_dir", session_dir,
                    "--width", str(args.cam_width),
                    "--height", str(args.cam_height),
                    "--fps", str(args.cam_fps),
                    "--duration_s", str(args.cam_duration_s),
                ],
                log_f,
            )
        )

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
            try: p.send_signal(signal.SIGINT)
            except: 
                try: p.terminate()
                except: pass
        for p in procs:
            try: p.wait(timeout=5)
            except: 
                try: p.kill()
                except: pass
        log_f.close()
        print("\nStopped.")
        print("Session:", session_dir)

if __name__ == "__main__":
    main()
