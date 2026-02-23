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
    "light_cues": "sensors.loggers.log_light_cues_ws281x",
}

def _spawn_module(
    py: str,
    logger_name: str,
    module_name: str,
    module_args: List[str],
    log_f,
):
    cmd = [py, "-m", module_name, *module_args]
    print(f"[start] {logger_name}: {' '.join(cmd)}", file=log_f, flush=True)
    p = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=log_f,
        cwd=str(ROOT),
    )
    print(f"[pid] {logger_name}: {p.pid}", file=log_f, flush=True)
    return {"name": logger_name, "module": module_name, "cmd": cmd, "proc": p}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enable_mlx90614", action="store_true")
    ap.add_argument("--disable_mlx90614", action="store_true")
    ap.add_argument("--enable_gsr", action="store_true")
    ap.add_argument("--disable_gsr", action="store_true")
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
    ap.add_argument("--enable_light_cues", action="store_true")
    ap.add_argument("--disable_light_cues", action="store_true")
    ap.add_argument("--light_led_count", type=int, default=30)
    ap.add_argument("--light_led_pin", type=int, default=10)
    ap.add_argument("--light_brightness", type=int, default=80)
    ap.add_argument("--light_channel", type=int, default=0)
    ap.add_argument("--light_cue_min", type=int, default=6)
    ap.add_argument("--light_cue_max", type=int, default=10)
    ap.add_argument("--light_min_interval_s", type=float, default=30.0)
    ap.add_argument("--light_max_interval_s", type=float, default=120.0)
    ap.add_argument("--light_on_ms", type=int, default=1000)
    ap.add_argument("--light_r", type=int, default=255)
    ap.add_argument("--light_g", type=int, default=0)
    ap.add_argument("--light_b", type=int, default=0)
    ap.add_argument("--light_seed", type=int, default=-1)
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
            "mpu6050",
            LOGGER_MODULES["mpu6050"],
            ["--session_dir", session_dir, "--addr", "0x68", "--hz", "50"],
            log_f,
        )
    )
    use_mlx90614 = args.enable_mlx90614 or not args.disable_mlx90614
    if use_mlx90614:
        procs.append(
            _spawn_module(
                py,
                "mlx90614",
                LOGGER_MODULES["mlx90614"],
                ["--session_dir", session_dir, "--addr", "0x5A", "--hz", "10"],
                log_f,
            )
        )
    procs.append(
        _spawn_module(
            py,
            "max3010x",
            LOGGER_MODULES["max3010x"],
            ["--session_dir", session_dir, "--addr", "0x57", "--poll_hz", "25"],
            log_f,
        )
    )
    use_gsr = args.enable_gsr or not args.disable_gsr
    if use_gsr:
        procs.append(
            _spawn_module(
                py,
                "gsr_ads1115",
                LOGGER_MODULES["gsr_ads1115"],
                ["--session_dir", session_dir, "--ads_addr", "0x48", "--hz", "10", "--channel", "0"],
                log_f,
            )
        )
    use_mic = args.enable_mic or not args.disable_mic
    use_camera = args.enable_camera or not args.disable_camera
    use_light_cues = args.enable_light_cues or not args.disable_light_cues

    if use_mic:
        mic_cmd = [
            "--session_dir", session_dir,
            "--samplerate", str(args.mic_samplerate),
            "--channels", str(args.mic_channels),
            "--chunk_ms", str(args.mic_chunk_ms),
        ]
        if args.mic_device is not None:
            mic_cmd += ["--device", args.mic_device]
        procs.append(_spawn_module(py, "mic", LOGGER_MODULES["mic"], mic_cmd, log_f))
    if use_camera:
        procs.append(
            _spawn_module(
                py,
                "camera",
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
    if use_light_cues:
        procs.append(
            _spawn_module(
                py,
                "light_cues",
                LOGGER_MODULES["light_cues"],
                [
                    "--session_dir", session_dir,
                    "--led_count", str(args.light_led_count),
                    "--led_pin", str(args.light_led_pin),
                    "--brightness", str(args.light_brightness),
                    "--channel", str(args.light_channel),
                    "--cue_min", str(args.light_cue_min),
                    "--cue_max", str(args.light_cue_max),
                    "--min_interval_s", str(args.light_min_interval_s),
                    "--max_interval_s", str(args.light_max_interval_s),
                    "--on_ms", str(args.light_on_ms),
                    "--r", str(args.light_r),
                    "--g", str(args.light_g),
                    "--b", str(args.light_b),
                    "--seed", str(args.light_seed),
                ],
                log_f,
            )
        )

    early_error = None
    try:
        while True:
            for entry in procs:
                p = entry["proc"]
                rc = p.poll()
                if rc is not None:
                    raise RuntimeError(
                        "Logger exited early: "
                        f"name={entry['name']} module={entry['module']} pid={p.pid} rc={rc}. "
                        f"See runtime log: {log_path}"
                    )
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    except RuntimeError as e:
        early_error = e
        raise
    finally:
        for entry in procs:
            p = entry["proc"]
            try: p.send_signal(signal.SIGINT)
            except: 
                try: p.terminate()
                except: pass
        for entry in procs:
            p = entry["proc"]
            try: p.wait(timeout=5)
            except: 
                try: p.kill()
                except: pass
        log_f.close()
        if early_error is None:
            print("\nStopped.")
        else:
            print("\nAborted due to logger failure.")
        print("Session:", session_dir)

if __name__ == "__main__":
    main()
