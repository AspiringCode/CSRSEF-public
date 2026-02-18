import argparse, csv, time, sys, os
try:
    from ..drivers import ads1115_gsr
    from ._utils import unix_ms, i2c_lock
except ImportError:
    from sensors.drivers import ads1115_gsr
    from sensors.loggers._utils import unix_ms, i2c_lock

def run(session_dir: str, ads_addr: int, hz: float, channel: int, retries: int, retry_delay_ms: int):
    os.makedirs(session_dir, exist_ok=True)
    path = f"{session_dir}/gsr.csv"
    period = 1.0 / hz
    next_t = time.monotonic()

    def _init_channel_with_retries():
        last_err_local = None
        for attempt_local in range(retries + 1):
            try:
                with i2c_lock():
                    return ads1115_gsr.init_channel(addr=ads_addr, channel_index=channel)
            except Exception as e:
                last_err_local = e
                if attempt_local < retries:
                    time.sleep(retry_delay_ms / 1000.0)
        raise RuntimeError(f"GSR init failed after retries: {last_err_local}")

    ch = _init_channel_with_retries()

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_unix_ms","adc_raw","volts"])
        while True:
            now = time.monotonic()
            if now < next_t:
                time.sleep(next_t - now)
                continue
            next_t += period

            t = unix_ms()
            raw = volts = None
            last_err = None
            for attempt in range(retries + 1):
                try:
                    with i2c_lock():
                        raw, volts = ads1115_gsr.read(ch)
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    if attempt < retries:
                        time.sleep(retry_delay_ms / 1000.0)
            if last_err is not None:
                print(f"GSR read failed: {last_err}", file=sys.stderr)
                try:
                    ch = _init_channel_with_retries()
                    print("GSR reinitialized after read failure", file=sys.stderr)
                except Exception as e:
                    print(f"GSR reinit failed: {e}", file=sys.stderr)
                continue
            w.writerow([t, raw, volts])
            f.flush()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session_dir", required=True)
    ap.add_argument("--ads_addr", default="0x48")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--retry_delay_ms", type=int, default=50)
    args = ap.parse_args()
    run(args.session_dir, int(args.ads_addr, 16), args.hz, args.channel, args.retries, args.retry_delay_ms)

if __name__ == "__main__":
    main()
