import argparse, csv, time, sys
from smbus2 import SMBus
from sensors.drivers import max3010x
from sensors.loggers._utils import unix_ms, i2c_lock

def run(session_dir: str, addr: int, i2c_bus: int, poll_hz: float, retries: int, retry_delay_ms: int):
    path = f"{session_dir}/ppg.csv"
    period = 1.0 / poll_hz
    next_t = time.monotonic()

    with SMBus(i2c_bus) as bus, open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_unix_ms_read","red_raw_18b","ir_raw_18b"])
        last_err = None
        for attempt in range(retries + 1):
            try:
                with i2c_lock():
                    max3010x.init_raw(bus, addr)
                last_err = None
                break
            except OSError as e:
                last_err = e
                if attempt < retries:
                    time.sleep(retry_delay_ms / 1000.0)
        if last_err is not None:
            raise last_err

        while True:
            now = time.monotonic()
            if now < next_t:
                time.sleep(next_t - now)
                continue
            next_t += period

            t_read = unix_ms()
            samples = []
            last_err = None
            for attempt in range(retries + 1):
                try:
                    with i2c_lock():
                        samples = max3010x.read_samples(bus, addr, max_samples=30)
                    last_err = None
                    break
                except OSError as e:
                    last_err = e
                    if attempt < retries:
                        time.sleep(retry_delay_ms / 1000.0)
            if last_err is not None:
                print(f"MAX3010x read failed: {last_err}", file=sys.stderr)
                continue
            for red, ir in samples:
                w.writerow([t_read, red, ir])
            f.flush()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session_dir", required=True)
    ap.add_argument("--addr", default="0x57")
    ap.add_argument("--i2c_bus", type=int, default=1)
    ap.add_argument("--poll_hz", type=float, default=25.0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--retry_delay_ms", type=int, default=50)
    args = ap.parse_args()
    run(args.session_dir, int(args.addr, 16), args.i2c_bus, args.poll_hz, args.retries, args.retry_delay_ms)

if __name__ == "__main__":
    main()
