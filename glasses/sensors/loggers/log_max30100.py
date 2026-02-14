import argparse, csv, time, sys
from smbus2 import SMBus
try:
    from ..drivers import max30100
    from ._utils import unix_ms, i2c_lock
except ImportError:
    from sensors.drivers import max30100
    from sensors.loggers._utils import unix_ms, i2c_lock

def run(
    session_dir: str,
    addr: int,
    i2c_bus: int,
    poll_hz: float,
    retries: int,
    retry_delay_ms: int,
    init_delay_ms: int,
    led_current: int,
    write_empty_rows: bool,
    max_empty: int,
):
    path = f"{session_dir}/ppg.csv"
    period = 1.0 / poll_hz
    next_t = time.monotonic()

    with SMBus(i2c_bus) as bus, open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_unix_ms_read","red_raw_16b","ir_raw_16b","empty"])
        last_err = None
        for attempt in range(retries + 1):
            try:
                with i2c_lock():
                    max30100.init_raw(bus, addr, led_current=led_current)
                last_err = None
                break
            except OSError as e:
                last_err = e
                if attempt < retries:
                    time.sleep(retry_delay_ms / 1000.0)
        if last_err is not None:
            raise last_err
        if init_delay_ms > 0:
            time.sleep(init_delay_ms / 1000.0)
        empty_count = 0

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
                        samples = max30100.read_samples(bus, addr, max_samples=16)
                    last_err = None
                    break
                except OSError as e:
                    last_err = e
                    if attempt < retries:
                        time.sleep(retry_delay_ms / 1000.0)
            if last_err is not None:
                print(f"MAX30100 read failed: {last_err}", file=sys.stderr)
                continue

            if not samples:
                empty_count += 1
                if write_empty_rows:
                    w.writerow([t_read, "", "", 1])
                if max_empty > 0 and empty_count >= max_empty:
                    print(f"MAX30100 empty for {empty_count} polls; reinitializing", file=sys.stderr)
                    empty_count = 0
                    last_err = None
                    for attempt in range(retries + 1):
                        try:
                            with i2c_lock():
                                max30100.init_raw(bus, addr, led_current=led_current)
                            last_err = None
                            break
                        except OSError as e:
                            last_err = e
                            if attempt < retries:
                                time.sleep(retry_delay_ms / 1000.0)
                    if last_err is not None:
                        print(f"MAX30100 reinit failed: {last_err}", file=sys.stderr)
                    if init_delay_ms > 0:
                        time.sleep(init_delay_ms / 1000.0)
            else:
                empty_count = 0
                for red, ir in samples:
                    w.writerow([t_read, red, ir, 0])
            f.flush()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session_dir", required=True)
    ap.add_argument("--addr", default="0x57")
    ap.add_argument("--i2c_bus", type=int, default=1)
    ap.add_argument("--poll_hz", type=float, default=25.0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--retry_delay_ms", type=int, default=50)
    ap.add_argument("--init_delay_ms", type=int, default=200)
    ap.add_argument("--led_current", type=lambda v: int(v, 0), default=0x0F)
    ap.add_argument("--no_empty_rows", action="store_true")
    ap.add_argument("--max_empty", type=int, default=200)
    args = ap.parse_args()
    run(
        args.session_dir,
        int(args.addr, 16),
        args.i2c_bus,
        args.poll_hz,
        args.retries,
        args.retry_delay_ms,
        args.init_delay_ms,
        args.led_current,
        not args.no_empty_rows,
        args.max_empty,
    )

if __name__ == "__main__":
    main()
