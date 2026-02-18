import argparse, csv, time, sys
from smbus2 import SMBus
try:
    from ..drivers import max3010x
    from ._utils import unix_ms, i2c_lock
except ImportError:
    from sensors.drivers import max3010x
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
    auto_led: bool,
    led_min: int,
    led_max: int,
    led_step: int,
    sat_threshold: int,
    sat_polls: int,
    weak_threshold: int,
    weak_polls: int,
):
    path = f"{session_dir}/ppg.csv"
    period = 1.0 / poll_hz
    next_t = time.monotonic()
    current_led = max(0, min(0xFF, led_current))
    led_min = max(0, min(0xFF, led_min))
    led_max = max(0, min(0xFF, led_max))
    if led_min > led_max:
        led_min, led_max = led_max, led_min
    current_led = max(led_min, min(led_max, current_led))

    with SMBus(i2c_bus) as bus, open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_unix_ms_read","red_raw_18b","ir_raw_18b","empty"])

        def _reinit(sensor_led: int) -> bool:
            last_err_local = None
            for attempt_local in range(retries + 1):
                try:
                    with i2c_lock():
                        max3010x.init_raw(bus, addr, led_current=sensor_led)
                    return True
                except OSError as e:
                    last_err_local = e
                    if attempt_local < retries:
                        time.sleep(retry_delay_ms / 1000.0)
            print(f"MAX3010x init/reinit failed: {last_err_local}", file=sys.stderr)
            return False

        if not _reinit(current_led):
            raise RuntimeError("MAX3010x init failed after retries")
        if init_delay_ms > 0:
            time.sleep(init_delay_ms / 1000.0)
        empty_count = 0
        sat_count = 0
        weak_count = 0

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
            if not samples:
                empty_count += 1
                if write_empty_rows:
                    w.writerow([t_read, "", "", 1])
                if max_empty > 0 and empty_count >= max_empty:
                    print(f"MAX3010x empty for {empty_count} polls; reinitializing", file=sys.stderr)
                    empty_count = 0
                    _reinit(current_led)
                    if init_delay_ms > 0:
                        time.sleep(init_delay_ms / 1000.0)
            else:
                empty_count = 0
                max_sample = max(max(red, ir) for red, ir in samples)
                if auto_led:
                    if max_sample >= sat_threshold:
                        sat_count += 1
                        weak_count = 0
                    elif max_sample <= weak_threshold:
                        weak_count += 1
                        sat_count = 0
                    else:
                        sat_count = 0
                        weak_count = 0

                    if sat_count >= sat_polls and current_led > led_min:
                        old_led = current_led
                        current_led = max(led_min, current_led - led_step)
                        sat_count = 0
                        weak_count = 0
                        print(
                            f"MAX3010x auto_led: saturation detected, lowering LED 0x{old_led:02X} -> 0x{current_led:02X}",
                            file=sys.stderr,
                        )
                        _reinit(current_led)
                        if init_delay_ms > 0:
                            time.sleep(init_delay_ms / 1000.0)
                    elif weak_count >= weak_polls and current_led < led_max:
                        old_led = current_led
                        current_led = min(led_max, current_led + led_step)
                        sat_count = 0
                        weak_count = 0
                        print(
                            f"MAX3010x auto_led: weak signal detected, raising LED 0x{old_led:02X} -> 0x{current_led:02X}",
                            file=sys.stderr,
                        )
                        _reinit(current_led)
                        if init_delay_ms > 0:
                            time.sleep(init_delay_ms / 1000.0)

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
    ap.add_argument("--led_current", type=lambda v: int(v, 0), default=0x7F)
    ap.add_argument("--disable_auto_led", action="store_true")
    ap.add_argument("--led_min", type=lambda v: int(v, 0), default=0x10)
    ap.add_argument("--led_max", type=lambda v: int(v, 0), default=0x7F)
    ap.add_argument("--led_step", type=lambda v: int(v, 0), default=0x08)
    ap.add_argument("--sat_threshold", type=int, default=260000)
    ap.add_argument("--sat_polls", type=int, default=4)
    ap.add_argument("--weak_threshold", type=int, default=60000)
    ap.add_argument("--weak_polls", type=int, default=8)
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
        not args.disable_auto_led,
        args.led_min,
        args.led_max,
        args.led_step,
        args.sat_threshold,
        args.sat_polls,
        args.weak_threshold,
        args.weak_polls,
    )

if __name__ == "__main__":
    main()
