import argparse, csv, time
from smbus2 import SMBus
from sensors.drivers import max3010x
from sensors.loggers._utils import unix_ms, i2c_lock

def run(session_dir: str, addr: int, i2c_bus: int, poll_hz: float):
    path = f"{session_dir}/ppg.csv"
    period = 1.0 / poll_hz
    next_t = time.monotonic()

    with SMBus(i2c_bus) as bus, open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_unix_ms_read","red_raw_18b","ir_raw_18b"])
        with i2c_lock():
            max3010x.init_raw(bus, addr)

        while True:
            now = time.monotonic()
            if now < next_t:
                time.sleep(next_t - now)
                continue
            next_t += period

            t_read = unix_ms()
            with i2c_lock():
                samples = max3010x.read_samples(bus, addr, max_samples=30)
            for red, ir in samples:
                w.writerow([t_read, red, ir])
            f.flush()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session_dir", required=True)
    ap.add_argument("--addr", default="0x57")
    ap.add_argument("--i2c_bus", type=int, default=1)
    ap.add_argument("--poll_hz", type=float, default=25.0)
    args = ap.parse_args()
    run(args.session_dir, int(args.addr, 16), args.i2c_bus, args.poll_hz)

if __name__ == "__main__":
    main()
