import argparse, csv, time
from sensors.drivers import ads1115_gsr
from sensors.loggers._utils import unix_ms, i2c_lock

def run(session_dir: str, ads_addr: int, hz: float, channel: int):
    path = f"{session_dir}/gsr.csv"
    period = 1.0 / hz
    next_t = time.monotonic()

    with i2c_lock():
        ch = ads1115_gsr.init_channel(addr=ads_addr, channel_index=channel)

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
            with i2c_lock():
                raw, volts = ads1115_gsr.read(ch)
            w.writerow([t, raw, volts])
            f.flush()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session_dir", required=True)
    ap.add_argument("--ads_addr", default="0x48")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--channel", type=int, default=0)
    args = ap.parse_args()
    run(args.session_dir, int(args.ads_addr, 16), args.hz, args.channel)

if __name__ == "__main__":
    main()
