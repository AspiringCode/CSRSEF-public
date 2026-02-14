import argparse, csv, time, sys
from smbus2 import SMBus
try:
    from ..drivers import mpu6050
    from ._utils import unix_ms, i2c_lock
except ImportError:
    from sensors.drivers import mpu6050
    from sensors.loggers._utils import unix_ms, i2c_lock

def run(session_dir: str, addr: int, i2c_bus: int, hz: float, retries: int, retry_delay_ms: int):
    path = f"{session_dir}/imu.csv"
    period = 1.0 / hz
    next_t = time.monotonic()

    with SMBus(i2c_bus) as bus, open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_unix_ms","ax_g","ay_g","az_g","gx_dps","gy_dps","gz_dps"])
        last_err = None
        for attempt in range(retries + 1):
            try:
                with i2c_lock():
                    mpu6050.wake(bus, addr)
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

            t = unix_ms()
            ax = ay = az = gx = gy = gz = None
            last_err = None
            for attempt in range(retries + 1):
                try:
                    with i2c_lock():
                        ax, ay, az, gx, gy, gz = mpu6050.read_imu(bus, addr)
                    last_err = None
                    break
                except OSError as e:
                    last_err = e
                    if attempt < retries:
                        time.sleep(retry_delay_ms / 1000.0)
            if last_err is not None:
                print(f"MPU6050 read failed: {last_err}", file=sys.stderr)
                continue
            w.writerow([t, ax, ay, az, gx, gy, gz])
            f.flush()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session_dir", required=True)
    ap.add_argument("--addr", default="0x68")
    ap.add_argument("--i2c_bus", type=int, default=1)
    ap.add_argument("--hz", type=float, default=50.0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--retry_delay_ms", type=int, default=50)
    args = ap.parse_args()
    run(args.session_dir, int(args.addr, 16), args.i2c_bus, args.hz, args.retries, args.retry_delay_ms)

if __name__ == "__main__":
    main()
