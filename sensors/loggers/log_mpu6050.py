import argparse, csv, time
from smbus2 import SMBus
from sensors.drivers import mpu6050
from sensors.loggers._utils import unix_ms, i2c_lock

def run(session_dir: str, addr: int, i2c_bus: int, hz: float):
    path = f"{session_dir}/imu.csv"
    period = 1.0 / hz
    next_t = time.monotonic()

    with SMBus(i2c_bus) as bus, open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_unix_ms","ax_g","ay_g","az_g","gx_dps","gy_dps","gz_dps"])
        with i2c_lock():
            mpu6050.wake(bus, addr)

        while True:
            now = time.monotonic()
            if now < next_t:
                time.sleep(next_t - now)
                continue
            next_t += period

            t = unix_ms()
            with i2c_lock():
                ax, ay, az, gx, gy, gz = mpu6050.read_imu(bus, addr)
            w.writerow([t, ax, ay, az, gx, gy, gz])
            f.flush()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session_dir", required=True)
    ap.add_argument("--addr", default="0x68")
    ap.add_argument("--i2c_bus", type=int, default=1)
    ap.add_argument("--hz", type=float, default=50.0)
    args = ap.parse_args()
    run(args.session_dir, int(args.addr, 16), args.i2c_bus, args.hz)

if __name__ == "__main__":
    main()
