#!/usr/bin/env python3
import csv, json, os, time
from datetime import datetime
from smbus2 import SMBus
import RPi.GPIO as GPIO

# ---------- USER SETTINGS ----------
I2C_BUS = 1
MPU_ADDR = 0x68
MLX_ADDR = 0x5A
SWITCH_GPIO = 17          # BCM pin
RAW_HZ = 50               # raw logging rate (IMU-friendly)
OUTPUT_ROOT = os.path.expanduser("~/CSRSEF-glasses/data/raw")
SESSION_PREFIX = "wear"

# ---------- MPU6050 ----------
PWR_MGMT_1   = 0x6B
ACCEL_XOUT_H = 0x3B
GYRO_XOUT_H  = 0x43

# ---------- MLX90614 ----------
TA    = 0x06
TOBJ1 = 0x07

def unix_ms() -> int:
    return int(time.time() * 1000)

def to_int16(high, low):
    v = (high << 8) | low
    return v - 65536 if v >= 32768 else v

def swap16(v):
    return ((v & 0xFF) << 8) | ((v >> 8) & 0xFF)

def read_mlx_temp_c(bus, reg):
    data = bus.read_word_data(MLX_ADDR, reg)
    raw = swap16(data)
    temp_k = raw * 0.02
    return temp_k - 273.15

def make_session_dir():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_id = f"{SESSION_PREFIX}_{ts}"
    out_dir = os.path.join(OUTPUT_ROOT, session_id)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def main():
    period = 1.0 / float(RAW_HZ)

    # GPIO init
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(SWITCH_GPIO, GPIO.IN, pull_up_down=GPIO.PUD_UP)  # pressed => 0

    session_dir = make_session_dir()
    raw_path = os.path.join(session_dir, "imu_temp_switch.csv")
    meta_path = os.path.join(session_dir, "session.json")

    meta = {
        "started_at_iso": datetime.now().isoformat(),
        "raw_hz": RAW_HZ,
        "i2c_bus": I2C_BUS,
        "mpu_addr": hex(MPU_ADDR),
        "mlx_addr": hex(MLX_ADDR),
        "switch_gpio": SWITCH_GPIO
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Session folder:", session_dir)
    print("Writing raw CSV:", raw_path)

    with SMBus(I2C_BUS) as bus, open(raw_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "t_unix_ms",
            "switch_pressed",
            "ax_g","ay_g","az_g",
            "gx_dps","gy_dps","gz_dps",
            "temp_ambient_c","temp_object_c"
        ])

        # Wake MPU
        bus.write_byte_data(MPU_ADDR, PWR_MGMT_1, 0x00)
        time.sleep(0.05)

        next_t = time.monotonic()
        print("Logging... Ctrl+C to stop.")
        while True:
            now_m = time.monotonic()
            if now_m < next_t:
                time.sleep(next_t - now_m)
                continue
            next_t += period

            t_ms = unix_ms()
            pressed = 1 if GPIO.input(SWITCH_GPIO) == 0 else 0

            # accel (g)
            a = bus.read_i2c_block_data(MPU_ADDR, ACCEL_XOUT_H, 6)
            ax = to_int16(a[0], a[1]) / 16384.0
            ay = to_int16(a[2], a[3]) / 16384.0
            az = to_int16(a[4], a[5]) / 16384.0

            # gyro (deg/s)
            g = bus.read_i2c_block_data(MPU_ADDR, GYRO_XOUT_H, 6)
            gx = to_int16(g[0], g[1]) / 131.0
            gy = to_int16(g[2], g[3]) / 131.0
            gz = to_int16(g[4], g[5]) / 131.0

            # temps (C)
            amb = read_mlx_temp_c(bus, TA)
            obj = read_mlx_temp_c(bus, TOBJ1)

            w.writerow([t_ms, pressed, ax, ay, az, gx, gy, gz, amb, obj])
            f.flush()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        GPIO.cleanup()
