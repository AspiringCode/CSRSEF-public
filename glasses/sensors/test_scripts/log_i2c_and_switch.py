import csv
import time
from smbus2 import SMBus
import RPi.GPIO as GPIO

# --------- GPIO (switch) ----------
SWITCH_GPIO = 17  # Pin 11
GPIO.setmode(GPIO.BCM)
GPIO.setup(SWITCH_GPIO, GPIO.IN, pull_up_down=GPIO.PUD_UP)  # pressed = 0

# --------- I2C addresses ----------
MPU_ADDR = 0x68
MLX_ADDR = 0x5A
I2C_BUS = 1 

# MPU6050 regs
PWR_MGMT_1 = 0x6B
ACCEL_XOUT_H = 0x3B
GYRO_XOUT_H  = 0x43

# MLX90614 regs
TA = 0x06     # ambient
TOBJ1 = 0x07  # object

def to_int16(high, low):
    v = (high << 8) | low
    return v - 65536 if v >= 32768 else v

def swap16(v):
    return ((v & 0xFF) << 8) | ((v >> 8) & 0xFF)

def read_mlx_temp_c(bus, reg):
    data = bus.read_word_data(MLX_ADDR, reg)
    raw = swap16(data)          # MLX uses little-endian on SMBus word reads
    temp_k = raw * 0.02
    return temp_k - 273.15

def main():
    out_path = f"raw_i2c_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    print("Logging to:", out_path)

    with SMBus(I2C_BUS) as bus, open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "t_unix_ms",
            "switch_pressed",
            "ax_g","ay_g","az_g",
            "gx_dps","gy_dps","gz_dps",
            "temp_ambient_c","temp_object_c"
        ])

        # Wake MPU6050
        bus.write_byte_data(MPU_ADDR, PWR_MGMT_1, 0x00)
        time.sleep(0.05)

        while True:
            t_ms = int(time.time() * 1000)
            pressed = 1 if GPIO.input(SWITCH_GPIO) == 0 else 0

            # Read accel
            a = bus.read_i2c_block_data(MPU_ADDR, ACCEL_XOUT_H, 6)
            ax = to_int16(a[0], a[1]) / 16384.0
            ay = to_int16(a[2], a[3]) / 16384.0
            az = to_int16(a[4], a[5]) / 16384.0

            # Read gyro
            g = bus.read_i2c_block_data(MPU_ADDR, GYRO_XOUT_H, 6)
            gx = to_int16(g[0], g[1]) / 131.0
            gy = to_int16(g[2], g[3]) / 131.0
            gz = to_int16(g[4], g[5]) / 131.0

            # Temps
            amb = read_mlx_temp_c(bus, TA)
            obj = read_mlx_temp_c(bus, TOBJ1)

            w.writerow([t_ms, pressed, ax, ay, az, gx, gy, gz, amb, obj])
            f.flush()

            time.sleep(0.02)  # ~50 Hz raw logging

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        GPIO.cleanup()
