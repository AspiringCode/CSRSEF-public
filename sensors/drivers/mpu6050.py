from smbus2 import SMBus
import time

PWR_MGMT_1     = 0x6B
ACCEL_XOUT_H   = 0x3B
GYRO_XOUT_H    = 0x43

ACCEL_SCALE = 16384.0  # ±2g
GYRO_SCALE  = 131.0    # ±250 dps

def _int16(h, l):
    v = (h << 8) | l
    return v - 65536 if v >= 32768 else v

def wake(bus: SMBus, addr: int):
    bus.write_byte_data(addr, PWR_MGMT_1, 0x00)
    time.sleep(0.05)

def read_imu(bus: SMBus, addr: int):
    a = bus.read_i2c_block_data(addr, ACCEL_XOUT_H, 6)
    ax = _int16(a[0], a[1]) / ACCEL_SCALE
    ay = _int16(a[2], a[3]) / ACCEL_SCALE
    az = _int16(a[4], a[5]) / ACCEL_SCALE

    g = bus.read_i2c_block_data(addr, GYRO_XOUT_H, 6)
    gx = _int16(g[0], g[1]) / GYRO_SCALE
    gy = _int16(g[2], g[3]) / GYRO_SCALE
    gz = _int16(g[4], g[5]) / GYRO_SCALE
    return ax, ay, az, gx, gy, gz
