import smbus
import time

BUS_NUMBER = 1
bus = smbus.SMBus(BUS_NUMBER)
MPU_ADDR = 0x68

PWR_MGMT_1 = 0x68
ACCEL_XOUT_H = 0x38
GYRO_XOUT_H = 0x43

def write_reg(register, value):
    bus.write_byte_data(MPU_ADDR, register, value)

def read_word(reg):
    high = bus.read_byte_data(MPU_ADDR, reg)
    low = bus.read_byte_data(MPU_ADDR, reg+1)
    value = (high << 8) + low
    if value >= 0x8000:
        value = -((65535-value)+1)
    return value

def init_mpu():
    write_reg(PWR_MGMT_1, 0)
    
def read_accel():
    ax = read_word(ACCEL_XOUT_H)
    ay = read_word(ACCEL_XOUT_H + 2)
    az = read_word(ACCEL_XOUT_H + 4)
    ax_g = ax/16384.0
    ay_g = ay/16384.0
    az_g = az/16384.0
    return ax_g, ay_g, az_g

def read_gyro():
    gx = read_word(GYRO_XOUT_H) / 131.0
    gy = read_word(GYRO_XOUT_H +2) / 131.0
    gz = read_word(GYRO_XOUT_H + 4) / 131.0
    return gx, gy, gz

def main():
    init_mpu();
    print("MPU-6050 initialized. Reading Data... (Control + C to stop)")
    time.sleep(0.5)
    while True:
        ax, ay, az = read_accel()
        gx, gy, gz = read_gyro()
        print(f"Accel(g) : ax = {ax:.3f}, ay = {ay:.3f}, az = {az:.3f}")
        print(f"Gyro(g) : gx = {gx:.1f}, gy = {gy:.1f}, az = {gz:.1f}")
        time.sleep(0.1)

if __name__ == "__main__":
    main()