from smbus2 import SMBus
import time

FIFO_WR_PTR   = 0x04
FIFO_RD_PTR   = 0x06
FIFO_DATA     = 0x07
FIFO_CONFIG   = 0x08
MODE_CONFIG   = 0x09
SPO2_CONFIG   = 0x0A
LED1_PA       = 0x0C  # RED
LED2_PA       = 0x0D  # IR
INTR_STATUS_1 = 0x00
INTR_STATUS_2 = 0x01
OVF_COUNTER   = 0x05

def _w(bus: SMBus, addr: int, reg: int, val: int):
    bus.write_byte_data(addr, reg, val & 0xFF)

def _r(bus: SMBus, addr: int, reg: int) -> int:
    return bus.read_byte_data(addr, reg)

def _rb(bus: SMBus, addr: int, reg: int, n: int):
    return bus.read_i2c_block_data(addr, reg, n)

def init_raw(bus: SMBus, addr: int, led_current: int = 0x7F):
    _w(bus, addr, MODE_CONFIG, 0x40)  # reset
    time.sleep(0.1)
    _ = _r(bus, addr, INTR_STATUS_1)
    _ = _r(bus, addr, INTR_STATUS_2)

    # FIFO avg=4, rollover=1, almost full=15
    _w(bus, addr, FIFO_CONFIG, 0b01000000 | 0b00001111)

    # range=4096nA, sample rate=100Hz, pulse width=411us (18-bit)
    _w(bus, addr, SPO2_CONFIG, (0b01 << 5) | (0b011 << 2) | 0b11)

    _w(bus, addr, LED1_PA, led_current & 0xFF)
    _w(bus, addr, LED2_PA, led_current & 0xFF)

    # Mode SpO2 (RED+IR)
    _w(bus, addr, MODE_CONFIG, 0x03)

    _w(bus, addr, FIFO_WR_PTR, 0x00)
    _w(bus, addr, OVF_COUNTER, 0x00)
    _w(bus, addr, FIFO_RD_PTR, 0x00)

def _available(bus: SMBus, addr: int) -> int:
    wr = _r(bus, addr, FIFO_WR_PTR)
    rd = _r(bus, addr, FIFO_RD_PTR)
    return (wr - rd) & 0x1F

def read_samples(bus: SMBus, addr: int, max_samples: int = 30):
    n = min(_available(bus, addr), max_samples)
    out = []
    for _ in range(n):
        d = _rb(bus, addr, FIFO_DATA, 6)
        red = ((d[0] << 16) | (d[1] << 8) | d[2]) & 0x3FFFF
        ir  = ((d[3] << 16) | (d[4] << 8) | d[5]) & 0x3FFFF
        out.append((red, ir))
    return out
