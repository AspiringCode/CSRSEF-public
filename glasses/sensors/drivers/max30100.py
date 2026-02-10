from smbus2 import SMBus
import time

INT_STATUS   = 0x00
INT_ENABLE   = 0x01
FIFO_WR_PTR  = 0x02
OVF_COUNTER  = 0x03
FIFO_RD_PTR  = 0x04
FIFO_DATA    = 0x05
MODE_CONFIG  = 0x06
SPO2_CONFIG  = 0x07
LED_CONFIG   = 0x09

def _w(bus: SMBus, addr: int, reg: int, val: int):
    bus.write_byte_data(addr, reg, val & 0xFF)

def _r(bus: SMBus, addr: int, reg: int) -> int:
    return bus.read_byte_data(addr, reg)

def _rb(bus: SMBus, addr: int, reg: int, n: int):
    return bus.read_i2c_block_data(addr, reg, n)

def init_raw(bus: SMBus, addr: int, led_current: int = 0x0F):
    _w(bus, addr, MODE_CONFIG, 0x40)  # reset
    time.sleep(0.05)
    _ = _r(bus, addr, INT_STATUS)

    # Enable A_FULL + PPG_RDY interrupts (optional, for status)
    _w(bus, addr, INT_ENABLE, 0b11000000)

    # SpO2 mode
    _w(bus, addr, MODE_CONFIG, 0x03)

    # SPO2_CONFIG: high-res enable, 100Hz sample rate, 1600us pulse width
    _w(bus, addr, SPO2_CONFIG, 0b01000000 | (0b011 << 2) | 0b11)

    led = led_current & 0x0F
    _w(bus, addr, LED_CONFIG, (led << 4) | led)

    _w(bus, addr, FIFO_WR_PTR, 0x00)
    _w(bus, addr, OVF_COUNTER, 0x00)
    _w(bus, addr, FIFO_RD_PTR, 0x00)

def _available(bus: SMBus, addr: int) -> int:
    wr = _r(bus, addr, FIFO_WR_PTR)
    rd = _r(bus, addr, FIFO_RD_PTR)
    return (wr - rd) & 0x0F

def read_samples(bus: SMBus, addr: int, max_samples: int = 16):
    n = min(_available(bus, addr), max_samples)
    out = []
    for _ in range(n):
        d = _rb(bus, addr, FIFO_DATA, 4)
        ir = (d[0] << 8) | d[1]
        red = (d[2] << 8) | d[3]
        out.append((red, ir))
    return out
