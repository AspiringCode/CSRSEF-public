from smbus2 import SMBus

TA = 0x06
TOBJ1 = 0x07

def _swap16(v: int) -> int:
    return ((v & 0xFF) << 8) | ((v >> 8) & 0xFF)

def _read_temp_c(bus: SMBus, addr: int, reg: int) -> float:
    data = bus.read_word_data(addr, reg)
    raw = _swap16(data)
    temp_k = raw * 0.02
    return temp_k - 273.15

def read_ambient_object(bus: SMBus, addr: int):
    amb = _read_temp_c(bus, addr, TA)
    obj = _read_temp_c(bus, addr, TOBJ1)
    return amb, obj
