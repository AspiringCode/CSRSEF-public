import board, busio
import adafruit_ads1x15.ads1115 as ADS
from adafruit_ads1x15.analog_in import AnalogIn

def init_channel(addr: int = 0x48, channel_index: int = 0):
    i2c = busio.I2C(board.SCL, board.SDA)
    ads = ADS.ADS1115(i2c, address=addr)
    p0 = getattr(ADS, "P0", 0)
    p1 = getattr(ADS, "P1", 1)
    p2 = getattr(ADS, "P2", 2)
    p3 = getattr(ADS, "P3", 3)
    ch = [p0, p1, p2, p3][channel_index]
    return AnalogIn(ads, ch)

def read(ch: AnalogIn):
    return int(ch.value), float(ch.voltage)
