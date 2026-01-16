import board, busio
import adafruit_ads1x15.ads1115 as ADS
from adafruit_ads1x15.analog_in import AnalogIn
from adafruit_ads1x15.ads1x15 import P0, P1, P2, P3

def init_channel(addr: int = 0x48, channel_index: int = 0):
    i2c = busio.I2C(board.SCL, board.SDA)
    ads = ADS.ADS1115(i2c, address=addr)
    ch = [P0, P1, P2, P3][channel_index]
    return AnalogIn(ads, ch)

def read(ch: AnalogIn):
    return int(ch.value), float(ch.voltage)
