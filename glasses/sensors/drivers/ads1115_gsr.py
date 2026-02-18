import board, busio
import adafruit_ads1x15.ads1115 as ADS
from adafruit_ads1x15.analog_in import AnalogIn

def init_channel(addr: int = 0x48, channel_index: int = 0):
    if channel_index < 0 or channel_index > 3:
        raise ValueError(f"ADS1115 channel_index must be 0..3, got {channel_index}")
    i2c = busio.I2C(board.SCL, board.SDA)
    ads = ADS.ADS1115(i2c, address=addr)
    # Different adafruit versions expose P0..P3 in different places.
    p0 = getattr(ADS, "P0", None)
    p1 = getattr(ADS, "P1", None)
    p2 = getattr(ADS, "P2", None)
    p3 = getattr(ADS, "P3", None)
    if None in (p0, p1, p2, p3):
        try:
            from adafruit_ads1x15 import ads1x15 as ADS_BASE
            p0 = p0 if p0 is not None else ADS_BASE.P0
            p1 = p1 if p1 is not None else ADS_BASE.P1
            p2 = p2 if p2 is not None else ADS_BASE.P2
            p3 = p3 if p3 is not None else ADS_BASE.P3
        except Exception:
            # Final fallback for older/newer variants where integer pin IDs are accepted.
            p0, p1, p2, p3 = 0, 1, 2, 3
    ch = [p0, p1, p2, p3][channel_index]
    return AnalogIn(ads, ch)

def read(ch: AnalogIn):
    return int(ch.value), float(ch.voltage)
