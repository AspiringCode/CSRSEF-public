from rpi_ws281x import PixelStrip, Color


def build_strip(
    led_count: int,
    led_pin: int,
    freq_hz: int = 800000,
    dma: int = 10,
    invert: bool = False,
    brightness: int = 80,
    channel: int = 0,
) -> PixelStrip:
    strip = PixelStrip(led_count, led_pin, freq_hz, dma, invert, brightness, channel)
    strip.begin()
    return strip


def fill(strip: PixelStrip, r: int, g: int, b: int):
    color = Color(int(r) & 0xFF, int(g) & 0xFF, int(b) & 0xFF)
    for i in range(strip.numPixels()):
        strip.setPixelColor(i, color)
    strip.show()


def clear(strip: PixelStrip):
    fill(strip, 0, 0, 0)

