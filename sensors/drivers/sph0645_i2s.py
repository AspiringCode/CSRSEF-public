import sounddevice as sd

DEFAULT_SAMPLERATE = 48000
DEFAULT_CHANNELS = 2
DEFAULT_DTYPE = "int32"

def frames_per_chunk(samplerate: int, chunk_ms: int) -> int:
    return max(1, int(samplerate * chunk_ms / 1000))

def pick_input_device(prefer_names=None):
    if prefer_names is None:
        prefer_names = ["voicehat", "google", "snd_rpi"]
    try:
        devices = sd.query_devices()
    except Exception:
        return None
    prefer = []
    fallback = []
    for idx, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) > 0:
            name = dev.get("name", "")
            name_l = name.lower()
            if any(p in name_l for p in prefer_names):
                prefer.append(idx)
            else:
                fallback.append(idx)
    if prefer:
        return prefer[0]
    if fallback:
        return fallback[0]
    return None

def open_stream(device, samplerate: int = DEFAULT_SAMPLERATE, channels: int = DEFAULT_CHANNELS, dtype: str = DEFAULT_DTYPE, blocksize: int = 0) -> sd.InputStream:
    return sd.InputStream(
        device=device,
        samplerate=samplerate,
        channels=channels,
        dtype=dtype,
        blocksize=blocksize,
    )
