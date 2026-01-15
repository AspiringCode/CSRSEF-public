import sounddevice as sd

def frames_per_chunk(samplerate: int, chunk_ms: int) -> int:
    return max(1, int(samplerate * chunk_ms / 1000))

def open_stream(device, samplerate: int, channels: int, dtype: str, blocksize: int) -> sd.InputStream:
    return sd.InputStream(
        device=device,
        samplerate=samplerate,
        channels=channels,
        dtype=dtype,
        blocksize=blocksize,
    )
