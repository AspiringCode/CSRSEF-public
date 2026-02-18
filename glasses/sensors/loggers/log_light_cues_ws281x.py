import argparse
import csv
import random
import time
import sys

try:
    from ..drivers import ws281x_light
    from ._utils import unix_ms
except ImportError:
    from sensors.drivers import ws281x_light
    from sensors.loggers._utils import unix_ms


def _build_schedule(
    min_cues: int,
    max_cues: int,
    min_interval_s: float,
    max_interval_s: float,
):
    if min_cues < 1:
        min_cues = 1
    if max_cues < min_cues:
        max_cues = min_cues
    if min_interval_s < 0:
        min_interval_s = 0.0
    if max_interval_s < min_interval_s:
        max_interval_s = min_interval_s

    target_count = random.randint(min_cues, max_cues)
    offsets = []
    t = 0.0
    for _ in range(target_count):
        t += random.uniform(min_interval_s, max_interval_s)
        offsets.append(t)
    return target_count, offsets


def run(
    session_dir: str,
    led_count: int,
    led_pin: int,
    brightness: int,
    channel: int,
    cue_min: int,
    cue_max: int,
    min_interval_s: float,
    max_interval_s: float,
    on_ms: int,
    r: int,
    g: int,
    b: int,
    seed: int,
):
    if seed >= 0:
        random.seed(seed)

    cue_path = f"{session_dir}/light_cues.csv"
    strip = ws281x_light.build_strip(
        led_count=led_count,
        led_pin=led_pin,
        brightness=brightness,
        channel=channel,
    )
    ws281x_light.clear(strip)
    try:
        target_count, offsets = _build_schedule(
            cue_min, cue_max, min_interval_s, max_interval_s
        )
        start_mono = time.monotonic()
        start_unix = unix_ms()

        print(
            f"Light cues armed: target_count={target_count}, intervals=[{min_interval_s},{max_interval_s}]s",
            file=sys.stderr,
        )

        with open(cue_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "event_id",
                    "modality",
                    "planned_offset_s",
                    "planned_t_unix_ms",
                    "fired_t_unix_ms",
                    "jitter_ms",
                    "r",
                    "g",
                    "b",
                    "on_ms",
                    "status",
                ]
            )

            idx = 0
            while idx < target_count:
                now = time.monotonic()
                planned_offset_s = offsets[idx]
                due_mono = start_mono + planned_offset_s
                wait_s = due_mono - now
                if wait_s > 0:
                    time.sleep(min(wait_s, 0.05))
                    continue

                planned_unix = start_unix + int(planned_offset_s * 1000)
                fired_unix = unix_ms()
                jitter_ms = fired_unix - planned_unix

                ws281x_light.fill(strip, r, g, b)
                time.sleep(max(0, on_ms) / 1000.0)
                ws281x_light.clear(strip)

                w.writerow(
                    [
                        idx + 1,
                        "light",
                        round(planned_offset_s, 3),
                        planned_unix,
                        fired_unix,
                        jitter_ms,
                        int(r),
                        int(g),
                        int(b),
                        int(on_ms),
                        "fired",
                    ]
                )
                f.flush()
                idx += 1

            # Keep process alive so session runner does not abort after cue completion.
            while True:
                time.sleep(1.0)
    finally:
        ws281x_light.clear(strip)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session_dir", required=True)
    ap.add_argument("--led_count", type=int, default=30)
    ap.add_argument("--led_pin", type=int, default=10)
    ap.add_argument("--brightness", type=int, default=80)
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--cue_min", type=int, default=6)
    ap.add_argument("--cue_max", type=int, default=10)
    ap.add_argument("--min_interval_s", type=float, default=30.0)
    ap.add_argument("--max_interval_s", type=float, default=120.0)
    ap.add_argument("--on_ms", type=int, default=1000)
    ap.add_argument("--r", type=int, default=255)
    ap.add_argument("--g", type=int, default=0)
    ap.add_argument("--b", type=int, default=0)
    ap.add_argument("--seed", type=int, default=-1)
    args = ap.parse_args()
    run(
        session_dir=args.session_dir,
        led_count=args.led_count,
        led_pin=args.led_pin,
        brightness=args.brightness,
        channel=args.channel,
        cue_min=args.cue_min,
        cue_max=args.cue_max,
        min_interval_s=args.min_interval_s,
        max_interval_s=args.max_interval_s,
        on_ms=args.on_ms,
        r=args.r,
        g=args.g,
        b=args.b,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
