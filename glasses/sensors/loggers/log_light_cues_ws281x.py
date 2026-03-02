import argparse
import csv
import json
import time
import sys

try:
    from ..drivers import ws281x_light
    from ._utils import unix_ms
except ImportError:
    from sensors.drivers import ws281x_light
    from sensors.loggers._utils import unix_ms


def _parse_schedule(schedule_json: str):
    if not schedule_json:
        return []
    parsed = json.loads(schedule_json)
    out = []
    for idx, item in enumerate(parsed, start=1):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Invalid schedule entry at index {idx - 1}: {item!r}")
        delay_s, modality = item
        delay_s = float(delay_s)
        if delay_s < 0:
            raise ValueError(f"Delay must be non-negative at index {idx - 1}: {delay_s}")
        out.append((delay_s, str(modality)))
    return out


def run(
    session_dir: str,
    led_count: int,
    led_pin: int,
    brightness: int,
    channel: int,
    schedule_json: str,
    on_ms: int,
    r: int,
    g: int,
    b: int,
):
    cue_path = f"{session_dir}/light_cues.csv"
    strip = ws281x_light.build_strip(
        led_count=led_count,
        led_pin=led_pin,
        brightness=brightness,
        channel=channel,
    )
    ws281x_light.clear(strip)
    try:
        schedule = _parse_schedule(schedule_json)
        target_count = len(schedule)
        start_unix = unix_ms()

        print(
            f"Light cues armed: target_count={target_count}",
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

            planned_offset_s = 0.0
            for idx, (delay_s, modality) in enumerate(schedule, start=1):
                time.sleep(delay_s)
                planned_offset_s += float(delay_s)
                planned_unix = start_unix + int(planned_offset_s * 1000)
                fired_unix = unix_ms()
                jitter_ms = fired_unix - planned_unix

                status = "fired"
                if modality == "light":
                    ws281x_light.fill(strip, r, g, b)
                    time.sleep(max(0, on_ms) / 1000.0)
                    ws281x_light.clear(strip)
                else:
                    status = "skipped_modality"
                    print(f"Skipping unsupported cue modality: {modality}", file=sys.stderr)

                w.writerow(
                    [
                        idx,
                        modality,
                        round(planned_offset_s, 3),
                        planned_unix,
                        fired_unix,
                        jitter_ms,
                        int(r),
                        int(g),
                        int(b),
                        int(on_ms),
                        status,
                    ]
                )
                f.flush()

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
    ap.add_argument("--schedule_json", required=True)
    ap.add_argument("--on_ms", type=int, default=1000)
    ap.add_argument("--r", type=int, default=255)
    ap.add_argument("--g", type=int, default=0)
    ap.add_argument("--b", type=int, default=0)
    args = ap.parse_args()
    run(
        session_dir=args.session_dir,
        led_count=args.led_count,
        led_pin=args.led_pin,
        brightness=args.brightness,
        channel=args.channel,
        schedule_json=args.schedule_json,
        on_ms=args.on_ms,
        r=args.r,
        g=args.g,
        b=args.b,
    )


if __name__ == "__main__":
    main()
