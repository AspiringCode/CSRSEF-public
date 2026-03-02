import math
import random
from typing import List, Optional, Sequence, Tuple

Cue = Tuple[float, str]


def _scaled_hourly_count_range(
    session_duration_s: float,
    min_per_hour: float,
    max_per_hour: float,
) -> Tuple[int, int]:
    duration_s = max(0.0, float(session_duration_s))
    hours = duration_s / 3600.0
    min_count = int(math.floor(hours * min_per_hour))
    max_count = int(math.ceil(hours * max_per_hour))
    if duration_s > 0 and max_count == 0:
        max_count = 1
    if min_count > max_count:
        min_count = max_count
    return min_count, max_count


def _make_delays_within_duration(
    rng: random.Random,
    cue_count: int,
    min_interval_s: float,
    max_interval_s: float,
    session_duration_s: float,
) -> Sequence[float]:
    if cue_count <= 0:
        return []

    duration_s = max(0.0, session_duration_s)
    min_interval_s = max(0.0, min_interval_s)
    max_interval_s = max(min_interval_s, max_interval_s)

    # Try direct uniform samples first.
    for _ in range(500):
        delays = [rng.uniform(min_interval_s, max_interval_s) for _ in range(cue_count)]
        if sum(delays) <= duration_s:
            return delays

    # Fallback: greedily clamp remaining time so all cues fit.
    delays = []
    elapsed = 0.0
    remaining = cue_count
    for _ in range(cue_count):
        remaining -= 1
        min_remaining = remaining * min_interval_s
        max_this = min(max_interval_s, max(0.0, duration_s - elapsed - min_remaining))
        this_delay = min_interval_s if max_this <= min_interval_s else rng.uniform(min_interval_s, max_this)
        delays.append(this_delay)
        elapsed += this_delay
    return delays


def build_schedule(
    session_duration_s: float,
    seed: Optional[int],
    min_interval_s: float = 300.0,
    max_interval_s: float = 600.0,
    min_per_hour: float = 6.0,
    max_per_hour: float = 8.0,
    modality: str = "light",
) -> List[Cue]:
    rng = random.Random(seed)

    min_count, max_count = _scaled_hourly_count_range(
        session_duration_s=session_duration_s,
        min_per_hour=min_per_hour,
        max_per_hour=max_per_hour,
    )
    if max_count <= 0:
        return []

    target = rng.randint(min_count, max_count)
    delays = _make_delays_within_duration(
        rng=rng,
        cue_count=target,
        min_interval_s=min_interval_s,
        max_interval_s=max_interval_s,
        session_duration_s=max(0.0, session_duration_s),
    )
    return [(float(d), modality) for d in delays]
