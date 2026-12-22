"""Game-independent positive feedback and credit for recently delivered actions."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Praise:
    at_ms: int
    value: float
    # Optional repeatable achievement and lower-is-better cost.
    goal: str | None = None
    cost: float | None = None


def score(events, best):
    """Credit a named achievement once per attempt, with bounded personal improvement."""
    seen = set()
    awards = []
    for event in events:
        if event.at_ms < 0 or not isfinite(event.value) or event.value <= 0:
            raise ValueError("invalid positive feedback")
        if event.goal is not None:
            if event.goal in seen:
                continue
            seen.add(event.goal)
        bonus = 0.
        if event.cost is not None:
            if event.goal is None or not isfinite(event.cost) or event.cost <= 0:
                raise ValueError("a positive cost requires a named goal")
            previous = best.get(event.goal, event.cost)
            improvement = max(0., 1 - event.cost / previous)
            bonus = event.value * .25 * min(1., improvement / .1)
            best[event.goal] = min(previous, event.cost)
        awards.append(dict(at_ms=event.at_ms, goal=event.goal, praise=event.value, bonus=bonus))
    return awards


def credit(awards, count, *, period_ms, delay_ms, window_ms):
    """Use a finite retrospective window. An action must arrive before praise."""
    if period_ms <= 0 or delay_ms < 0 or window_ms <= 0 or count < 0:
        raise ValueError("invalid credit window")
    weights = [0.] * count
    for award in awards:
        end = award["at_ms"] - delay_ms
        first = max(0, (end - window_ms + period_ms - 1) // period_ms)
        stop = min(count, (end + period_ms - 1) // period_ms)
        for i in range(first, stop):
            weights[i] += award["praise"] + award["bonus"]
    return weights
