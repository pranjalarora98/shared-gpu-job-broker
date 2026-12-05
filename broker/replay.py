"""Replay a cleaned trace through the broker and summarise waits and cost."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from .costs import cost_report
from .engine import Broker, Config
from .provider import FakeProvider


def percentile(values: list[float], p: float) -> float:
    """Linear interpolation between closest ranks (same as numpy's default)."""
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def run_replay(submissions: list[tuple[float, dict]], config: Config, seed: int = 0) -> dict:
    b = Broker(FakeProvider(seed=seed), replace(config))
    for at, spec in submissions:
        b.add_submission(at, spec)
    b.run_until_quiet()

    waits = defaultdict(list)
    for j in b.jobs.values():
        if j.started_at is not None:
            waits[j.team].append(j.started_at - j.submitted_at)
    never_started = sum(1 for j in b.jobs.values() if j.started_at is None)
    all_waits = [w for ws in waits.values() for w in ws]

    def summary(ws):
        return {"jobs": len(ws), "p50": percentile(ws, 50), "p90": percentile(ws, 90),
                "p99": percentile(ws, 99), "max": max(ws) if ws else float("nan"),
                "within_10min": sum(1 for w in ws if w <= 10) / len(ws) if ws else float("nan")}

    report = cost_report(b)
    return {
        "per_team": {t: summary(ws) for t, ws in sorted(waits.items())},
        "overall": summary(all_waits),
        "never_started": never_started,
        "jobs": len(b.jobs),
        "cost": report,
        "provider_bill": round(b.provider.bill(b.now), 2),
        "stats": dict(b.stats),
    }
