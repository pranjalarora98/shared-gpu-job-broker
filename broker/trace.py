from __future__ import annotations

import csv
import hashlib
from datetime import datetime, timezone

from .models import ALLOWED_GPUS

DEFAULT_EPOCH = datetime(2025, 3, 3, tzinfo=timezone.utc)


def parse_utc(s: str) -> datetime:
    return datetime.fromisoformat(s.strip().replace("Z", "+00:00")).astimezone(timezone.utc)


def load_trace(path: str, epoch: datetime = DEFAULT_EPOCH) -> tuple[list[tuple[float, dict]], dict]:
    issues = {"timezone_converted": 0, "gpus_rounded_up": 0, "rejected_too_big": 0,
              "duplicate_rows": 0, "rows": 0}
    seen: set[str] = set()
    out: list[tuple[float, dict]] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            issues["rows"] += 1
            raw_ts = row["submitted_at"].strip()
            if not raw_ts.endswith("Z"):
                issues["timezone_converted"] += 1
            ts = parse_utc(raw_ts)
            gpus = int(row["gpus"])
            if gpus not in ALLOWED_GPUS:
                bigger = [g for g in ALLOWED_GPUS if g >= gpus]
                if not bigger:
                    issues["rejected_too_big"] += 1
                    continue
                gpus = bigger[0]
                issues["gpus_rounded_up"] += 1
            fields = (ts.isoformat(), row["team"], row["gpus"], row["estimated_minutes"],
                      row["actual_minutes"], row["priority"], row["outcome"])
            key = hashlib.sha1("|".join(fields).encode()).hexdigest()[:16]
            if key in seen:
                issues["duplicate_rows"] += 1
            seen.add(key)
            at = (ts - epoch).total_seconds() / 60.0
            out.append((at, {
                "team": row["team"].strip(), "gpus": gpus,
                "estimated_minutes": float(row["estimated_minutes"]),
                "priority": row["priority"].strip(),
                "actual_minutes": float(row["actual_minutes"]),
                "sim_outcome": row["outcome"].strip(),
                "client_key": key,
            }))
    out.sort(key=lambda x: x[0])
    return out, issues
