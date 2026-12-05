"""Fake cloud provider.

It decides what the real cloud would decide: whether a launch succeeds, how long
boot takes, whether the node never becomes ready. It also keeps its own bill so
the broker's cost numbers can be checked against it.

Behaviour (from the brief):
  - CapacityUnavailable comes in bursts: an outage starts with a small
    probability per launch attempt and lasts 10-40 minutes.
  - Boot takes 4-8 minutes. About 3% of launches never become ready; the
    provider reports failure 15 minutes after launch.
  - Billing: per second, 10-minute minimum, from launch to terminate.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .models import NODE_TYPES

MIN_BILLED_MINUTES = 10.0
NEVER_READY_REPORT_AFTER = 15.0


class CapacityUnavailable(Exception):
    pass


@dataclass
class LaunchResult:
    node_id: str
    ready_after: float | None   # minutes until ready, or None if it never will be
    failed_after: float | None  # minutes until the provider reports failure


class FakeProvider:
    def __init__(
        self,
        seed: int = 0,
        outage_start_prob: float = 0.02,
        outage_minutes: tuple[float, float] = (10.0, 40.0),
        never_ready_prob: float = 0.03,
        boot_minutes: tuple[float, float] = (4.0, 8.0),
    ):
        self.rng = random.Random(seed)
        self.outage_start_prob = outage_start_prob
        self.outage_minutes = outage_minutes
        self.never_ready_prob = never_ready_prob
        self.boot_minutes = boot_minutes
        self.outage_until = -1.0
        self.next_id = 1
        # node_id -> {"type", "launched_at", "terminated_at"}
        self.ledger: dict[str, dict] = {}

    # --- the two calls the brief defines ---------------------------------
    def launch_node(self, node_type: str, now: float) -> LaunchResult:
        if node_type not in NODE_TYPES:
            raise ValueError(f"unknown node type {node_type}")
        if now < self.outage_until:
            raise CapacityUnavailable(f"no {node_type} capacity (outage)")
        if self.rng.random() < self.outage_start_prob:
            self.outage_until = now + self.rng.uniform(*self.outage_minutes)
            raise CapacityUnavailable(f"no {node_type} capacity (outage started)")

        node_id = f"n-{self.next_id}"
        self.next_id += 1
        self.ledger[node_id] = {"type": node_type, "launched_at": now, "terminated_at": None}
        if self.rng.random() < self.never_ready_prob:
            return LaunchResult(node_id, None, NEVER_READY_REPORT_AFTER)
        return LaunchResult(node_id, self.rng.uniform(*self.boot_minutes), None)

    def terminate_node(self, node_id: str, now: float) -> None:
        rec = self.ledger.get(node_id)
        if rec and rec["terminated_at"] is None:
            rec["terminated_at"] = now

    # --- helpers ------------------------------------------------------------
    def force_outage(self, until: float) -> None:
        """Test hook: make every launch fail until `until`."""
        self.outage_until = until

    def alive_node_ids(self) -> set[str]:
        return {nid for nid, r in self.ledger.items() if r["terminated_at"] is None}

    def bill(self, now: float) -> float:
        """Total charged so far (running nodes counted up to now)."""
        total = 0.0
        for rec in self.ledger.values():
            end = rec["terminated_at"] if rec["terminated_at"] is not None else now
            minutes = end - rec["launched_at"]
            if rec["terminated_at"] is not None:
                minutes = max(minutes, MIN_BILLED_MINUTES)
            total += NODE_TYPES[rec["type"]].price_per_hour * minutes / 60.0
        return total

    # --- persistence ----------------------------------------------------------
    def to_dict(self) -> dict:
        state = self.rng.getstate()
        return {
            "rng_state": [state[0], list(state[1]), state[2]],
            "outage_start_prob": self.outage_start_prob,
            "outage_minutes": list(self.outage_minutes),
            "never_ready_prob": self.never_ready_prob,
            "boot_minutes": list(self.boot_minutes),
            "outage_until": self.outage_until,
            "next_id": self.next_id,
            "ledger": self.ledger,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FakeProvider":
        p = cls(
            outage_start_prob=d["outage_start_prob"],
            outage_minutes=tuple(d["outage_minutes"]),
            never_ready_prob=d["never_ready_prob"],
            boot_minutes=tuple(d["boot_minutes"]),
        )
        s = d["rng_state"]
        p.rng.setstate((s[0], tuple(s[1]), s[2]))
        p.outage_until = d["outage_until"]
        p.next_id = d["next_id"]
        p.ledger = d["ledger"]
        return p
