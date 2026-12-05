"""Cost report: GPU-hours and cost per team for a time window.

Attribution rule: every billed node-minute is charged to the team that owns
the node at that minute. A node is owned by the team it was launched for, and
ownership moves when another team's job is placed on it after it emptied. So a
team pays for:
  - its jobs' GPU time (used cost), and
  - the waste its isolation causes: boot time, free GPUs on its nodes, idle
    time before the reaper, and the 10-minute minimum (idle cost).
Why: with one-team-per-node isolation, idle GPUs on a team's node exist
because of that team, and charging it makes the idle third of the bill visible
and accountable (Finance's question). Launches that never became ready are the
provider's failure, not a team's, so they go to a separate overhead line.
"""
from __future__ import annotations

from collections import defaultdict

from .models import NodeState
from .provider import MIN_BILLED_MINUTES

OVERHEAD = "_overhead_failed_launches"


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def cost_report(broker, start: float | None = None, end: float | None = None) -> dict:
    start = 0.0 if start is None else start
    end = broker.now if end is None else end
    teams = defaultdict(lambda: {"gpu_hours": 0.0, "used_cost": 0.0, "node_cost": 0.0})

    for n in broker.nodes.values():
        rate = n.price_per_hour / 60.0
        alive_until = n.ended_at if n.ended_at is not None else broker.now
        segments = [list(s) for s in n.owner_segments]
        segments[-1][2] = alive_until
        for team, s0, s1 in segments:
            who = OVERHEAD if n.state == NodeState.FAILED else team
            teams[who]["node_cost"] += rate * _overlap(s0, s1, start, end)
        # 10-minute minimum: a lump sum charged at termination to the last owner.
        if n.ended_at is not None and start <= n.ended_at <= end:
            short = MIN_BILLED_MINUTES - (n.ended_at - n.launched_at)
            if short > 0:
                who = OVERHEAD if n.state == NodeState.FAILED else segments[-1][0]
                teams[who]["node_cost"] += rate * short

    for j in broker.jobs.values():
        if j.started_at is None:
            continue
        job_end = j.ended_at if j.ended_at is not None else broker.now
        minutes = _overlap(j.started_at, job_end, start, end)
        node = broker.nodes[j.node_id]
        gpu_hours = j.gpus * minutes / 60.0
        teams[j.team]["gpu_hours"] += gpu_hours
        teams[j.team]["used_cost"] += gpu_hours * node.price_per_hour / node.total_gpus

    rows = {}
    for team, t in sorted(teams.items()):
        rows[team] = {
            "gpu_hours": round(t["gpu_hours"], 3),
            "used_cost": round(t["used_cost"], 2),
            "idle_cost": round(t["node_cost"] - t["used_cost"], 2),
            "total_cost": round(t["node_cost"], 2),
        }
    total = sum(t["node_cost"] for t in teams.values())
    used = sum(t["used_cost"] for t in teams.values())
    return {
        "window": {"start": start, "end": end},
        "teams": rows,
        "total_cost": round(total, 2),
        "idle_cost": round(total - used, 2),
        "idle_share": round((total - used) / total, 3) if total else 0.0,
    }
