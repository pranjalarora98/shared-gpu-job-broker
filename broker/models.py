"""Core data types: jobs, nodes, node types.

All times are simulated minutes (float) since the broker's epoch.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL = {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}


class Priority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


# Lower rank = served first.
PRIORITY_RANK = {Priority.HIGH: 0, Priority.NORMAL: 1, Priority.LOW: 2}

ALLOWED_GPUS = (1, 2, 4, 8)


@dataclass(frozen=True)
class NodeType:
    name: str
    gpus: int
    price_per_hour: float


NODE_TYPES = {
    "gpu-s": NodeType("gpu-s", 1, 1.00),
    "gpu-m": NodeType("gpu-m", 4, 4.50),
    "gpu-l": NodeType("gpu-l", 8, 8.50),
}


def smallest_type_for(gpus: int) -> NodeType | None:
    """Smallest node type with at least `gpus` GPUs."""
    for t in sorted(NODE_TYPES.values(), key=lambda t: t.gpus):
        if t.gpus >= gpus:
            return t
    return None


class NodeState(str, Enum):
    LAUNCHING = "launching"   # asked for, billing, not usable yet
    READY = "ready"
    TERMINATED = "terminated"
    FAILED = "failed"         # never became ready


ALIVE = {NodeState.LAUNCHING, NodeState.READY}


@dataclass
class Job:
    id: str
    team: str
    gpus: int
    estimated_minutes: float
    priority: Priority
    submitted_at: float
    client_key: str | None = None
    status: JobStatus = JobStatus.QUEUED
    node_id: str | None = None
    started_at: float | None = None
    ended_at: float | None = None
    # Simulation only: how long the job really runs and how it ends.
    # The scheduler never reads these; it only knows the estimate.
    actual_minutes: float | None = None
    sim_outcome: JobStatus = JobStatus.SUCCEEDED
    # Node launched for this job that is still booting (avoids double launches).
    earmark_node_id: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        d["priority"] = self.priority.value
        d["sim_outcome"] = self.sim_outcome.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Job":
        d = dict(d)
        d["status"] = JobStatus(d["status"])
        d["priority"] = Priority(d["priority"])
        d["sim_outcome"] = JobStatus(d["sim_outcome"])
        return cls(**d)


@dataclass
class Node:
    id: str
    node_type: str
    total_gpus: int
    price_per_hour: float
    launched_at: float
    state: NodeState = NodeState.LAUNCHING
    ready_at: float | None = None
    ended_at: float | None = None
    # Isolation label: only this team's jobs may run here. None = empty, any team.
    team: str | None = None
    running: list[str] = field(default_factory=list)
    used_gpus: int = 0
    idle_since: float | None = None
    # Billing ownership over time: [[team, from, to_or_None], ...]
    owner_segments: list[list] = field(default_factory=list)

    @property
    def free_gpus(self) -> int:
        return self.total_gpus - self.used_gpus

    def can_fit(self, team: str, gpus: int) -> bool:
        team_ok = self.team is None or self.team == team
        return team_ok and self.free_gpus >= gpus

    @property
    def owner(self) -> str | None:
        return self.owner_segments[-1][0] if self.owner_segments else None

    def set_owner(self, team: str, now: float) -> None:
        if self.owner == team:
            return
        if self.owner_segments:
            self.owner_segments[-1][2] = now
        self.owner_segments.append([team, now, None])

    def to_dict(self) -> dict:
        d = asdict(self)
        d["state"] = self.state.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Node":
        d = dict(d)
        d["state"] = NodeState(d["state"])
        return cls(**d)
