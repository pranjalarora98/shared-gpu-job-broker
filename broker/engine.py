"""The Job Broker: simulated clock, scheduling, lifecycle, idle reaper.

How it works (same idea as a discrete-event simulation):
  - `events` is a heap of (time, seq, kind, payload). `seq` breaks ties so
    events at the same time run in insertion order.
  - The clock jumps from event to event; nothing ever sleeps.
  - After every event and every API call we run `_schedule()`, because any of
    them can free GPUs or add work.

Policy summary (details in the README):
  - Isolation: a node runs one team's jobs at a time (Security's rule).
  - Placement: best fit, i.e. the ready node that is left with the fewest
    free GPUs, so other nodes empty out and get reaped.
  - Order: priority first (with aging so low priority cannot starve), then
    first come first served, except that a team above its fair share of the
    GPUs goes behind teams below it (protects small teams from a flood).
  - Wait or launch: if no node fits, estimate when one will (from the running
    jobs' estimates, corrected by the team's observed overrun). Wait if that is
    within the priority's patience (high 0, normal 10, low 30 minutes),
    otherwise launch a node. Jobs already past their estimate are never waited on.
  - Node size: the smallest node that fits the job (gpu-s is cheapest per GPU),
    until node slots run low (cap of 10); then size for the team's queued demand.
  - High priority means earlier in the queue and no patience. It never
    preempts running jobs (wasted work, more pages for the platform team).
"""
from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, field
from typing import Callable

from .models import (
    ALIVE, ALLOWED_GPUS, NODE_TYPES, PRIORITY_RANK, TERMINAL,
    Job, JobStatus, Node, NodeState, Priority, smallest_type_for,
)
from .provider import CapacityUnavailable, FakeProvider


class BrokerError(Exception):
    pass


class NotFound(BrokerError):
    pass


class InvalidTransition(BrokerError):
    pass


class IdempotencyConflict(BrokerError):
    pass


class ValidationError(BrokerError):
    pass


@dataclass
class Config:
    policy: str = "smart"                  # "smart" or "naive" (comparison baseline)
    reaper_idle_minutes: float = 10.0      # N in the brief
    max_nodes: int = 10
    patience_minutes: dict = field(default_factory=lambda: {"high": 0.0, "normal": 10.0, "low": 30.0})
    aging_minutes: float = 60.0            # every 60 min waiting = one priority level up
    assumed_boot_minutes: float = 6.0      # used only for wait estimates
    default_overrun: float = 1.2           # estimate correction until a team has history
    fairness: str = "share"                # "share" (default), "strict" or "fifo"
    sizing: str = "scarce"                 # "job": smallest node for the job; "scarce": size for
                                           # team demand only when node slots run low
    retry_base_minutes: float = 1.0        # backoff after CapacityUnavailable: 1, 2, 4, 8
    retry_max_minutes: float = 8.0

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class Broker:
    def __init__(self, provider: FakeProvider | None = None, config: Config | None = None):
        self.provider = provider or FakeProvider()
        self.config = config or Config()
        self.now = 0.0
        self.jobs: dict[str, Job] = {}
        self.nodes: dict[str, Node] = {}
        self.keys: dict[str, str] = {}         # client_key -> job id
        self.events: list[tuple] = []
        self.seq = 0
        self.next_job = 1
        self.launch_failures = 0               # consecutive CapacityUnavailable
        self.launch_blocked_until = -1.0
        self.stats = {"launches": 0, "capacity_errors": 0, "never_ready": 0, "reaped": 0}
        self.on_change: Callable[["Broker"], None] | None = None   # persistence hook
        # Indexes so scheduling never scans the whole history (rebuilt after a restart).
        self.queued_ids: set[str] = set()
        self.alive_ids: set[str] = set()
        self.overrun: dict[str, list[float]] = {}   # team -> recent actual/estimate ratios

    def rebuild_indexes(self) -> None:
        self.queued_ids = {j.id for j in self.jobs.values() if j.status == JobStatus.QUEUED}
        self.alive_ids = {n.id for n in self.nodes.values() if n.state in ALIVE}

    # ======================================================================
    # Public API
    # ======================================================================
    def submit(self, team: str, gpus: int, estimated_minutes: float,
               priority: str = "normal", client_key: str | None = None,
               actual_minutes: float | None = None,
               sim_outcome: str = "succeeded") -> tuple[Job, bool]:
        """Returns (job, created). Same client_key twice returns the first job."""
        team = (team or "").strip()
        if not team:
            raise ValidationError("team is required")
        if gpus not in ALLOWED_GPUS:
            raise ValidationError(f"gpus must be one of {ALLOWED_GPUS}")
        if not estimated_minutes or estimated_minutes <= 0:
            raise ValidationError("estimated_minutes must be > 0")
        try:
            prio = Priority(priority)
        except ValueError:
            raise ValidationError("priority must be low, normal or high")

        if client_key is not None and client_key in self.keys:
            job = self.jobs[self.keys[client_key]]
            same = (job.team, job.gpus, job.estimated_minutes, job.priority) == (
                team, gpus, float(estimated_minutes), prio)
            if not same:
                raise IdempotencyConflict("client_key reused with a different request")
            return job, False

        job = Job(
            id=f"j-{self.next_job}", team=team, gpus=gpus,
            estimated_minutes=float(estimated_minutes), priority=prio,
            submitted_at=self.now, client_key=client_key,
            actual_minutes=actual_minutes, sim_outcome=JobStatus(sim_outcome),
        )
        self.next_job += 1
        self.jobs[job.id] = job
        self.queued_ids.add(job.id)
        if client_key is not None:
            self.keys[client_key] = job.id
        self._schedule()
        self._changed()
        return job, True

    def cancel(self, job_id: str) -> Job:
        job = self._job(job_id)
        if job.status in TERMINAL:
            raise InvalidTransition(f"job is already {job.status.value}")
        if job.status == JobStatus.RUNNING:
            self._release(job)
        self.queued_ids.discard(job.id)
        job.status = JobStatus.CANCELLED
        job.ended_at = self.now
        job.earmark_node_id = None
        self._schedule()
        self._changed()
        return job

    def complete(self, job_id: str, outcome: str = "succeeded") -> Job:
        """Completion reported by a caller (the alternative to the simulated end)."""
        job = self._job(job_id)
        if job.status != JobStatus.RUNNING:
            raise InvalidTransition(f"only running jobs can complete (job is {job.status.value})")
        status = JobStatus(outcome)
        if status not in (JobStatus.SUCCEEDED, JobStatus.FAILED):
            raise ValidationError("outcome must be succeeded or failed")
        self._finish(job, status)
        self._schedule()
        self._changed()
        return job

    def advance(self, minutes: float) -> None:
        self.run_until(self.now + minutes)

    def run_until(self, t: float) -> None:
        while self.events and self.events[0][0] <= t:
            self._step()
        self.now = max(self.now, t)
        self._changed()

    def run_until_quiet(self, limit: float = 1e9) -> None:
        """Process every pending event (used by the trace replay)."""
        while self.events and self.events[0][0] <= limit:
            self._step()
        self._changed()

    def add_submission(self, at: float, spec: dict) -> None:
        """Schedule a future submission (trace replay)."""
        self._push(at, "submit", spec)

    def queue(self) -> list[Job]:
        usage = self._team_usage()
        return sorted((self.jobs[i] for i in self.queued_ids),
                      key=lambda j: self._order_key(j, usage))

    def alive_nodes(self) -> list[Node]:
        return [self.nodes[i] for i in sorted(self.alive_ids)]

    # ======================================================================
    # Event loop
    # ======================================================================
    def _push(self, t: float, kind: str, payload: dict) -> None:
        heapq.heappush(self.events, (t, self.seq, kind, payload))
        self.seq += 1

    def _step(self) -> None:
        t, _, kind, payload = heapq.heappop(self.events)
        self.now = max(self.now, t)
        getattr(self, f"_on_{kind}")(payload)
        self._schedule()

    def _on_submit(self, p: dict) -> None:
        try:
            self.submit(**p)
        except BrokerError:
            pass   # invalid rows are filtered before replay; never crash the loop

    def _on_node_ready(self, p: dict) -> None:
        node = self.nodes.get(p["node_id"])
        if not node or node.state != NodeState.LAUNCHING:
            return
        node.state = NodeState.READY
        node.ready_at = self.now
        # Keep the team label for this scheduling pass so the team it was launched
        # for gets it first; _schedule() opens it to everyone if it stays empty.
        self._mark_idle(node)

    def _on_node_failed(self, p: dict) -> None:
        node = self.nodes.get(p["node_id"])
        if not node or node.state != NodeState.LAUNCHING:
            return
        self.stats["never_ready"] += 1
        self.alive_ids.discard(node.id)
        node.state = NodeState.FAILED
        node.ended_at = self.now
        self._close_owner(node)
        self.provider.terminate_node(node.id, self.now)
        for jid in self.queued_ids:         # jobs waiting for it must be replanned
            if self.jobs[jid].earmark_node_id == node.id:
                self.jobs[jid].earmark_node_id = None

    def _on_job_end(self, p: dict) -> None:
        job = self.jobs.get(p["job_id"])
        # Ignore stale events (job was cancelled or completed by a caller).
        if not job or job.status != JobStatus.RUNNING or job.started_at != p["started_at"]:
            return
        self._finish(job, job.sim_outcome)

    def _on_reap_check(self, p: dict) -> None:
        node = self.nodes.get(p["node_id"])
        if not node or node.state != NodeState.READY or node.idle_since is None:
            return
        if self.now - node.idle_since >= self.config.reaper_idle_minutes - 1e-9:
            self.stats["reaped"] += 1
            self._terminate(node)

    def _on_retry(self, p: dict) -> None:
        pass  # waking up is enough: _step() runs _schedule() afterwards

    # ======================================================================
    # Scheduling
    # ======================================================================
    def _order_key(self, job: Job, usage: dict | None = None, share: float | None = None):
        if self.config.policy == "naive":
            return (job.submitted_at, job.id)
        if usage is None:
            usage = self._team_usage()
        if share is None:
            share = self._fair_share()
        waited = self.now - job.submitted_at
        bump = int(waited // self.config.aging_minutes) if self.config.aging_minutes else 0
        rank = max(0, PRIORITY_RANK[job.priority] - bump)
        if self.config.fairness == "strict":
            return (rank, usage.get(job.team, 0), job.submitted_at, job.id)
        if self.config.fairness == "fifo":
            return (rank, job.submitted_at, job.id)
        # "share": first come, first served, but a team above its fair share of the
        # GPUs goes behind teams below it. Only bites when one team floods the queue.
        over = 1 if usage.get(job.team, 0) >= share else 0
        return (rank, over, job.submitted_at, job.id)

    def _fair_share(self) -> float:
        """Max-capacity GPUs (10 nodes x 8) split evenly across teams with work."""
        active = {self.jobs[i].team for i in self.queued_ids}
        for nid in self.alive_ids:
            active.update(self.jobs[j].team for j in self.nodes[nid].running)
        return self.config.max_nodes * 8 / max(1, len(active))

    def _team_usage(self) -> dict:
        """GPUs each team is using right now (running jobs)."""
        usage: dict[str, int] = {}
        for nid in self.alive_ids:
            for jid in self.nodes[nid].running:
                j = self.jobs[jid]
                usage[j.team] = usage.get(j.team, 0) + j.gpus
        return usage

    def _schedule(self) -> None:
        pending = [self.jobs[i] for i in self.queued_ids]
        usage = self._team_usage()
        share = self._fair_share()
        pending.sort(key=lambda j: self._order_key(j, usage, share))
        wait_cache: dict[tuple, float] = {}   # (team, gpus) -> expected wait, until nodes change
        i = 0
        while i < len(pending):
            job = pending[i]
            i += 1
            node = self._best_fit(job)
            if node:
                self._place(job, node)
                wait_cache.clear()
                if self.config.policy == "smart":
                    # Fair-share order changed: re-sort the rest of the queue.
                    usage[job.team] = usage.get(job.team, 0) + job.gpus
                    pending[i:] = sorted(pending[i:], key=lambda j: self._order_key(j, usage, share))
                continue
            if self._waiting_for_booting_node(job):
                wait_cache.clear()
                continue
            if self.config.policy == "smart":
                key = (job.team, job.gpus)
                if key not in wait_cache:
                    wait_cache[key] = self._expected_wait(job)
                if wait_cache[key] <= self.config.patience_minutes[job.priority.value]:
                    continue
            nodes_before = len(self.nodes)
            self._launch_for(job)
            if len(self.nodes) != nodes_before:
                wait_cache.clear()
        # An empty ready node belongs to nobody: any team may use it next.
        for nid in self.alive_ids:
            n = self.nodes[nid]
            if n.state == NodeState.READY and not n.running:
                n.team = None

    def _best_fit(self, job: Job) -> Node | None:
        fits = [self.nodes[nid] for nid in self.alive_ids
                if self.nodes[nid].state == NodeState.READY
                and self.nodes[nid].can_fit(job.team, job.gpus)]
        if not fits:
            return None
        return min(fits, key=lambda n: (n.free_gpus - job.gpus, n.id))

    def _earmarked_gpus(self, node: Node) -> int:
        return sum(self.jobs[i].gpus for i in self.queued_ids
                   if self.jobs[i].earmark_node_id == node.id)

    def _waiting_for_booting_node(self, job: Job) -> bool:
        """True if a node that is still booting will take this job."""
        if job.earmark_node_id:
            n = self.nodes.get(job.earmark_node_id)
            if n and n.state == NodeState.LAUNCHING:
                return True
            job.earmark_node_id = None
        for nid in sorted(self.alive_ids):
            n = self.nodes[nid]
            if (n.state == NodeState.LAUNCHING and n.team == job.team
                    and n.total_gpus - self._earmarked_gpus(n) >= job.gpus):
                job.earmark_node_id = n.id
                return True
        return False

    def _overrun_factor(self, team: str) -> float:
        """Median actual/estimate of the team's recent finished jobs (estimates run optimistic)."""
        ratios = self.overrun.get(team)
        if not ratios or len(ratios) < 5:
            return self.config.default_overrun
        s = sorted(ratios)
        return max(1.0, s[len(s) // 2])

    def _expected_end(self, job: Job) -> float:
        end = job.started_at + job.estimated_minutes * self._overrun_factor(job.team)
        # Already past its corrected estimate: we cannot predict it, so never wait on it.
        return end if end > self.now else math.inf

    def _expected_wait(self, job: Job) -> float:
        """Minutes until some existing node could take this job, from estimates."""
        best = math.inf
        for n in self.alive_nodes():
            if n.total_gpus < job.gpus:
                continue
            by_end = sorted(n.running, key=lambda jid: self._expected_end(self.jobs[jid]))
            if n.team is not None and n.team != job.team:
                # Another team's node: usable only once it is completely empty.
                t = self._expected_end(self.jobs[by_end[-1]]) if by_end else self.now
            else:
                # Walk the running jobs in expected-end order until enough GPUs free up.
                free, t = n.free_gpus - self._earmarked_gpus(n), self.now
                for jid in by_end:
                    if free >= job.gpus:
                        break
                    free += self.jobs[jid].gpus
                    t = self._expected_end(self.jobs[jid])
                if free < job.gpus:
                    continue
            if n.state == NodeState.LAUNCHING:
                t = max(t, n.launched_at + self.config.assumed_boot_minutes)
            best = min(best, t - self.now)
        return best

    def _launch_for(self, job: Job) -> None:
        if self.now < self.launch_blocked_until:
            return
        if len(self.alive_ids) >= self.config.max_nodes:
            if not self._reclaim_empty_node(job):
                return
        ntype = self._choose_type(job)
        try:
            res = self.provider.launch_node(ntype.name, self.now)
        except CapacityUnavailable:
            self.stats["capacity_errors"] += 1
            self.launch_failures += 1
            delay = min(self.config.retry_base_minutes * 2 ** (self.launch_failures - 1),
                        self.config.retry_max_minutes)
            self.launch_blocked_until = self.now + delay
            self._push(self.launch_blocked_until, "retry", {})
            return
        self.launch_failures = 0
        self.stats["launches"] += 1
        node = Node(id=res.node_id, node_type=ntype.name, total_gpus=ntype.gpus,
                    price_per_hour=ntype.price_per_hour, launched_at=self.now, team=job.team)
        node.set_owner(job.team, self.now)
        self.nodes[node.id] = node
        self.alive_ids.add(node.id)
        job.earmark_node_id = node.id
        if res.ready_after is not None:
            self._push(self.now + res.ready_after, "node_ready", {"node_id": node.id})
        else:
            self._push(self.now + res.failed_after, "node_failed", {"node_id": node.id})

    def _choose_type(self, job: Job):
        slots_left = self.config.max_nodes - len(self.alive_ids)
        if (self.config.policy == "naive" or self.config.sizing == "job"
                or (self.config.sizing == "scarce" and slots_left > 3)):
            # gpu-s is the cheapest per GPU and small nodes empty out (and get reaped) sooner.
            return smallest_type_for(job.gpus)
        # Few node slots left (cap of 10): size the node for this team's queued demand,
        # so a burst of small jobs gets one big node instead of hitting the cap.
        demand = sum(self.jobs[i].gpus for i in self.queued_ids
                     if self.jobs[i].team == job.team and self.jobs[i].earmark_node_id is None)
        return smallest_type_for(min(max(demand, job.gpus), 8))

    def _reclaim_empty_node(self, job: Job) -> bool:
        """At the node cap, give back an empty node that is too small for `job`."""
        empty = [self.nodes[i] for i in sorted(self.alive_ids)
                 if self.nodes[i].state == NodeState.READY and not self.nodes[i].running]
        if not empty:
            return False
        self._terminate(min(empty, key=lambda n: n.total_gpus))
        return True

    # ======================================================================
    # Lifecycle helpers
    # ======================================================================
    def _place(self, job: Job, node: Node) -> None:
        self.queued_ids.discard(job.id)
        job.status = JobStatus.RUNNING
        job.node_id = node.id
        job.started_at = self.now
        job.earmark_node_id = None
        node.team = job.team
        node.set_owner(job.team, self.now)
        node.running.append(job.id)
        node.used_gpus += job.gpus
        node.idle_since = None
        run = job.actual_minutes if job.actual_minutes is not None else job.estimated_minutes
        self._push(self.now + run, "job_end", {"job_id": job.id, "started_at": job.started_at})

    def _finish(self, job: Job, status: JobStatus) -> None:
        self._release(job)
        job.status = status
        job.ended_at = self.now
        if status == JobStatus.SUCCEEDED and job.started_at is not None:
            ratios = self.overrun.setdefault(job.team, [])
            ratios.append((self.now - job.started_at) / job.estimated_minutes)
            del ratios[:-50]      # keep the last 50

    def _release(self, job: Job) -> None:
        node = self.nodes.get(job.node_id)
        if node and job.id in node.running:
            node.running.remove(job.id)
            node.used_gpus -= job.gpus
            if not node.running:
                node.team = None      # empty again: any team may use it next
                self._mark_idle(node)

    def _mark_idle(self, node: Node) -> None:
        node.idle_since = self.now
        self._push(self.now + self.config.reaper_idle_minutes, "reap_check", {"node_id": node.id})

    def _terminate(self, node: Node) -> None:
        self.alive_ids.discard(node.id)
        node.state = NodeState.TERMINATED
        node.ended_at = self.now
        node.idle_since = None
        self._close_owner(node)
        self.provider.terminate_node(node.id, self.now)

    def _close_owner(self, node: Node) -> None:
        if node.owner_segments and node.owner_segments[-1][2] is None:
            node.owner_segments[-1][2] = self.now

    def _job(self, job_id: str) -> Job:
        if job_id not in self.jobs:
            raise NotFound(f"no job {job_id}")
        return self.jobs[job_id]

    def _changed(self) -> None:
        if self.on_change:
            self.on_change(self)
