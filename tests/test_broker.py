import pytest

from broker.engine import (
    Broker, Config, IdempotencyConflict, InvalidTransition, ValidationError,
)
from broker.models import JobStatus, Node, NodeState
from conftest import calm_provider


# --- 1. submit + idempotency -------------------------------------------------
def test_same_client_key_returns_same_job(broker):
    a, created_a = broker.submit("vision", 1, 30, client_key="k1")
    b, created_b = broker.submit("vision", 1, 30, client_key="k1")
    assert created_a and not created_b
    assert a.id == b.id
    assert len(broker.jobs) == 1


def test_same_key_different_request_is_rejected(broker):
    broker.submit("vision", 1, 30, client_key="k1")
    with pytest.raises(IdempotencyConflict):
        broker.submit("vision", 4, 30, client_key="k1")


@pytest.mark.parametrize("gpus", [0, 3, 16])
def test_invalid_gpu_count_rejected(broker, gpus):
    with pytest.raises(ValidationError):
        broker.submit("vision", gpus, 30)


# --- 2. scheduling -------------------------------------------------------------
def test_job_launches_node_then_runs_when_ready(broker):
    job, _ = broker.submit("vision", 2, 30)
    assert job.status == JobStatus.QUEUED
    [node] = broker.nodes.values()
    assert node.node_type == "gpu-m" and node.state == NodeState.LAUNCHING
    broker.advance(5)
    assert job.status == JobStatus.RUNNING and job.started_at == 5
    broker.advance(30)
    assert job.status == JobStatus.SUCCEEDED and job.ended_at == 35


def test_second_job_shares_booting_node_instead_of_launching(broker):
    broker.submit("vision", 2, 30)
    broker.advance(2)
    broker.submit("vision", 1, 10)
    assert len(broker.nodes) == 1
    broker.advance(3)
    assert all(j.status == JobStatus.RUNNING for j in broker.jobs.values())


def test_teams_never_share_a_node(broker):
    broker.submit("vision", 1, 60)
    broker.submit("speech", 1, 60)
    broker.advance(5)
    for node in broker.nodes.values():
        teams = {broker.jobs[j].team for j in node.running}
        assert len(teams) <= 1
    assert len(broker.nodes) == 2


def _ready_node(b, node_id, total, used, team):
    n = Node(id=node_id, node_type="x", total_gpus=total, price_per_hour=1.0,
             launched_at=0, state=NodeState.READY, team=team, used_gpus=used)
    b.nodes[node_id] = n
    b.alive_ids.add(node_id)
    return n


def test_best_fit_prefers_node_left_with_fewest_free_gpus(broker):
    a = _ready_node(broker, "A", total=4, used=1, team="vision")   # 3 free
    _ready_node(broker, "B", total=8, used=2, team="vision")       # 6 free
    job, _ = broker.submit("vision", 2, 30)
    assert job.node_id == a.id


def test_best_fit_respects_isolation(broker):
    _ready_node(broker, "A", total=4, used=1, team="speech")       # wrong team
    b = _ready_node(broker, "B", total=8, used=5, team="vision")
    job, _ = broker.submit("vision", 2, 30)
    assert job.node_id == b.id


def test_short_wait_is_preferred_over_new_node(broker):
    # Node fully busy with a job ending in 5 minutes: a normal job should wait.
    broker.submit("vision", 4, 10)
    broker.advance(5)
    assert len(broker.nodes) == 1
    broker.advance(3)                   # running job ends at t=15 (expected)
    broker.submit("vision", 4, 30)
    assert len(broker.nodes) == 1       # waited instead of launching
    broker.advance(10)
    assert len([j for j in broker.jobs.values() if j.status == JobStatus.RUNNING]) == 1


def test_high_priority_launches_instead_of_waiting(broker):
    broker.submit("vision", 4, 10)
    broker.advance(8)
    broker.submit("vision", 4, 30, priority="high")
    assert len(broker.nodes) == 2


def test_provider_outage_does_not_break_the_service():
    b = Broker(calm_provider(), Config())
    b.provider.force_outage(until=20)
    job, _ = b.submit("vision", 1, 30)
    assert job.status == JobStatus.QUEUED and not b.nodes
    assert b.stats["capacity_errors"] == 1
    b.advance(30)                       # retries with backoff, then succeeds
    assert job.status == JobStatus.RUNNING
    assert b.stats["capacity_errors"] >= 2


def test_node_that_never_becomes_ready_is_replaced():
    b = Broker(calm_provider(never_ready_prob=1.0), Config())
    job, _ = b.submit("vision", 1, 30)  # n-1 will never become ready
    b.provider.never_ready_prob = 0.0   # later launches are fine
    b.advance(15)                       # provider reports failure at +15
    first = b.nodes["n-1"]
    assert first.state == NodeState.FAILED
    b.advance(10)
    assert job.status == JobStatus.RUNNING
    assert job.node_id != "n-1"


def test_max_nodes_respected():
    b = Broker(calm_provider(), Config(max_nodes=3))
    for i in range(6):
        b.submit(f"team{i}", 8, 60, priority="high")
    assert len(b.alive_nodes()) == 3
    assert len(b.queue()) == 6


# --- 3. idle reaper ------------------------------------------------------------
def test_idle_node_is_reaped_after_n_minutes():
    b = Broker(calm_provider(), Config(reaper_idle_minutes=10))
    b.submit("vision", 1, 20)
    b.advance(5 + 20)                   # job done at 25
    [node] = b.nodes.values()
    assert node.state == NodeState.READY
    b.advance(9)
    assert node.state == NodeState.READY
    b.advance(1)
    assert node.state == NodeState.TERMINATED and node.ended_at == 35


def test_node_reused_before_reaper_fires():
    b = Broker(calm_provider(), Config(reaper_idle_minutes=10))
    b.submit("vision", 1, 20)
    b.advance(28)
    b.submit("speech", 1, 20)           # empty node: another team may use it
    [node] = b.nodes.values()
    assert node.team == "speech"
    b.advance(10)
    assert node.state == NodeState.READY


# --- 4. lifecycle ----------------------------------------------------------------
def test_cancel_queued_and_running(broker):
    q, _ = broker.submit("vision", 1, 30)
    broker.cancel(q.id)
    assert q.status == JobStatus.CANCELLED

    r, _ = broker.submit("vision", 1, 30)
    broker.advance(5)
    assert r.status == JobStatus.RUNNING
    broker.cancel(r.id)
    assert r.status == JobStatus.CANCELLED
    broker.advance(60)                  # its old end event must not resurrect it
    assert r.status == JobStatus.CANCELLED


def test_terminal_jobs_cannot_change(broker):
    j, _ = broker.submit("vision", 1, 30)
    broker.cancel(j.id)
    with pytest.raises(InvalidTransition):
        broker.cancel(j.id)
    with pytest.raises(InvalidTransition):
        broker.complete(j.id)


def test_complete_reported_by_caller(broker):
    j, _ = broker.submit("vision", 1, 30)
    broker.advance(5)
    broker.complete(j.id, "failed")
    assert j.status == JobStatus.FAILED and j.ended_at == 5


# --- 5. fairness ---------------------------------------------------------------------
def test_small_team_not_stuck_behind_big_teams_burst():
    b = Broker(calm_provider(), Config(max_nodes=1))
    b.submit("vision", 8, 600)
    b.advance(5)                        # vision fills the only node allowed
    for _ in range(20):
        b.submit("vision", 1, 60)
    nlp, _ = b.submit("nlp", 1, 60)
    # Fair share = 8 GPUs / 2 active teams = 4. Vision uses 8 (over), nlp 0: nlp goes first.
    assert b.queue()[0].id == nlp.id


def test_fifo_when_no_team_is_over_its_share():
    b = Broker(calm_provider(), Config(max_nodes=10))
    first, _ = b.submit("vision", 1, 60)
    second, _ = b.submit("nlp", 1, 60)
    assert [j.id for j in b.queue()] == [first.id, second.id]


def test_low_priority_ages_up():
    b = Broker(calm_provider(), Config(max_nodes=0))   # nothing can ever start
    low, _ = b.submit("vision", 1, 60, priority="low")
    b.advance(130)                                     # waited > 2 x aging (60 min)
    high, _ = b.submit("nlp", 1, 60, priority="high")
    assert b.queue()[0].id == low.id                   # aged to high rank and older
