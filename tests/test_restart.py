from broker.costs import cost_report
from broker.engine import Config
from broker.models import JobStatus
from broker.store import open_broker, reconcile
from conftest import calm_provider


def test_restart_keeps_jobs_nodes_clock_and_costs(tmp_path):
    db = tmp_path / "broker.db"
    b, store = open_broker(db, Config(), calm_provider())
    running, _ = b.submit("vision", 1, 60, client_key="a")
    b.advance(10)                        # running since t=5
    queued, _ = b.submit("speech", 8, 30, client_key="b")
    cost_before = cost_report(b)["total_cost"]
    store.close()                        # "crash"

    b2, store2 = open_broker(db)
    assert b2.now == 10
    assert b2.jobs[running.id].status == JobStatus.RUNNING
    assert b2.jobs[queued.id].status == JobStatus.QUEUED
    assert {n.id for n in b2.nodes.values()} == {n.id for n in b.nodes.values()}
    assert cost_report(b2)["total_cost"] == cost_before

    # Idempotency survives the restart.
    again, created = b2.submit("vision", 1, 60, client_key="a")
    assert not created and again.id == running.id

    # Pending events survive: the running job still ends on time, the booting node boots.
    b2.advance(60)
    assert b2.jobs[running.id].status == JobStatus.SUCCEEDED
    assert b2.jobs[running.id].ended_at == 65
    assert b2.jobs[queued.id].status in (JobStatus.RUNNING, JobStatus.SUCCEEDED)
    store2.close()


def test_restart_resumes_provider_randomness(tmp_path):
    """Same seed + restart in the middle gives the same result as no restart."""
    def scenario(b):
        for i in range(5):
            b.submit(f"t{i}", 4, 20)
        b.advance(3)

    ref, s0 = open_broker(tmp_path / "ref.db", Config(), calm_provider(boot_minutes=(4, 8)))
    scenario(ref)
    ref.advance(100)

    b, s1 = open_broker(tmp_path / "x.db", Config(), calm_provider(boot_minutes=(4, 8)))
    scenario(b)
    s1.close()
    b2, s2 = open_broker(tmp_path / "x.db")
    b2.advance(100)
    assert [(j.started_at, j.ended_at) for j in b2.jobs.values()] == \
           [(j.started_at, j.ended_at) for j in ref.jobs.values()]
    s0.close()
    s2.close()


def test_reconcile_terminates_orphan_nodes(tmp_path):
    b, store = open_broker(tmp_path / "o.db", Config(), calm_provider())
    b.provider.launch_node("gpu-s", b.now)   # provider knows it, broker never recorded it
    orphans = reconcile(b)
    assert orphans == ["n-1"]
    assert "n-1" not in b.provider.alive_node_ids()
    store.close()
