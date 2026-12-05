import pytest

from broker.costs import OVERHEAD, cost_report
from broker.engine import Broker, Config
from conftest import calm_provider


def test_single_job_cost_and_idle_attribution():
    # gpu-m ($4.50/h, 4 GPUs). Boot 5 min, 2-GPU job runs 60 min, reaped 10 min later.
    b = Broker(calm_provider(), Config(reaper_idle_minutes=10))
    b.submit("vision", 2, 60)
    b.run_until_quiet()
    r = cost_report(b)
    v = r["teams"]["vision"]
    assert v["gpu_hours"] == pytest.approx(2.0)
    assert v["used_cost"] == pytest.approx(2.0 * 4.5 / 4, abs=0.01)    # 2.25
    assert v["total_cost"] == pytest.approx(4.5 * 75 / 60, abs=0.01)   # node alive 75 min
    assert v["idle_cost"] == pytest.approx(v["total_cost"] - v["used_cost"], abs=0.01)


def test_ten_minute_minimum_is_charged():
    b = Broker(calm_provider(), Config(reaper_idle_minutes=1))
    j, _ = b.submit("vision", 1, 30)   # gpu-s, $1/h
    b.cancel(j.id)                       # while still booting
    b.advance(6)                         # ready at 5, reaped at 6
    r = cost_report(b)
    assert r["teams"]["vision"]["total_cost"] == pytest.approx(10 / 60, abs=0.01)


def test_report_matches_provider_bill():
    b = Broker(calm_provider(), Config())
    for team in ("vision", "speech", "nlp"):
        b.submit(team, 1, 45)
        b.submit(team, 2, 20)
    b.run_until_quiet()
    assert cost_report(b)["total_cost"] == pytest.approx(b.provider.bill(b.now), abs=0.02)


def test_failed_launch_goes_to_overhead():
    b = Broker(calm_provider(never_ready_prob=1.0), Config())
    b.submit("vision", 1, 30)
    b.provider.never_ready_prob = 0.0
    b.run_until_quiet()
    r = cost_report(b)
    assert r["teams"][OVERHEAD]["total_cost"] == pytest.approx(15 / 60, abs=0.01)


def test_time_window_clips_costs():
    b = Broker(calm_provider(), Config(reaper_idle_minutes=10))
    b.submit("vision", 1, 60)          # node 0..75
    b.run_until_quiet()
    first_half = cost_report(b, 0, 30)["total_cost"]
    assert first_half == pytest.approx(30 / 60, abs=0.01)
