import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from broker.engine import Broker, Config
from broker.provider import FakeProvider


def calm_provider(**kw) -> FakeProvider:
    args = dict(seed=1, outage_start_prob=0.0, never_ready_prob=0.0, boot_minutes=(5.0, 5.0))
    args.update(kw)
    return FakeProvider(**args)


@pytest.fixture
def broker():
    return Broker(calm_provider(), Config())
