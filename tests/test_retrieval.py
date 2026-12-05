import json
from pathlib import Path

import pytest

from retrieval.search import FailureIndex, abstain_accuracy, precision_at_k, redact

DATA = Path(__file__).resolve().parents[1] / "data"

# Cluster ids by cause (the same groups as the labelled questions use).
OOM = {"F001", "F002", "F003", "F004", "F005", "F006", "F910", "F911", "F912"}
IMAGE = {f"F{i:03d}" for i in range(7, 13)}
DATA_ACCESS = {f"F{i:03d}" for i in range(13, 19)}
DIVERGE = {f"F{i:03d}" for i in range(19, 25)}
COMM = {f"F{i:03d}" for i in range(25, 31)}
DISK = {f"F{i:03d}" for i in range(31, 37)}
PREEMPT = {f"F{i:03d}" for i in range(37, 43)}
TOKEN = {f"F{i:03d}" for i in range(43, 49)}
DRIVER = {f"F{i:03d}" for i in range(49, 55)}

# Paraphrases NOT in the provided question set (written after the map, so not
# blind, but none of their exact wording was used to build it).
HELD_OUT = [
    ("CUDA ran out of memory during the backward pass", OOM),
    ("OOM killer terminated my container", OOM),
    ("pod evicted because of memory pressure", OOM),
    ("workers stuck waiting on each other in distributed training", COMM),
    ("the loss exploded to infinity", DIVERGE),
    ("checkpoint write failed, storage quota exceeded", DISK),
    ("registry says unauthorized when fetching the docker image", IMAGE),
    ("the parquet shard path does not exist", DATA_ACCESS),
    ("spot instance got reclaimed", PREEMPT),
    ("auth token is no longer valid", TOKEN),
    ("cuDNN library incompatible with installed torch", DRIVER),
    ("how much does a large node cost per hour", set()),
    ("my job is stuck in the queue for an hour", set()),
    ("who approves budget increases", set()),
]


@pytest.fixture(scope="module")
def index():
    return FailureIndex.from_jsonl(DATA / "01b_failure_logs.jsonl")


@pytest.fixture(scope="module")
def queries():
    with open(DATA / "01c_retrieval_queries.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_labelled_questions(index, queries):
    assert precision_at_k(index, queries, 3) >= 0.95
    assert precision_at_k(index, queries, 5) >= 0.95
    assert abstain_accuracy(index, queries) == 1.0


def test_held_out_paraphrases(index):
    qs = [{"query": q, "expected_ids": sorted(ids)} for q, ids in HELD_OUT]
    p3 = precision_at_k(index, qs, 3)
    print(f"held-out P@3={p3:.2f}")
    assert p3 >= 0.8
    assert abstain_accuracy(index, qs) >= 0.66


def test_pasted_log_finds_same_cause(index):
    """Leave-one-out: each log as the query; top-3 of the others should share its fix."""
    by_id = {d.id: d for d in index.docs}
    raw = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "01b_failure_logs.jsonl", encoding="utf-8")}
    scores = []
    for doc in index.docs:
        if not doc.resolution or doc.id in ("F900", "F901"):
            continue   # no fix to compare, or the conflicting duplicate pair
        got = [r["id"] for r in index.search(raw[doc.id]["log"], k=4) if r["id"] != doc.id][:3]
        scores.append(sum(by_id[g].resolution == doc.resolution for g in got) / 3)
    mean = sum(scores) / len(scores)
    print(f"leave-one-out P@3={mean:.2f}")
    assert mean >= 0.9


def test_secrets_never_returned(index):
    results = index.search("Authorization: Bearer EXAMPLE-NOT-A-REAL-TOKEN-feed driver too old", k=10)
    for r in results:
        assert "EXAMPLE-NOT-A-REAL-TOKEN" not in json.dumps(r)
        assert "example-password-not-real" not in json.dumps(r)
    assert all("example-password" not in d.signal for d in index.docs)
    assert redact("SERVICE_PASSWORD=hunter2") == "SERVICE_PASSWORD=[REDACTED]"
    assert redact("401 Unauthorized: token expired") == "401 Unauthorized: token expired"


def test_missing_resolution_is_flagged_with_suggestion(index):
    r = next(r for r in index.search("container killed with exit code 137", k=9) if r["id"] == "F911")
    assert r["resolution"] is None
    assert "No fix" in r["note"]
    assert r["suggested_resolution"].startswith("Reduce batch size")
