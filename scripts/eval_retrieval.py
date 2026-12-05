"""Evaluate failure search on data/01c_retrieval_queries.jsonl.

Usage:  python scripts/eval_retrieval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retrieval.search import FailureIndex, abstain_accuracy, precision_at_k  # noqa: E402


def main() -> None:
    index = FailureIndex.from_jsonl(ROOT / "data" / "01b_failure_logs.jsonl")
    with open(ROOT / "data" / "01c_retrieval_queries.jsonl", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f if line.strip()]

    for q in queries:
        got = [r["id"] for r in index.search(q["query"], k=5)]
        exp = set(q["expected_ids"])
        if exp:
            hits = sum(1 for i in got if i in exp)
            mark = f"{hits}/5"
        else:
            mark = "ok (empty)" if not got else "WRONG (should be empty)"
        print(f"{q['qid']} {mark:24s} {q['query'][:55]:55s} -> {got}")

    p3 = precision_at_k(index, queries, 3)
    p5 = precision_at_k(index, queries, 5)
    ab = abstain_accuracy(index, queries)
    print(f"\nP@3 = {p3:.3f}   P@5 = {p5:.3f}   "
          f"(over {sum(1 for q in queries if q['expected_ids'])} questions with relevant logs)")
    print(f"Abstain accuracy on {sum(1 for q in queries if not q['expected_ids'])} "
          f"no-answer questions = {ab:.3f}")


if __name__ == "__main__":
    main()
