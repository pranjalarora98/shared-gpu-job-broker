"""Find past failures similar to a failed job's log or a free-text question.

Pipeline:
  1. Redact secrets (bearer tokens, PASSWORD=...): some logs contain them and
     they must never be indexed or returned.
  2. Keep the signal: drop INFO/DEBUG/WARN lines (heartbeats, epochs, deprecated
     flags). The error is the line without a level prefix. Same for log queries.
  3. Bridge vocabulary: a small map of failure types, each with technical
     patterns and everyday phrasings ("disk is full" ~ "No space left on
     device", "exit code 137" ~ OOMKilled). A matched type becomes an extra
     token on both sides, weighted above plain words.
  4. Rank with BM25 (implemented here, ~20 lines) over signal lines + the
     recorded resolution text.
  5. Abstain: with no failure type matched and only weak word overlap, return
     nothing rather than unrelated failures.

Why not embeddings: 59 documents, a vocabulary gap that a small map closes,
no model download, deterministic and explainable results. The next step would
be adding a small embedding model and fusing the two rankings, which helps
phrasings the map does not cover.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

LEVEL_PREFIX = re.compile(r"^\s*(INFO|DEBUG|WARN|WARNING|TRACE)\b")
SECRETS = [
    (re.compile(r"(?i)(authorization:\s*bearer\s+)\S+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"), r"\1[REDACTED]"),
    (re.compile(r"(?i)\b(\w*(password|passwd|secret|api_key|apikey|token)\w*\s*[=:]\s*)\S+"), r"\1[REDACTED]"),
]

# Failure types: patterns are matched against lower-cased text.
CONCEPTS: dict[str, list[str]] = {
    "oom": [r"out of memory", r"\boom", r"outofmemory", r"\b137\b", r"memory (is )?(exhausted|full)",
            r"ran out of (gpu |cuda )?memory", r"\bvram\b", r"gpu memory", r"cuda memory",
            r"allocat\w* tensor", r"tried to allocate"],
    "comm": [r"\bnccl\b", r"all-?reduce", r"all reduce", r"collective", r"communicator", r"\brank\b",
             r"multi-?gpu", r"multi-?node", r"distributed", r"interconnect", r"\bhang", r"deadlock",
             r"watchdog"],
    "diverge": [r"\bnan\b", r"\binf\b", r"infinit", r"diverg", r"blew up", r"blow(s|n)? up", r"explod",
                r"gradient", r"loss (is|turned|went|became|exploded)"],
    "disk": [r"no space", r"\bdisk", r"\bfull\b", r"enospc", r"scratch", r"storage (is )?full",
             r"quota", r"100%", r"out of space"],
    "image": [r"\bimage\b", r"\bpull", r"registry", r"docker", r"back(ing)?[ -]?off"],
    "data": [r"no such file", r"filenotfound", r"file not found", r"permission", r"dataset (file|path)",
             r"training data", r"\bmount", r"missing file", r"file (is )?missing", r"cannot read",
             r"can'?t read", r"\.parquet", r"labels\.csv"],
    "preempt": [r"interrupt", r"preempt", r"termination notice", r"reclaim", r"taken back", r"\bspot\b",
                r"marked lost", r"node (was )?lost", r"heartbeat missed", r"vanish", r"disappear",
                r"will be terminated"],
    "token": [r"\btoken", r"\bjwt\b", r"autherror", r"auth service", r"credential", r"expired"],
    "driver": [r"driver", r"cudnn", r"cublas", r"undefined symbol", r"shared object", r"too old",
               r"requires cuda", r"runtime reports", r"cuda version", r"mismatch", r"incompatib"],
}
_CONCEPT_RE = {name: [re.compile(p) for p in pats] for name, pats in CONCEPTS.items()}

# Words too generic in this corpus to signal anything.
STOPWORDS = set("""
a an the and or of to in on at for from by with without is are was were be been it its this that
my our your i we you me can could should would how do does did what where when why which who
not no yes after before then than into out up down over again keeps keep says said get got
job jobs run runs running gpu gpus team teams error errors failed fail failure crashed crash
training train started start starting startup when while mid one two few some all any
""".split())

CONCEPT_WEIGHT = 3.0
MIN_LEXICAL_SCORE = 4.0     # abstain threshold when no failure type matched
K1, B = 1.5, 0.75


def redact(text: str) -> str:
    for pat, repl in SECRETS:
        text = pat.sub(repl, text)
    return text


def signal_lines(text: str) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    keep = [ln for ln in lines if not LEVEL_PREFIX.match(ln)]
    return keep or lines


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z][a-z0-9_]*", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


def concepts(text: str) -> set[str]:
    low = text.lower()
    return {name for name, pats in _CONCEPT_RE.items() if any(p.search(low) for p in pats)}


@dataclass
class Doc:
    id: str
    team: str
    signal: str          # redacted error line(s)
    resolution: str
    concepts: set
    tf: Counter
    length: int


class FailureIndex:
    def __init__(self, records: list[dict]):
        self.docs: list[Doc] = []
        for r in records:
            sig = " | ".join(signal_lines(redact(r["log"])))
            res = (r.get("resolution") or "").strip()
            cons = concepts(sig)
            tokens = tokenize(sig) + tokenize(res) + [f"type:{c}" for c in cons]
            self.docs.append(Doc(r["id"], r["team"], sig, res, cons, Counter(tokens), len(tokens)))
        self.n = len(self.docs)
        self.avg_len = sum(d.length for d in self.docs) / max(1, self.n)
        df = Counter(t for d in self.docs for t in d.tf)
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "FailureIndex":
        with open(path, encoding="utf-8") as f:
            return cls([json.loads(line) for line in f if line.strip()])

    def _bm25(self, doc: Doc, query: dict[str, float]) -> float:
        score = 0.0
        for term, weight in query.items():
            tf = doc.tf.get(term, 0)
            if not tf:
                continue
            norm = tf * (K1 + 1) / (tf + K1 * (1 - B + B * doc.length / self.avg_len))
            score += weight * self.idf.get(term, 0.0) * norm
        return score

    def search(self, text: str, k: int = 5) -> list[dict]:
        text = redact(text or "")
        if "\n" in text.strip():                 # a pasted log: keep the error lines
            text = " ".join(signal_lines(text))
        q_concepts = concepts(text)
        query: dict[str, float] = {}
        for t in tokenize(text):
            query[t] = 1.0
        for c in q_concepts:
            query[f"type:{c}"] = CONCEPT_WEIGHT
        if not query:
            return []

        scored = []
        for d in self.docs:
            s = self._bm25(d, query)
            if s <= 0:
                continue
            if q_concepts and not (q_concepts & d.concepts):
                continue                         # a different kind of failure
            if not q_concepts and s < MIN_LEXICAL_SCORE:
                continue                         # weak overlap only: abstain
            scored.append((s, d))
        scored.sort(key=lambda x: (-x[0], x[1].id))
        return [self._result(s, d) for s, d in scored[:k]]

    def _result(self, score: float, d: Doc) -> dict:
        out = {"id": d.id, "score": round(score, 3), "team": d.team, "error": d.signal,
               "failure_type": sorted(d.concepts), "resolution": d.resolution or None}
        if not d.resolution:
            out["note"] = "No fix was recorded for this failure."
            suggestion = self._suggest(d)
            if suggestion:
                out["suggested_resolution"] = suggestion
        return out

    def _suggest(self, d: Doc) -> str | None:
        """For a failure with no recorded fix, the most common fix among failures of the same type."""
        fixes = Counter(o.resolution for o in self.docs
                        if o.resolution and o.concepts and o.concepts == d.concepts)
        return fixes.most_common(1)[0][0] if fixes else None


def precision_at_k(index: FailureIndex, queries: list[dict], k: int) -> float:
    """Mean over questions that have relevant logs of |top-k ∩ expected| / k."""
    vals = []
    for q in queries:
        if not q["expected_ids"]:
            continue
        got = [r["id"] for r in index.search(q["query"], k=k)]
        vals.append(sum(1 for i in got if i in set(q["expected_ids"])) / k)
    return sum(vals) / len(vals) if vals else 0.0


def abstain_accuracy(index: FailureIndex, queries: list[dict]) -> float:
    """Share of questions with no relevant logs for which we return nothing."""
    empty = [q for q in queries if not q["expected_ids"]]
    if not empty:
        return 1.0
    return sum(1 for q in empty if not index.search(q["query"])) / len(empty)
