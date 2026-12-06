from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .engine import Broker, Config
from .models import Job, Node
from .provider import FakeProvider

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta   (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS jobs   (id TEXT PRIMARY KEY, client_key TEXT UNIQUE, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS nodes  (id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, time REAL NOT NULL,
                                   kind TEXT NOT NULL, payload TEXT NOT NULL);
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.executescript(SCHEMA)

    def save(self, b: Broker) -> None:
        meta = {
            "now": b.now, "seq": b.seq, "next_job": b.next_job,
            "launch_failures": b.launch_failures,
            "launch_blocked_until": b.launch_blocked_until,
            "stats": b.stats, "config": b.config.to_dict(), "overrun": b.overrun,
            "provider": b.provider.to_dict(),
        }
        with self.conn:
            self.conn.execute("DELETE FROM meta")
            self.conn.execute("DELETE FROM jobs")
            self.conn.execute("DELETE FROM nodes")
            self.conn.execute("DELETE FROM events")
            self.conn.executemany("INSERT INTO meta VALUES (?, ?)",
                                  [(k, json.dumps(v)) for k, v in meta.items()])
            self.conn.executemany("INSERT INTO jobs VALUES (?, ?, ?)",
                                  [(j.id, j.client_key, json.dumps(j.to_dict())) for j in b.jobs.values()])
            self.conn.executemany("INSERT INTO nodes VALUES (?, ?)",
                                  [(n.id, json.dumps(n.to_dict())) for n in b.nodes.values()])
            self.conn.executemany("INSERT INTO events VALUES (?, ?, ?, ?)",
                                  [(seq, t, kind, json.dumps(p)) for t, seq, kind, p in b.events])

    def load(self) -> Broker | None:
        meta = {k: json.loads(v) for k, v in self.conn.execute("SELECT key, value FROM meta")}
        if not meta:
            return None
        b = Broker(FakeProvider.from_dict(meta["provider"]), Config(**meta["config"]))
        b.now, b.seq, b.next_job = meta["now"], meta["seq"], meta["next_job"]
        b.launch_failures = meta["launch_failures"]
        b.launch_blocked_until = meta["launch_blocked_until"]
        b.stats = meta["stats"]
        b.overrun = meta.get("overrun", {})
        for (data,) in self.conn.execute("SELECT data FROM jobs"):
            job = Job.from_dict(json.loads(data))
            b.jobs[job.id] = job
            if job.client_key is not None:
                b.keys[job.client_key] = job.id
        for (data,) in self.conn.execute("SELECT data FROM nodes"):
            node = Node.from_dict(json.loads(data))
            b.nodes[node.id] = node
        rows = self.conn.execute("SELECT time, seq, kind, payload FROM events ORDER BY time, seq")
        b.events = [(t, seq, kind, json.loads(p)) for t, seq, kind, p in rows]
        b.rebuild_indexes()
        reconcile(b)
        return b

    def close(self) -> None:
        self.conn.close()


def reconcile(b: Broker) -> list[str]:
    orphans = sorted(b.provider.alive_node_ids() - set(b.nodes))
    for nid in orphans:
        b.provider.terminate_node(nid, b.now)
    return orphans


def open_broker(path: str | Path, config: Config | None = None,
                provider: FakeProvider | None = None) -> tuple[Broker, Store]:
    store = Store(path)
    broker = store.load() or Broker(provider or FakeProvider(), config or Config())
    broker.on_change = store.save
    store.save(broker)
    return broker, store
