"""Offline deadlines with real worker processes."""
import multiprocessing
import time

from crystal_resolver.catalog import Database
from crystal_resolver.catalog_worker import Snapshot, _write, acquire


def _fake(path, db, mode, value, limit):
    if db.id == "fast":
        record = dict(provider=db.provider, provider_url=db.url, structure_id="1",
                      attributes={"elements": ["Fe", "O"]}, resource={})
        _write(path, dict(records=[record], targets={}, reports={db.url: {"retrieved": 1}},
                          notes=[], errors={}))
    else:
        time.sleep(20)


def test_partial_deadlines(tmp_path):
    databases = [Database(k, k, k, "https://" + k) for k in ("slow", "fast", "other")]
    before = multiprocessing.active_children()
    states = acquire(tmp_path, databases, "elements", ["Fe", "O"], 10,
                     per_provider=.4, total=3, concurrency=2, target=_fake)
    assert [s["state"] for s in states] == ["timeout", "received", "timeout"]
    snap = Snapshot(tmp_path, databases, states)
    assert snap.records[0].key == "fast:1"
    assert len(snap.provider_errors) == 2
    assert multiprocessing.active_children() == before


def test_global_budget_includes_queue(tmp_path):
    databases = [Database(k, k, k, "https://" + k) for k in ("slow", "other")]
    states = acquire(tmp_path, databases, "elements", ["Fe"], 10,
                     per_provider=3, total=.2, concurrency=1, target=_fake)
    assert all(s["state"] == "global timeout" for s in states)
