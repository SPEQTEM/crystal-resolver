"""Isolated POSIX catalogue worker. One process group per dashboard task."""
from __future__ import annotations

import json
import multiprocessing
import os
import signal
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .catalog import Database, discover_databases, resolve_catalog
from .cod import canonicalize_cod_records
from .models import CandidateRecord
from .search import COD_BASE_URL, OptimadeSearch, elements_filter, optimade_formula


def _write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _provider(path, db, mode, value, limit):
    signal.signal(signal.SIGALRM, signal.SIG_IGN)
    # COD's OPTIMADE endpoint answers in ~6-8 s when reachable, but the
    # university egress intermittently resets the TLS handshake, so retry:
    # 4 attempts x 8 s ~= 32 s, within COD's 36 s per-provider budget (see acquire).
    search = OptimadeSearch(database_urls=(db.url,), max_results_per_provider=limit,
                            http_timeout=8 if db.provider == "cod" else 12,
                            max_attempts=4 if db.provider == "cod" else 2, request_origin=True)
    try:
        method = search.search_formula if mode == "formula" else search.search_elements
        _, records = method(value)
        targets = {}

        def save():
            _write(path, dict(records=[asdict(r) for r in records], targets=targets,
                              reports=search.provider_reports, errors=search.provider_errors,
                              notes=search.provider_notes))

        # Keep the first response even if fetching a preferred COD entry stalls.
        save()
        if search.provider_errors:
            path.with_suffix(".failed").touch()
        if db.provider == "cod" and records:
            def lookup(key):
                record = search.fetch_cod_by_id(key)
                if record:
                    targets[key] = asdict(record)
                return record

            canonicalize_cod_records(records, fetch_cod_by_id=lookup)
            save()
    except (Exception, SystemExit) as exc:
        _write(path.with_suffix(".error"), f"{type(exc).__name__}: {exc}")


def _native(path, mode, value, limit, prior):
    signal.signal(signal.SIGALRM, signal.SIG_IGN)
    try:
        from .native_cod import recover
        recover(mode, value, limit, prior, lambda data: _write(path, data))
    except (Exception, SystemExit) as exc:
        _write(path.with_suffix(".error"), f"{prior} | COD native: {type(exc).__name__}: {exc}")


def acquire(root, databases, mode, value, limit, *, per_provider=30, total=90,
            concurrency=8, target=_provider):
    """Run only in the dedicated single-threaded worker. Deadlines include retries."""
    ctx = multiprocessing.get_context("fork")
    deadline = time.monotonic() + total
    states = [{"name": d.name, "state": "queued"} for d in databases]
    waiting = list(range(len(databases)))
    active = {}
    cod_cutoffs = {}
    changed = True
    try:
        while waiting or active:
            while waiting and len(active) < concurrency and time.monotonic() < deadline:
                i = waiting.pop(0)
                proc = ctx.Process(target=target, args=(root / str(i), databases[i], mode, value, limit))
                cod = target is _provider and databases[i].provider == "cod"
                budget = 36 if cod else per_provider
                end = time.monotonic() + budget
                if cod:
                    # result.php answers in ~10 s from the workstation (measured);
                    # leave the rest of COD's budget for the native API.
                    cod_cutoffs[i] = time.monotonic() + min(30, budget - 6)
                proc.start()
                active[i] = proc, end
                states[i]["state"] = "running"
                changed = True
            if time.monotonic() >= deadline:
                for i in waiting:
                    states[i]["state"] = "global timeout"
                waiting.clear()
                changed = True
            for i, (proc, end) in list(active.items()):
                path = root / str(i)
                # Reserve part of COD's existing budget for the independent native API.
                now = time.monotonic()
                if i in cod_cutoffs and now < min(deadline, end) and (
                    not proc.is_alive() or now >= cod_cutoffs[i]
                ):
                    del cod_cutoffs[i]
                    data = json.loads(path.read_text()) if path.exists() else {}
                    primary = path.with_suffix(".error")
                    if not data.get("records") and (not data or data.get("errors") or primary.exists()):
                        if proc.is_alive():
                            proc.kill()
                        proc.join()
                        prior = (json.loads(primary.read_text()) if primary.exists() else
                                 data.get("errors", {}).get(COD_BASE_URL) or "OPTIMADE timeout or unavailable")
                        primary.unlink(missing_ok=True)
                        path.with_suffix(".failed").unlink(missing_ok=True)
                        proc = ctx.Process(target=_native, args=(path, mode, value, limit, prior))
                        proc.start()
                        active[i] = proc, end
                        states[i]["state"] = "native COD"
                        changed = True
                        continue
                if proc.is_alive():
                    if time.monotonic() < min(deadline, end):
                        continue
                    proc.kill()
                    state = "global timeout" if deadline <= end else "timeout"
                else:
                    state = "received" if path.exists() and not proc.exitcode else "failed"
                    if state == "received" and path.with_suffix(".failed").exists():
                        state = "failed"
                proc.join()
                del active[i]
                if path.with_suffix(".error").exists():
                    state = "failed"
                states[i]["state"] = state
                changed = True
            if changed:
                _write(root / "progress", {"phase": "Retrieving structures", "providers": states})
                changed = False
            if active:
                time.sleep(.05)
    finally:
        for proc, _ in active.values():
            if proc.is_alive():
                proc.kill()
            proc.join()
    return states


class Snapshot(OptimadeSearch):
    """Replay retrieved records through the existing resolver, with no further I/O."""

    def __init__(self, root, databases, states):
        super().__init__()
        self.records = []
        self.targets = {}
        for i, (db, status) in enumerate(zip(databases, states)):
            path = root / str(i)
            url = COD_BASE_URL if db.provider == "cod" else db.url
            if path.exists():
                data = json.loads(path.read_text())
                self.records.extend(CandidateRecord(**r) for r in data["records"])
                self.targets.update(data["targets"])
                self.provider_reports.update(data["reports"])
                self.provider_errors.update(data["errors"])
                self.provider_notes.extend(data["notes"])
            if status["state"] != "received":
                error = path.with_suffix(".error")
                reason = json.loads(error.read_text()) if error.exists() else status["state"]
                reason = self.provider_errors.setdefault(url, reason)
                report = self.provider_reports.setdefault(url, {"retrieved": 0})
                report.update(error=reason, possibly_truncated=True)
            if url in self.provider_errors:
                status["state"] = "failed" if status["state"] == "received" else status["state"]

    def search_formula(self, formula):
        return optimade_formula(formula), self.records

    def search_elements(self, elements):
        return elements_filter(elements), self.records

    def fetch_cod_by_id(self, structure_id):
        data = self.targets.get(structure_id)
        return CandidateRecord(**data) if data else None


def run(root, request):
    if request["kind"] == "discovery":
        return discover_databases(), []
    databases = [Database(**d) for d in request["databases"]]
    mode, query, limit = request["mode"], request["query"], request["limit"]
    value = query.strip()
    if mode == "elements":
        from .catalog import parse_elements
        value = parse_elements(query)
    elif mode == "formula":
        optimade_formula(value)
    else:
        raise ValueError("Unsupported search mode.")
    states = acquire(root, databases, mode, value, limit)
    search = Snapshot(root, databases, states)
    _write(root / "progress", {"phase": "Clustering structures", "providers": states})
    result, summary = resolve_catalog(query, mode, databases, max_results_per_provider=limit,
                                      search=search)
    return summary, [asdict(c) for c in result.canonical_candidates]


def _stop(signum, frame):
    raise InterruptedError("Catalogue job stopped")


def _watch_parent(signum, frame):
    if os.getppid() != int(sys.argv[2]):
        os.killpg(os.getpgrp(), signal.SIGKILL)
    signal.alarm(2)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    try:
        if os.getpgrp() != os.getpid():
            raise RuntimeError("Run the catalogue worker in its own session")
        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGALRM, _watch_parent)
        signal.alarm(2)
        result = run(directory, json.loads((directory / "input").read_text()))
        # Stop the watchdog before interpreter shutdown: a pending alarm firing
        # after CPython resets handlers to SIG_DFL would kill us with SIGALRM (-14).
        signal.alarm(0)
        _write(directory / "result", result)
    except (Exception, SystemExit) as exc:
        signal.alarm(0)
        if isinstance(exc, InterruptedError):
            sys.exit(130)
        _write(directory / "error", f"{type(exc).__name__}: {exc}")
        raise
