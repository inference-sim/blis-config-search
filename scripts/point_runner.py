#!/usr/bin/env python3
"""Runs the points of a certify-and-escalate search within a budget (wall, processors, memory).

`Runner` is the interface the search calls: one `run(job, limits)` per point, thread-safe, returning an
`Outcome`. `SubprocessRunner` is the first implementation (the pinned `blis` as a child process, its
resident memory polled and capped, a timeout). The in-process driver of the simulator replaces it later
by implementing `run` alone. `PointStore` keeps one atomic file per evaluated point, so a killed search
resumes without repeating a point. `schedule` packs jobs, in the order given, into the processors and
memory of the budget and stops when the wall deadline cannot cover the next job.

Library code: no argument parsing, no printing.
"""
import concurrent.futures
import json
import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field

import run_blis

OK, ERROR, TIMEOUT, RSS_CAP = "ok", "error", "timeout", "rss_cap"
GIB = 1 << 30


@dataclass
class Cost:
    wall_s: float
    rss_bytes: int
    source: str = "interim-default"


@dataclass
class Job:
    key: str
    kind: str                  # "estimate" | "run"
    cost: Cost
    payload: object = None     # what the runner needs (for SubprocessRunner: (args, kwargs) of run_one)
    isolated: bool = False


@dataclass
class Limits:
    timeout_s: float
    rss_cap_bytes: int
    budget_limited: bool = False     # the timeout is what the wall budget has left, shorter than the point's own allowance


@dataclass
class Outcome:
    key: str
    kind: str
    status: str
    record: dict = None        # the run_one record
    result: dict = None        # the Result document the simulator printed
    wall_s: float = 0.0
    peak_rss: int = 0
    reason: str = ""

    def to_json(self):
        return {"key": self.key, "kind": self.kind, "status": self.status, "record": self.record,
                "result": self.result, "wall_s": self.wall_s, "peak_rss": self.peak_rss,
                "reason": self.reason}

    @staticmethod
    def from_json(d):
        return Outcome(d["key"], d["kind"], d["status"], d.get("record"), d.get("result"),
                       d.get("wall_s", 0.0), d.get("peak_rss", 0), d.get("reason", ""))


class Runner:
    """Evaluates one job. Must be safe to call from several threads. `isolates` says whether a point that
    exceeds its cap is contained (a child process) or would take the search down with it."""
    isolates = True

    def run(self, job, limits):
        raise NotImplementedError


def rss_of(pid):
    """Resident bytes of a process, 0 when it is gone. `ps` is portable across macOS and Linux."""
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True,
                             timeout=5).stdout.strip()
        return int(out) * 1024 if out else 0
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0


def run_capped(cmd, timeout_s, rss_cap, env=None, poll_s=0.05):
    """Run `cmd`, kill it past `timeout_s` or `rss_cap` resident bytes.
    Returns (stdout, stderr, returncode, status, peak_rss, wall_s)."""
    t0 = time.time()
    with tempfile.TemporaryFile("w+") as so, tempfile.TemporaryFile("w+") as se:
        p = subprocess.Popen(cmd, stdout=so, stderr=se, text=True, env=env)
        peak, status = 0, OK
        while p.poll() is None:
            peak = max(peak, rss_of(p.pid))
            if rss_cap and peak > rss_cap:
                status = RSS_CAP
            elif time.time() - t0 > timeout_s:
                status = TIMEOUT
            if status != OK:
                p.kill()
                break
            time.sleep(poll_s)
        p.wait()
        so.seek(0), se.seek(0)
        out, err = so.read(), se.read()
    if status == TIMEOUT:
        err = "timeout"
    elif status == RSS_CAP:
        err = f"rss cap exceeded ({peak} > {rss_cap} bytes)"
    elif p.returncode != 0:
        status = ERROR
    return out, err, p.returncode, status, peak, time.time() - t0


class SubprocessRunner(Runner):
    """`blis run`/`blis estimate` as a child process through run_blis.run_one. The payload of a job is
    (args, kwargs) for run_one; `kwargs` carry the scenario's own settings."""

    def run(self, job, limits):
        args, kw = job.payload
        seen = {}

        def execute(cmd, timeout, env):
            out, err, rc, status, peak, wall = run_capped(cmd, limits.timeout_s, limits.rss_cap_bytes, env)
            seen.update(stdout=out, status=status, peak=peak, wall=wall)
            return out, err, rc

        rec = run_blis.run_one(*args, **{**kw, "verb": job.kind, "execute": execute})
        status = seen.get("status") or ERROR          # run_one refused before starting the child
        if status == OK and rec.get("error"):
            status = ERROR
        doc = run_blis._result_doc(seen["stdout"]) if seen.get("stdout") and status == OK else None
        return Outcome(job.key, job.kind, status, rec, doc, seen.get("wall", 0.0), seen.get("peak", 0),
                       rec.get("error") or "")


class PointStore:
    """One JSON file per (point, kind), written atomically; what exists is what is done."""

    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _path(self, key, kind):
        return os.path.join(self.root, f"{key}.{kind}.json")

    def get(self, key, kind):
        try:
            with open(self._path(key, kind), encoding="utf-8") as f:
                return Outcome.from_json(json.load(f))
        except (OSError, ValueError):
            return None

    def put(self, out):
        fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(out.to_json(), f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self._path(out.key, out.kind))


@dataclass
class Budget:
    """Wall seconds left (a shared clock), processors and resident bytes of the budget."""
    wall_s: float
    processors: int
    memory_bytes: int
    clock: object = time.time
    started: float = field(default=None)

    def __post_init__(self):
        self.started = self.clock()

    def remaining(self):
        return self.wall_s - (self.clock() - self.started)


def schedule(jobs, runner, store, budget, per_point_timeout=600.0, on_done=None):
    """Run `jobs` in order, `processors` at a time with the sum of predicted resident bytes within the
    memory budget; a job whose cost is isolated (large or slow) runs alone. Skips jobs the store holds.
    A job that hits its timeout or cap is retried once, alone, under the whole memory budget.
    Stops dispatching at the first job the remaining wall time cannot cover. Returns (outcomes, stopped)
    where `stopped` is the reason dispatch ended early ("" when every job was dispatched)."""
    outcomes, pending = [], list(jobs)
    done_lock = threading.Lock()
    inflight = {}                    # future -> job
    stopped = ""

    def limits_for(job, retry):
        cap = budget.memory_bytes if (retry or job.isolated) else max(2 * job.cost.rss_bytes, GIB)
        own = per_point_timeout if (retry or job.isolated) else max(10 * job.cost.wall_s, 30.0)
        left = budget.remaining()
        return Limits(max(0.0, min(own, left)), min(cap, budget.memory_bytes), left < own)

    def work(job, retry):
        lim = limits_for(job, retry)
        out = runner.run(job, lim)
        if out.status in (TIMEOUT, RSS_CAP) and not retry and budget.remaining() > 0:
            job.isolated = True
            lim = limits_for(job, True)
            out = runner.run(job, lim)
        if out.status == TIMEOUT and lim.budget_limited:
            # Cut off by the end of the wall budget, not by the point's own allowance: the point is unfinished,
            # not slow, so nothing is stored and a search resumed with a wall to spend runs it again.
            nonlocal stopped
            stopped = "wall"
        elif out.status == OK or out.status in (TIMEOUT, RSS_CAP, ERROR):
            store.put(out)
        with done_lock:
            outcomes.append(out)
        if on_done:
            on_done(out)
        return out

    def used():
        return sum(j.cost.rss_bytes for j in inflight.values())

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, budget.processors))
    try:
        i = 0
        while i < len(pending) or inflight:
            while i < len(pending):
                job = pending[i]
                if store.get(job.key, job.kind) is not None:
                    i += 1
                    continue
                if budget.remaining() < job.cost.wall_s:
                    stopped = "wall"
                    i = len(pending)
                    break
                alone = job.isolated or job.cost.rss_bytes > budget.memory_bytes // 2
                if len(inflight) >= budget.processors or (alone and inflight) or \
                        (inflight and used() + job.cost.rss_bytes > budget.memory_bytes) or \
                        (inflight and any(j.isolated or j.cost.rss_bytes > budget.memory_bytes // 2
                                          for j in inflight.values())):
                    break
                job.isolated = job.isolated or alone
                inflight[ex.submit(work, job, False)] = job
                i += 1
            if not inflight:
                continue
            fin, _ = concurrent.futures.wait(inflight, return_when=concurrent.futures.FIRST_COMPLETED)
            for f in fin:
                inflight.pop(f)
                f.result()
    finally:
        ex.shutdown(wait=True)
    return outcomes, stopped
