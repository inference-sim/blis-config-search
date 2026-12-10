#!/usr/bin/env python3
"""Certify and escalate: the search of paper section 5.1, as one command with resumable stages.

  estimate    every point by `blis estimate`
  calibrate   a seeded random sample of points per regime, run, gives each regime's error bound eps
  certify_off every point more than 2 eps behind the estimate's front is off the run's front (the band theorem)
  run_band    the band, run inside out by the width at which each point enters, in batches that fit the budget
  certify     every point read with run values in the band and estimates elsewhere; the margin must exceed the
              separating-error bound, plus the point's eps where only estimated
  run_open    points left open only by the estimate's error are run and read again
  escalate    the points still open, in order, up to the allowance (optionally revealed by an oracle)

Everything the search knows is in ledger.json, rewritten after every stage; the points' own outputs are in
points/ (one file each), so a killed search resumes by running the same command again.
INTERIM: the pairs' certification is computed here from the values, with the bound `blis front` reports; the
simulator's per-point certification replaces it. The cost of a run is read from what `blis estimate` states
today (decode steps, requests) with a conservative default; the simulator's scheduling statement replaces it.

Usage: python3 -I scripts/certify_search.py experiments/<name>.yaml --blis ./blis --catalog C --registry R \\
         --out DIR --wall 2h --processors 4 --memory 24GiB --allowance 5
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certify_band as band  # noqa: E402
import point_runner as pr  # noqa: E402
import run_blis  # noqa: E402

LEDGER_VERSION = 1
GIB = pr.GIB
M_X, M_TPOT, M_TTFT = "total_tokens_per_second_per_gpu", "tpot_p90_ms", "ttft_p90_ms"
STAGES = ["estimate", "calibrate", "certify_off", "run_band", "certify", "run_open", "escalate"]

# Interim cost model: what the estimate states today, and a conservative default where it states nothing.
DEFAULT_COSTS = {"estimate": (5.0, 1 * GIB), "run_s_per_step": 1e-4, "run_floor_s": 1.0,
                 "run_rss": 2 * GIB, "timed_run_s": 60.0, "timed_run_rss": 4 * GIB}
LEARN_MIN = 3


# ----------------------------------------------------------------------------- reading a Result

def values_of(doc):
    """[log throughput per GPU, log interactivity, -log TTFT] from a Result's cluster figures, or None."""
    try:
        m = doc["metrics"]
        got = []
        for mid in (M_X, M_TPOT, M_TTFT):
            f = m[mid]
            if f.get("scope", "cluster") != "cluster" or not f["value"] > 0 or math.isinf(f["value"]):
                return None
            got.append(float(f["value"]))
    except (KeyError, TypeError):
        return None
    return [math.log(got[0]), math.log(1000.0 / got[1]), -math.log(got[2])]


def figures_of(v):
    """The registry figures of log values (the inverse of values_of)."""
    return {M_X: math.exp(v[0]), M_TPOT: 1000.0 / math.exp(v[1]), M_TTFT: math.exp(-v[2])}


def regime_of(doc):
    """The estimate's own name for the regime that answered, with its counts replaced so that points that
    differ only in a number of clients or instances share one regime."""
    ev = (doc or {}).get("evaluator") or {}
    return f"{ev.get('form', '?')}: " + re.sub(r"\d+(\.\d+)?", "N", ev.get("regime") or "unstated")


def steps_of(doc):
    ev = (doc or {}).get("evaluator") or {}
    s = (ev.get("summary") or {}).get("decode_step_intervals")
    if s:
        return float(s)
    st = ev.get("statistics") or {}
    if st.get("requests") and st.get("output_mean"):
        return float(st["requests"]) * float(st["output_mean"])
    return None


def point_key(config):
    """The name of a point: a hash of its configuration, in which a router-config file is named by its content and
    base name, not its path, so the same case expanded into another directory (a resume, a copy) names the same points."""
    c = dict(config)
    rc = c.get("router_config")
    if isinstance(rc, str) and os.path.isfile(rc):
        with open(rc, "rb") as f:
            c["router_config"] = {"file": os.path.basename(rc), "sha256": hashlib.sha256(f.read()).hexdigest()}
    return run_blis._config_hash(c)


def parse_duration(s):
    m = re.fullmatch(r"\s*([\d.]+)\s*(s|m|h)?\s*", str(s))
    if not m:
        raise ValueError(f"not a duration: {s!r}")
    return float(m.group(1)) * {"s": 1, "m": 60, "h": 3600, None: 1}[m.group(2)]


def parse_bytes(s):
    m = re.fullmatch(r"\s*([\d.]+)\s*(B|KiB|MiB|GiB|TiB)?\s*", str(s))
    if not m:
        raise ValueError(f"not a size: {s!r}")
    return int(float(m.group(1)) * {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30, "TiB": 1 << 40,
                                    None: 1}[m.group(2)])


# ----------------------------------------------------------------------------- points, front reader, oracle

class PointSpec:
    """One point of the case: key (unique), the labels a report row carries, and the runner's payload."""

    def __init__(self, key, label="", variant="", sweep="", concurrency=None, config=None, payload=None):
        self.key, self.label, self.variant, self.sweep = key, label, variant, sweep
        self.concurrency, self.config, self.payload = concurrency, config or {}, payload


class BlisFront:
    """The separating-error bound of the decision stage, read from `blis front` on the run Results.
    INTERIM: the simulator's per-point certification (a status per point) replaces the pair rule used here."""

    def __init__(self, blis, artifact=None, front="XIT"):
        self.blis, self.artifact, self.front = blis, artifact, front

    def bound(self, docs):
        """(bound or None, info). `docs` maps point key -> Result document of a run."""
        if not docs:
            return None, {"available": False, "reason": "no run Results to read"}
        with tempfile.TemporaryDirectory() as d:
            files = []
            for k, doc in sorted(docs.items()):
                p = os.path.join(d, f"{k}.json")
                with open(p, "w", encoding="utf-8") as f:
                    json.dump({**doc, "name": k}, f)
                files.append(p)
            cmd = [self.blis, "front", "--front", self.front] + (["--artifact", self.artifact] if self.artifact else []) + files
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            except (OSError, subprocess.TimeoutExpired) as e:
                return None, {"available": False, "reason": f"blis front: {e}"}
        if p.returncode != 0:
            lines = [ln for ln in p.stderr.splitlines() if ln.strip()]
            return None, {"available": False, "reason": "blis front: " + (lines[-1] if lines else f"exit {p.returncode}")}
        try:
            c = json.loads(p.stdout)["certification"]
            f = c["fronts"][self.front]
            return f["bound"], {"available": f["bound"] is not None, "alpha": c.get("alpha"),
                                "training_pairs": f.get("training_pairs"), "front": self.front,
                                "source": "blis front (bound only; pair rule interim, computed here)"}
        except (KeyError, TypeError, ValueError) as e:
            return None, {"available": False, "reason": f"blis front printed no certification: {e}"}


class Oracle:
    """Level 3 replayed from benchmark data: {key: {total_tokens_per_second_per_gpu, tpot_p90_ms,
    ttft_p90_ms}}. A point it holds is revealed on request and counts against the allowance."""

    def __init__(self, table):
        self.table = table

    @staticmethod
    def load(path):
        with open(path, encoding="utf-8") as f:
            return Oracle(json.load(f))

    def measure(self, key):
        r = self.table.get(key)
        if not r:
            return None
        return [math.log(r[M_X]), math.log(1000.0 / r[M_TPOT]), -math.log(r[M_TTFT])]


# ----------------------------------------------------------------------------- the search

class Search:
    def __init__(self, points, runner, out_dir, wall_s, processors, memory_bytes, allowance=0,
                 mode="guaranteed", quantile=0.9, calibration_points=3, seed=0, order="inside-out",
                 order_hook=None, tau=0.0, front_reader=None, oracle=None, clock=time.time,
                 per_point_timeout=600.0, meta=None):
        if mode not in ("guaranteed", "adaptive"):
            raise ValueError("mode is guaranteed or adaptive")
        if order not in ("inside-out", "hook") or (order == "hook" and order_hook is None):
            raise ValueError("order is inside-out, or hook with an order function")
        self.points = {p.key: p for p in points}
        if len(self.points) != len(points):
            raise ValueError("two points share a key")
        self.runner, self.out_dir, self.clock = runner, out_dir, clock
        self.wall_s, self.processors, self.memory = wall_s, processors, memory_bytes
        self.allowance, self.mode, self.quantile = allowance, mode, quantile
        self.calib_n, self.seed, self.order, self.order_hook = calibration_points, seed, order, order_hook
        self.tau, self.front_reader, self.oracle = tau, front_reader, oracle
        self.per_point_timeout, self.meta = per_point_timeout, meta or {}
        os.makedirs(out_dir, exist_ok=True)
        self.store = pr.PointStore(os.path.join(out_dir, "points"))
        self.ledger_path = os.path.join(out_dir, "ledger.json")
        prior = self._read_ledger()
        self.spent_before = (prior.get("spent") or {}).get("wall_s", 0.0)
        self.stage_log, self.calibration, self.widened = [], {}, {}
        self.bound, self.bound_info = None, {"available": False, "reason": "not read yet"}
        self.measured, self.revealed = {}, []
        self.budget = pr.Budget(max(0.0, wall_s - self.spent_before), processors, memory_bytes, clock)
        self.learned = {"runs": 0, "s_per_step": 0.0, "rss": 0}
        self.stopped, self.state = "", {}
        self.entries, self.eps, self.lam, self.complete = {}, {}, 0.0, False
        self.status = {k: self._blank(k) for k in self.points}
        self.escalate_list, self.open_unlisted, self.open_ranked = [], 0, []
        self.theorem_off = set()      # points step 2 certified off, while the eps they were certified under holds

    # -- files
    def _read_ledger(self):
        try:
            with open(self.ledger_path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def _blank(self, k):
        return {"status": "open", "level": None, "margin": None, "reason": "", "vs_run": "open"}

    # -- evaluation access
    def est(self, k):
        o = self.store.get(k, "estimate")
        return o if o and o.status == pr.OK and values_of(o.result) else None

    def run_out(self, k):
        o = self.store.get(k, "run")
        return o if o and o.status == pr.OK and values_of(o.result) else None

    def est_v(self, k):
        o = self.est(k)
        return values_of(o.result) if o else None

    def run_v(self, k):
        o = self.run_out(k)
        return values_of(o.result) if o else None

    def regime(self, k):
        o = self.est(k)
        return regime_of(o.result) if o else None

    def attempted_run(self, k):
        return self.store.get(k, "run") is not None

    # -- the cost model (interim)
    def cost(self, k, kind):
        d = DEFAULT_COSTS
        if kind == "estimate":
            return pr.Cost(*d["estimate"])
        o = self.est(k)
        steps = steps_of(o.result) if o else None
        timed = o is not None and (o.result.get("evaluator") or {}).get("form") == "timed"
        if steps and not timed:
            wall, src = max(d["run_floor_s"], steps * d["run_s_per_step"]), "interim-default: steps stated by the estimate"
        else:
            wall, src = d["timed_run_s"], "interim-default: conservative (no step count stated)"
        rss = d["timed_run_rss"] if timed else d["run_rss"]
        if self.learned["runs"] >= LEARN_MIN:
            if steps and self.learned["s_per_step"]:
                wall, src = max(d["run_floor_s"] * 0.1, steps * self.learned["s_per_step"]), "learned: worst seen"
            rss = self.learned["rss"] or rss
        return pr.Cost(wall, int(rss), src)

    def _learn(self, out):
        if out.kind != "run" or out.status != pr.OK:
            return
        steps = steps_of(self.est(out.key).result) if self.est(out.key) else None
        L = self.learned
        L["runs"] += 1
        if steps and out.wall_s:
            L["s_per_step"] = max(L["s_per_step"], 1.5 * out.wall_s / steps)
        L["rss"] = max(L["rss"], int(1.5 * out.peak_rss))

    def _jobs(self, keys, kind):
        return [pr.Job(k, kind, self.cost(k, kind), self.points[k].payload) for k in keys]

    def _schedule(self, jobs):
        outs, stopped = pr.schedule(jobs, self.runner, self.store, self.budget, self.per_point_timeout,
                                    on_done=self._learn)
        if stopped:
            self.stopped = stopped
        return outs

    # -- eps per regime, from (estimate, run) pairs
    def errors(self, only=None):
        by = {}
        for k in (self.points if only is None else only):
            e, r = self.est_v(k), self.run_v(k)
            if e and r:
                by.setdefault(self.regime(k), []).append([abs(e[i] - r[i]) for i in range(3)])
        return by

    def eps_of(self, errs=None):
        out = {}
        for reg, rows in (errs or self.errors()).items():
            n = len(rows)
            vec = []
            for i in range(3):
                col = sorted(r[i] for r in rows)
                vec.append(col[-1] if self.mode == "guaranteed" else col[max(0, math.ceil(self.quantile * n) - 1)])
            out[reg] = vec
        return out

    def eps_for(self, k):
        return self.eps.get(self.regime(k), [math.inf] * 3)

    # -- band
    def band_points(self):
        # A point with no estimate cannot be put behind the estimate's front: it enters the band at width 0 and is run.
        keys = sorted(self.points)
        pts = [{"v": self.est_v(k), "eps": self.eps_for(k)} for k in keys]
        return keys, pts

    def compute_band(self):
        keys, pts = self.band_points()
        ent = band.entry(pts, self.tau)
        self.entries = dict(zip(keys, ent))
        ran = [self.run_v(k) is not None for k in keys]
        self.lam, self.complete = band.lam_reached(ent, ran)
        return keys, pts

    # -- stages
    def stage(self, name, fn):
        t0 = self.clock()
        fn()
        self.stage_log.append({"stage": name, "wall_s": round(self.clock() - t0, 3), "stopped": self.stopped})
        self.write_ledger(name)

    def run(self, stop_after=None):
        self.stage_log = []
        seq = [("estimate", self.s_estimate), ("calibrate", self.s_calibrate), ("certify_off", self.s_certify_off),
               ("run_band", self.s_run_band), ("certify", self.s_certify), ("run_open", self.s_run_open),
               ("escalate", self.s_escalate)]
        for name, fn in seq:
            self.stage(name, fn)
            if stop_after == name:
                break
        return self.ledger(stage=name)

    def s_estimate(self):
        self._schedule(self._jobs(sorted(self.points), "estimate"))
        for k in self.points:
            if not self.est(k):
                o = self.store.get(k, "estimate")
                self.status[k]["reason"] = f"no estimate: {o.reason or o.status}" if o else "estimate not run"

    def s_calibrate(self):
        by = {}
        for k in sorted(self.points):
            if self.est(k):
                by.setdefault(self.regime(k), []).append(k)
        picked = []
        for reg in sorted(by):
            ks = by[reg]
            rng = random.Random(f"{self.seed}:{reg}")
            chosen = sorted(rng.sample(ks, min(self.calib_n, len(ks))))
            self.calibration[reg] = {"points": chosen, "count": len(ks)}
            picked += chosen
        self._schedule(self._jobs(picked, "run"))
        # eps at step 2 is the calibration sample's alone, so that a finished search read again certifies the same points.
        self.eps = self.eps_of(self.errors(only=picked))
        for reg, c in self.calibration.items():
            n = sum(1 for k in c["points"] if self.run_v(k))
            c.update(n=n, bound_probability=None if not n else ((1.0 / (n + 1)) if c["count"] > n else 0.0),
                     eps=self.eps.get(reg), mode=self.mode)

    def s_certify_off(self):
        keys, _ = self.compute_band()
        self.theorem_off = set()
        for k in keys:
            if self.entries[k] > 1.0:
                self.theorem_off.add(k)
                self.status[k].update(status="off", level="estimate", vs_run="off",
                                      margin=None, reason="more than 2 eps behind the estimate's front (band theorem)")

    def ordered_candidates(self):
        cands = [k for k in self.entries if self.entries[k] <= 1.0 and not self.attempted_run(k)]
        if self.order == "inside-out":
            return sorted(cands, key=lambda k: (self.entries[k], k))
        info = [{"key": k, "entry": self.entries[k], "v": self.est_v(k), "regime": self.regime(k),
                 "cost": self.cost(k, "run")} for k in cands]
        got = list(self.order_hook(info, self))
        if sorted(got) != sorted(cands):
            raise ValueError("the order hook must return every candidate once")
        return got

    def s_run_band(self):
        batch = max(4 * self.processors, 4)
        self.eps = self.eps_of()          # every run so far (a search resumed holds its earlier band runs)
        while not self.stopped:
            self.compute_band()
            todo = self.ordered_candidates()
            if not todo:
                break
            before = self.eps
            n0 = len(self.errors_flat())
            self._schedule(self._jobs(todo[:batch], "run"))
            self.eps = self.eps_of()
            for reg, vec in self.eps.items():
                if reg in before and any(vec[i] > before[reg][i] for i in range(3)):
                    self.widened[reg] = self.widened.get(reg, 0) + 1
            if len(self.errors_flat()) == n0 and not self.stopped:
                break
        self.compute_band()
        for k in sorted(self.theorem_off):
            if self.entries[k] <= 1.0:
                # A run exceeded its regime's eps and widened the band over this point: its certificate no longer holds.
                self.theorem_off.discard(k)
                self.status[k].update(status="open", level=None, margin=None, vs_run="open",
                                      reason="the regime's eps widened over this point after it was certified off")
        for k in self.entries:
            if self.status[k]["status"] == "open" and self.run_v(k) is not None:
                self.status[k]["vs_run"] = "in band"

    def errors_flat(self):
        return [r for rows in self.errors().values() for r in rows]

    # -- the reading of every point
    def reading(self):
        """Per point: value, error bound of the value (zero where run or measured), and the kind."""
        out = {}
        for k in self.points:
            if k in self.measured:
                out[k] = {"v": self.measured[k], "e": [0.0] * 3, "kind": "measurement"}
            elif self.run_v(k):
                out[k] = {"v": self.run_v(k), "e": [0.0] * 3, "kind": "run"}
            elif self.est_v(k):
                out[k] = {"v": self.est_v(k), "e": self.eps_for(k), "kind": "estimate"}
        return out

    def _pair_bound(self, a, b):
        if a["kind"] == "measurement" and b["kind"] == "measurement":
            return 0.0
        return math.inf if self.bound is None else self.bound

    def certify(self):
        """The reading of step 4 for every point. Returns {key: info} with status on, off or open, the margin
        above the bound, whether the point is predicted on the front, and why it is open."""
        rd = self.reading()
        keys = sorted(rd)
        res = {}
        for x in keys:
            X = rd[x]
            off_margin, on, predicted_on, deficit, est_limited, finite_b = None, True, True, math.inf, True, True
            blockers = set()
            for q in keys:
                if q == x:
                    continue
                Q = rd[q]
                dom = band.dominates(Q["v"], X["v"], self.tau)
                b = self._pair_bound(Q, X)
                finite_b = finite_b and b != math.inf
                m = band.pair_margin(Q, X, self.tau, dom)
                if dom:
                    predicted_on = False
                if m > b:
                    if dom:
                        off_margin = m - b if off_margin is None else max(off_margin, m - b)
                    else:
                        deficit = min(deficit, m - b) if deficit != math.inf else m - b
                    continue
                on = False
                deficit = min(deficit, m - b) if deficit != math.inf else m - b
                # would a run settle it? the pair with both members' error at zero
                Z = {"v": X["v"], "e": [0.0] * 3}
                P = {"v": Q["v"], "e": [0.0] * 3}
                if band.pair_margin(P, Z, self.tau, dom) > b and (X["kind"] == "estimate" or Q["kind"] == "estimate"):
                    blockers |= {z for z, R in ((x, X), (q, Q)) if R["kind"] == "estimate"}
                else:
                    est_limited = False
            if off_margin is not None:
                res[x] = {"status": "off", "margin": off_margin, "predicted_on": False, "limited": False, "blockers": set()}
            elif on and finite_b:
                res[x] = {"status": "on", "margin": None if deficit == math.inf else deficit, "predicted_on": True,
                          "limited": False, "blockers": set()}
            else:
                res[x] = {"status": "open", "margin": None if deficit == math.inf else deficit,
                          "predicted_on": predicted_on, "limited": bool(blockers) and est_limited,
                          "blockers": blockers}
        return res, rd

    def s_certify(self):
        self.read_bound()
        self.apply_reading()

    def read_bound(self):
        docs = {k: self.run_out(k).result for k in self.points if self.run_out(k)}
        if self.front_reader is not None:
            self.bound, self.bound_info = self.front_reader.bound(docs)
        else:
            self.bound, self.bound_info = None, {"available": False, "reason": "no front reader given"}

    def apply_reading(self):
        self.reading_result, self.rd = self.certify()
        for k, r in self.reading_result.items():
            if self.bound is None and r["status"] == "open":
                continue              # nothing is read against measurement; step 2's findings stand
            s = self.status[k]
            if k in self.theorem_off and r["status"] == "open":
                continue              # step 2's finding is a theorem; a coarser reading cannot reopen it
            lvl = self.rd[k]["kind"]
            s.update(status={"on": "on", "off": "off", "open": "open"}[r["status"]], margin=r["margin"],
                     level=(lvl if r["status"] != "open" else None),
                     vs_run=s["vs_run"] if r["status"] == "open" else "settled",
                     reason="" if r["status"] != "open" else
                     ("open only by the estimate's error" if r["limited"] else "open: the bound is not exceeded"))

    def s_run_open(self):
        if self.bound is None:
            return
        while not self.stopped:
            want = sorted({z for r in self.reading_result.values() if r["status"] == "open" and r["limited"]
                           for z in r["blockers"] if not self.attempted_run(z)},
                          key=lambda z: (self.entries.get(z, 0.0), z))
            if not want:
                break
            self._schedule(self._jobs(want, "run"))
            self.eps = self.eps_of()
            self.read_bound()
            self.apply_reading()

    def rank_open(self):
        rows = [(k, r) for k, r in self.reading_result.items() if r["status"] == "open"]
        unplaced = [k for k in self.points if k not in self.rd]
        rows.sort(key=lambda kr: (not kr[1]["predicted_on"], kr[1]["margin"] if kr[1]["margin"] is not None else 0.0,
                                  -self.rd[kr[0]]["v"][0], kr[0]))
        return [k for k, _ in rows], unplaced

    def s_escalate(self):
        self.apply_reading()
        self.measured, self.revealed, skipped = {}, [], set()
        self.apply_reading()
        order, _ = self.rank_open()
        if self.oracle is not None:
            while len(self.revealed) < self.allowance:
                k = next((o for o in order if o not in skipped), None)
                if k is None:
                    break
                v = self.oracle.measure(k)
                if v is None:
                    skipped.add(k)               # not in the benchmark data: costs nothing, settles nothing
                    continue
                self.measured[k] = v
                self.revealed.append(k)
                skipped.add(k)                   # a point is revealed once
                self.apply_reading()
                order, _ = self.rank_open()
            for k in self.revealed:
                if self.status[k]["level"] is None:
                    self.status[k]["level"] = "measurement"
            self.escalate_list = list(self.revealed)
        else:
            self.escalate_list = order[:self.allowance]
        self.open_ranked = [k for k in order]
        self.open_unlisted = len([k for k in order if k not in self.escalate_list])

    # -- results
    def front_members(self):
        """The front the search returns: certified on, then open points the reading predicts on the front."""
        self.reading_result, self.rd = self.certify()
        out = []
        for k, r in self.reading_result.items():
            s = self.status[k]["status"]
            if s == "on" or (s == "open" and r["predicted_on"] and self.status[k]["vs_run"] != "off"):
                out.append((k, "certified" if s == "on" else "open"))
        out.sort(key=lambda kv: (-self.rd[kv[0]]["v"][0], -self.rd[kv[0]]["v"][1], kv[0]))
        return out

    def run_front(self):
        """The front of the run values of the points run: by the theorem, the run's front of the whole case
        when the band of width 1 has been run."""
        ks = sorted(k for k in self.points if self.run_v(k))
        vals = {k: self.run_v(k) for k in ks}
        return sorted(k for k in band.front(vals, ks, self.tau))

    def guarantee_text(self):
        n_min = min((c["n"] for c in self.calibration.values() if c.get("n")), default=0)
        if self.complete:
            head = (f"lambda = 1: the band of width 2 eps was run in full, so the run's front of the whole case is "
                    f"the front of the run points (run_front), provided each regime's estimate error stays within its eps.")
        else:
            head = (f"lambda = {self.lam:.4g} < 1: only the band of width {2 * self.lam:.4g} eps was run in full "
                    f"({self.stopped or 'search stopped'}). Points entering the band at larger widths were not run, "
                    f"so the run front may contain a point not run. No guarantee about the run's front.")
        if self.mode == "guaranteed":
            tail = (f" eps is the largest error seen in each regime (never narrowed); with n random calibration "
                    f"points a further point of the regime exceeds it with probability at most 1/(n+1) under "
                    f"exchangeability (n = {n_min} at the fewest).")
        else:
            tail = (f" eps is the {self.quantile:g} quantile of the errors seen, narrowed as runs arrive: no "
                    f"worst-case bound; the band may miss a front point whose error exceeds it.")
        meas = (" Against measurement: " + ("every point read with the bound of blis front; certified points hold "
                "with the frequency its grades state, open points are the list to measure." if self.bound is not None
                else "not applied (no separating-error bound available), so no point is certified against measurement."))
        return head + tail + meas

    def ledger(self, stage=None):
        self.reading_result, self.rd = self.certify()
        ents = {}
        for k, p in self.points.items():
            s = self.status[k]
            rr = self.reading_result.get(k, {})
            vals = self.rd.get(k)
            ents[k] = {"sweep": p.sweep, "label": p.label, "variant": p.variant, "concurrency": p.concurrency,
                       "config": p.config, "regime": self.regime(k),
                       "status": {"on": "certified_on", "off": "certified_off", "open": "open"}[s["status"]],
                       "level": s["level"], "margin": s["margin"], "eps": (self.eps_for(k) if self.est_v(k) else None),
                       "eps_mode": self.mode, "entry": self.entries.get(k), "vs_run": s["vs_run"],
                       "evaluated": {"estimate": bool(self.est(k)), "run": bool(self.run_out(k)),
                                     "measurement": k in self.measured},
                       "value_kind": vals["kind"] if vals else None,
                       "values": figures_of(vals["v"]) if vals else None,
                       "predicted_on_front": rr.get("predicted_on"), "reason": s["reason"]}
        counts = {}
        for e in ents.values():
            counts[e["status"]] = counts.get(e["status"], 0) + 1
        spent = self.spent_before + (self.clock() - self.budget.started)
        return {"kind": "CertifyLedger", "schema_version": LEDGER_VERSION, "stage": stage,
                "stages": self.stage_log, **self.meta,
                "settings": {"mode": self.mode, "quantile": self.quantile, "order": self.order, "seed": self.seed,
                             "tau": self.tau, "calibration_points": self.calib_n},
                "budget": {"wall_s": self.wall_s, "processors": self.processors, "memory_bytes": self.memory,
                           "allowance": self.allowance},
                "spent": {"wall_s": round(spent, 3), "stopped": self.stopped or None},
                "cost_model": {"source": "interim: estimate's stated counts with conservative defaults "
                                         "(replaced by the simulator's scheduling statement)", "learned": self.learned},
                "calibration": {"seed": self.seed, "regimes": self.calibration},
                "eps": self.eps, "widened_regimes": self.widened,
                "lambda": self.lam, "complete": self.complete, "guarantee": self.guarantee_text(),
                "separating_bound": self.bound, "front_reader": self.bound_info,
                "counts": counts, "run_front": self.run_front(),
                "front": [{"key": k, "status": s} for k, s in self.front_members()],
                "escalate": self.escalate_list, "open_ranked": self.open_ranked[:200],
                "open_unlisted": self.open_unlisted,
                "revealed": self.revealed, "points": ents}

    def write_ledger(self, stage=None):
        led = self.ledger(stage)
        fd, tmp = tempfile.mkstemp(dir=self.out_dir, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(led, f, indent=1, sort_keys=True, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.ledger_path)
        return led


# ----------------------------------------------------------------------------- the view (current consumers)

def finalists_view(ledger):
    """The ledger's finalists: the front the search returns, ranked by throughput per GPU, one per point.
    [(key, front_status)] in order."""
    pts = ledger["points"]
    members = [m for m in ledger["front"] if pts[m["key"]]["values"]]
    members.sort(key=lambda m: (-pts[m["key"]]["values"][M_X], -1000.0 / pts[m["key"]]["values"][M_TPOT], m["key"]))
    seen, out = set(), []
    for m in members:
        if m["key"] not in seen:
            seen.add(m["key"])
            out.append((m["key"], m["status"]))
    return out


def apply_view(pareto_json, report, ledger):
    """Rewrite pareto.json's finalists, and its winner, as the view of the ledger. `report` is the
    run_experiment report assembled from the best evidence of every point."""
    import run_experiment as E
    rows = {(r["sweep"], r["label"], r.get("variant", ""), r["concurrency"]): r
            for s in report["sweeps"] for r in s["rows"]}
    fin = []
    for key, st in finalists_view(ledger):
        e = ledger["points"][key]
        row = rows.get((e["sweep"], e["label"], e["variant"] or "", e["concurrency"]))
        if row:
            fin.append({**E._finalist(report, row, e["sweep"]), "front_status": st, "ledger_key": key,
                        "certification": e["status"]})
    out = dict(pareto_json)
    out["finalists"] = fin
    if fin:
        w = fin[0]
        name = f"{w['label']} ({w['variant']})" if w.get("variant") else w["label"]
        out["winner"] = {"chosen": name, "label": w["label"], "variant": w.get("variant", ""), "sweep": w["sweep"],
                         "reason": f"{name} heads the ledger's front by throughput per GPU at concurrency "
                                   f"{w['c_use']}; the front and its certified/open status, not this point, is the result."}
    else:
        out.pop("winner", None)
    out["ledger"] = {"file": "ledger.json", "lambda": ledger["lambda"], "complete": ledger["complete"]}
    return out


# ----------------------------------------------------------------------------- the command

def spec_points(spec, blis, catalog, registry, work_dir, **kw):
    """Expand a spec into PointSpecs without evaluating any: run_experiment with a recording stand-in for the run."""
    import run_experiment as E
    import run_blis
    seen = []

    def stub(sname, args, kwargs):
        seen.append((sname, args, kwargs))
        rec = run_blis._record_shell(args[-1], sname)
        rec.update(deployment=None, cmd=None, returncode=None, wall_s=0.0, metrics={}, metrics_all_instances=[],
                   error="not evaluated", stdout_tail="", stderr_tail="")
        return rec

    rep = E.run_experiment(spec, blis, catalog, registry, work_dir, run_point=stub, verbose=False, **kw)
    rows = [r for s in rep["sweeps"] for r in s["rows"]]
    pts, keys = [], {}
    for (sname, args, kwargs), row in zip(seen, rows):
        key = point_key(args[-1])
        if key in keys:
            continue                    # the same configuration in two sweeps is evaluated once
        keys[key] = 1
        pts.append(PointSpec(key, row["label"], row.get("variant", ""), sname, row["concurrency"],
                             row.get("config"), (args, {**kwargs})))
    return pts


def assemble(spec, search, blis, catalog, registry, out_root, ledger, **kw):
    """The run directory (report, runs, scenario, pareto.json) over the best evidence of every point, with
    pareto.json's finalists the ledger's view."""
    import run_experiment as E
    import run_blis

    def lookup(sname, args, kwargs):
        k = point_key(args[-1])
        o = search.store.get(k, "run") or search.store.get(k, "estimate")
        if o and o.record:
            return json.loads(json.dumps(o.record))
        rec = run_blis._record_shell(args[-1], sname)
        rec.update(deployment=None, cmd=None, returncode=None, wall_s=0.0, metrics={}, metrics_all_instances=[],
                   error="not evaluated", stdout_tail="", stderr_tail="")
        return rec

    rep = E.run_experiment(spec, blis, catalog, registry, out_root, run_point=lookup, verbose=False, **kw)
    d = os.path.join(out_root, spec["name"])
    p = os.path.join(d, "pareto.json")
    with open(p, encoding="utf-8") as f:
        par = json.load(f)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(apply_view(par, rep, ledger), f, indent=2, sort_keys=True)
        f.write("\n")
    return d


def main(argv=None):
    import run_experiment as E
    import validate_experiment as validator
    import blis_cli
    import router_configs
    ap = argparse.ArgumentParser(description="Certify and escalate: the band search of paper section 5.1.")
    ap.add_argument("spec")
    ap.add_argument("--out", required=True, help="the search's directory: ledger.json, points/, report/")
    ap.add_argument("--blis", required=True); ap.add_argument("--catalog"); ap.add_argument("--registry")
    ap.add_argument("--fields"); ap.add_argument("--routing", default=os.path.join(E.ROOT, "routing"))
    ap.add_argument("--router-configs", dest="router_configs")
    ap.add_argument("--wall", default="1h", help="wall-time budget W (e.g. 90m); a resumed search spends what is left")
    ap.add_argument("--processors", type=int, default=1, help="p: points in flight")
    ap.add_argument("--memory", default="16GiB", help="M: resident memory of the points in flight")
    ap.add_argument("--allowance", type=int, default=0, help="mu: open points to escalate to the operator")
    ap.add_argument("--mode", choices=["guaranteed", "adaptive"], default="guaranteed")
    ap.add_argument("--quantile", type=float, default=0.9, help="adaptive mode's quantile of the errors seen")
    ap.add_argument("--calibration-points", type=int, default=3, dest="calib", help="random points per regime")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--order", choices=["inside-out", "hook"], default="inside-out")
    ap.add_argument("--order-hook", dest="order_hook", help="module:function(candidates, search) -> keys (value of information)")
    ap.add_argument("--tau", type=float, default=0.0, help="dominance tolerance, log scale")
    ap.add_argument("--front-artifact", dest="front_artifact", help="the decision stage's artifact (default: the build's)")
    ap.add_argument("--oracle", help="JSON of measured figures per point key: level 3 replayed, counted against the allowance")
    ap.add_argument("--per-point-timeout", type=float, default=600.0, dest="ppt")
    ap.add_argument("--stop-after", choices=STAGES, dest="stop_after")
    a = ap.parse_args(argv)

    spec, err = validator.load(a.spec)
    if err:
        raise SystemExit(f"{a.spec}: {err}")
    router_cfg = router_configs.open_checkout(a.router_configs, blis=a.blis)
    errs = validator.validate(spec, a.blis, a.routing, a.catalog, a.fields, router_cfg,
                              spec_dir=os.path.dirname(os.path.abspath(a.spec)), registry=a.registry)
    if errs:
        raise SystemExit(f"invalid spec {a.spec}:\n  - " + "\n  - ".join(errs))
    try:
        blis_cli._run(a.blis, ["estimate", "--help"], 60)
    except blis_cli.BlisCommandError as e:
        raise SystemExit(str(e))
    common = dict(routing_dir=a.routing, fields=a.fields, router_cfg=router_cfg,
                  spec_dir=os.path.dirname(os.path.abspath(a.spec)))
    work = os.path.join(a.out, "scenarios-work")
    pts = spec_points(spec, a.blis, a.catalog, a.registry, work, **common)
    hook = None
    if a.order_hook:
        import importlib
        mod, fn = a.order_hook.split(":")
        hook = getattr(importlib.import_module(mod), fn)
    s = Search(pts, pr.SubprocessRunner(), a.out, parse_duration(a.wall), a.processors, parse_bytes(a.memory),
               a.allowance, a.mode, a.quantile, a.calib, a.seed, a.order, hook, a.tau,
               BlisFront(a.blis, a.front_artifact), Oracle.load(a.oracle) if a.oracle else None,
               per_point_timeout=a.ppt,
               meta={"spec": spec["name"], "blis": os.path.realpath(a.blis)})
    led = s.run(a.stop_after)
    d = assemble(spec, s, a.blis, a.catalog, a.registry, os.path.join(a.out, "report"), led, **common)
    c = led["counts"]
    print(f"{spec['name']}: {len(pts)} points; lambda {led['lambda']:.4g}{' (complete)' if led['complete'] else ''}; "
          f"on {c.get('certified_on', 0)}, off {c.get('certified_off', 0)}, open {c.get('open', 0)}; "
          f"{len(led['front'])} on the returned front")
    print(led["guarantee"])
    print(f"ledger {s.ledger_path}; run directory {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
