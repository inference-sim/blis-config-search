#!/usr/bin/env python3
"""Tests of scripts/certify_search.py, certify_band.py and point_runner.py. Hermetic: a fake runner serves
synthetic points whose estimate and run values are drawn here, so the truth is known.

Run: python3 -I scripts/test_certify.py
"""
import json
import math
import os
import random
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certify_band as B  # noqa: E402
import certify_search as C  # noqa: E402
import point_runner as P  # noqa: E402

REGIMES = {"a": [0.05, 0.10, 0.02], "b": [0.20, 0.05, 0.10]}


def doc_of(v, regime, steps=1000.0):
    f = C.figures_of(v)
    return {"metrics": {k: {"value": x, "scope": "cluster"} for k, x in f.items()},
            "evaluator": {"form": "reduced", "regime": f"{regime} with 4 clients",
                          "summary": {"decode_step_intervals": steps}}}


class Case:
    """Synthetic points: truth y, estimate yhat = y +- eps(regime) exactly (so a calibration sample sees eps)."""

    def __init__(self, n, seed, regimes=REGIMES):
        rng = random.Random(seed)
        self.truth, self.est, self.regime = {}, {}, {}
        for i in range(n):
            k = f"p{i:03d}"
            r = rng.choice(sorted(regimes))
            y = [rng.uniform(-1, 1) for _ in range(3)]
            self.truth[k] = y
            self.regime[k] = r
            self.est[k] = [y[j] + regimes[r][j] * rng.choice([-1, 1]) for j in range(3)]
        self.points = [C.PointSpec(k, label=k, sweep="s", concurrency=1, payload=k) for k in sorted(self.truth)]

    def exact_front(self):
        ks = sorted(self.truth)
        return sorted(B.front(self.truth, ks))


class FakeRunner(P.Runner):
    """Serves a Case; every call costs `run_s` (a run) or `est_s` (an estimate) on a fake clock."""

    def __init__(self, case, clock, run_s=1.0, est_s=0.1, die_at=None):
        self.case, self.clock, self.run_s, self.est_s = case, clock, run_s, est_s
        self.calls, self.die_at = [], die_at
        self.lock = threading.Lock()

    def run(self, job, limits):
        with self.lock:
            self.calls.append((job.key, job.kind))
            if self.die_at is not None and len(self.calls) > self.die_at:
                raise KeyboardInterrupt("killed")
        v = self.case.est[job.key] if job.kind == "estimate" else self.case.truth[job.key]
        self.clock.t += self.est_s if job.kind == "estimate" else self.run_s
        return P.Outcome(job.key, job.kind, P.OK, {"error": None}, doc_of(v, self.case.regime[job.key]),
                         self.run_s, 100)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FixedBound:
    def __init__(self, b):
        self.b = b

    def bound(self, docs):
        return self.b, {"available": self.b is not None, "source": "fixed"}


def search(case, tmp, runner=None, clock=None, wall=1e9, calib=1, bound=None, **kw):
    clock = clock or Clock()
    runner = runner or FakeRunner(case, clock)
    s = C.Search(case.points, runner, tmp, wall, 1, 64 * C.GIB, calibration_points=calib,
                 front_reader=FixedBound(bound), clock=clock, **kw)
    return s, runner


def ledger_of(tmp):
    with open(os.path.join(tmp, "ledger.json")) as f:
        return json.load(f)


class BandTheorem(unittest.TestCase):
    def test_full_band_reproduces_the_exact_front(self):
        """With eps the true error of each regime, the run front of the band is the run front of the case,
        and every point outside the band is off it."""
        for seed in range(12):
            case = Case(40, seed)
            with tempfile.TemporaryDirectory() as tmp:
                s, _ = search(case, tmp, calib=1)
                led = s.run()
                self.assertTrue(led["complete"], seed)
                self.assertEqual(led["lambda"], 1.0)
                self.assertEqual(led["run_front"], case.exact_front(), seed)
                off = [k for k, e in led["points"].items() if e["status"] == "certified_off" and e["level"] == "estimate"]
                self.assertTrue(set(off).isdisjoint(case.exact_front()), seed)
                ran = [k for k, e in led["points"].items() if e["evaluated"]["run"]]
                self.assertLess(len(ran), 40, "the band should not be the whole case")

    def test_a_too_small_eps_can_lose_a_front_point(self):
        """The test above is not vacuous: an eps below the true error loses a front point for some case."""
        lost = 0
        for seed in range(30):
            case = Case(30, seed)
            case_small = Case(30, seed, {"a": [0.0] * 3, "b": [0.0] * 3})
            case_small.truth = case.truth
            case_small.est = {k: [v + 0.0 for v in case.est[k]] for k in case.est}   # estimate keeps its error
            with tempfile.TemporaryDirectory() as tmp:
                s, _ = search(case_small, tmp, calib=1)
                s.eps_of = lambda errs=None: {r: [0.0] * 3 for r in ("reduced: a with N clients", "reduced: b with N clients")}
                s.run()
                if s.run_front() != case.exact_front():
                    lost += 1
        self.assertGreater(lost, 0)

    def test_inside_out_order_runs_by_entry_width(self):
        case = Case(30, 3)
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock()
            s, runner = search(case, tmp, clock=clock, calib=1)
            led = s.run()
            runs = [k for k, kind in runner.calls if kind == "run"]
            calib = {k for c in led["calibration"]["regimes"].values() for k in c["points"]}
            band_runs = [k for k in runs if k not in calib]
            ent = [led["points"][k]["entry"] for k in band_runs]
            self.assertEqual(ent, sorted(ent))


class Budget(unittest.TestCase):
    def test_lambda_under_a_short_budget(self):
        case = Case(40, 5)
        with tempfile.TemporaryDirectory() as tmp:
            full, _ = search(case, tmp)
            fl = full.run()
        n_band = sum(1 for e in fl["points"].values() if e["evaluated"]["run"])
        self.assertGreater(n_band, 6)
        with tempfile.TemporaryDirectory() as tmp:
            s, runner = search(case, tmp, wall=14.5 + 0.1 * 40 + 0.5)     # estimates, then about fourteen runs
            led = s.run()
            self.assertFalse(led["complete"])
            self.assertLess(led["lambda"], 1.0)
            self.assertEqual(led["spent"]["stopped"], "wall")
            # lambda is a true statement: every point entering at a width <= lambda was run
            for k, e in led["points"].items():
                if e["entry"] is not None and e["entry"] <= led["lambda"]:
                    self.assertTrue(e["evaluated"]["run"], k)
            self.assertIn("No guarantee", led["guarantee"])
            self.assertLessEqual(s.clock(), 14.5 + 0.1 * 40 + 0.5 + 1.0 + 1e-9)

    def test_a_larger_budget_never_gives_a_smaller_lambda(self):
        case = Case(40, 7)
        lams = []
        for w in (6.0, 8.0, 12.0, 1e9):
            with tempfile.TemporaryDirectory() as tmp:
                s, _ = search(case, tmp, wall=w)
                lams.append(s.run()["lambda"])
        self.assertEqual(lams, sorted(lams))
        self.assertEqual(lams[-1], 1.0)

    def test_scheduler_respects_processors_and_memory(self):
        class Probe(P.Runner):
            def __init__(self):
                self.lock, self.now, self.max_n, self.max_mem = threading.Lock(), [], 0, 0

            def run(self, job, limits):
                with self.lock:
                    self.now.append(job)
                    self.max_n = max(self.max_n, len(self.now))
                    self.max_mem = max(self.max_mem, sum(j.cost.rss_bytes for j in self.now))
                time.sleep(0.02)
                with self.lock:
                    self.now.remove(job)
                return P.Outcome(job.key, job.kind, P.OK, {}, {}, 0.02, 1)

        with tempfile.TemporaryDirectory() as tmp:
            probe = Probe()
            budget = P.Budget(1e9, 3, 5 * C.GIB)
            jobs = [P.Job(f"j{i}", "run", P.Cost(0.1, 2 * C.GIB)) for i in range(12)]
            outs, stopped = P.schedule(jobs, probe, P.PointStore(tmp), budget)
            self.assertEqual(len(outs), 12)
            self.assertLessEqual(probe.max_n, 3)
            self.assertLessEqual(probe.max_mem, 5 * C.GIB)
            self.assertGreaterEqual(probe.max_n, 2, "the pool should run points side by side")

    def test_a_large_point_runs_alone(self):
        seen = []

        class R(P.Runner):
            lock = threading.Lock()
            n = 0

            def run(self, job, limits):
                with self.lock:
                    R.n += 1
                    seen.append((job.key, R.n))
                time.sleep(0.03)
                with self.lock:
                    R.n -= 1
                return P.Outcome(job.key, job.kind, P.OK, {}, {}, 0.0, 1)

        with tempfile.TemporaryDirectory() as tmp:
            jobs = [P.Job("small1", "run", P.Cost(0.1, C.GIB)), P.Job("big", "run", P.Cost(0.1, 8 * C.GIB)),
                    P.Job("small2", "run", P.Cost(0.1, C.GIB))]
            P.schedule(jobs, R(), P.PointStore(tmp), P.Budget(1e9, 4, 10 * C.GIB))
        self.assertEqual(dict(seen)["big"], 1)


class Resume(unittest.TestCase):
    def test_resume_after_a_kill_repeats_nothing_and_matches_an_uninterrupted_search(self):
        case = Case(30, 11)
        with tempfile.TemporaryDirectory() as ref_dir:
            ref_s, _ = search(case, ref_dir)
            ref = ref_s.run()
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock()
            s, runner = search(case, tmp, clock=clock, runner=FakeRunner(case, clock, die_at=34))
            with self.assertRaises(KeyboardInterrupt):
                s.run()
            done_before = set(runner.calls[:34])
            files = set(os.listdir(os.path.join(tmp, "points")))
            self.assertTrue(files)
            s2, runner2 = search(case, tmp, clock=clock)
            led = s2.run()
            self.assertTrue(done_before.isdisjoint(set(runner2.calls)), "a finished point was run again")
            for k in ("lambda", "run_front", "counts", "front"):
                self.assertEqual(led[k], ref[k], k)
            self.assertEqual({k: e["status"] for k, e in led["points"].items()},
                             {k: e["status"] for k, e in ref["points"].items()})

    def test_a_resumed_search_spends_only_what_is_left_of_the_wall(self):
        case = Case(30, 11)
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock()
            s, _ = search(case, tmp, clock=clock, wall=40.0, stop_after=None) if False else search(case, tmp, clock=clock, wall=40.0)
            s.run("calibrate")
            spent = ledger_of(tmp)["spent"]["wall_s"]
            self.assertGreater(spent, 0)
            s2, _ = search(case, tmp, clock=clock, wall=40.0)
            self.assertAlmostEqual(s2.budget.wall_s, 40.0 - spent, places=6)


class Ledger(unittest.TestCase):
    def test_the_band_theorems_off_points_stay_off_through_every_later_stage(self):
        """A point certified off by step 2 is a theorem; a reading too coarse to settle it must not reopen it."""
        case = Case(30, 2)
        with tempfile.TemporaryDirectory() as tmp:
            s, _ = search(case, tmp, bound=1e6)
            led = s.run()
        off = {k for k, p in led["points"].items() if p["entry"] is not None and p["entry"] > 1}
        self.assertTrue(off)
        for k in off:
            self.assertEqual(led["points"][k]["status"], "certified_off", k)
            self.assertEqual(led["points"][k]["level"], "estimate", k)
        self.assertEqual(led["counts"].get("certified_off"), len(off))

    def test_the_ledger_is_one_file_rewritten_after_every_stage(self):
        case = Case(30, 2)
        with tempfile.TemporaryDirectory() as tmp:
            s, _ = search(case, tmp, bound=0.01, allowance=3)
            seen = []
            orig = s.write_ledger

            def spy(stage=None):
                led = orig(stage)
                seen.append((stage, ledger_of(tmp)))
                return led
            s.write_ledger = spy
            s.run()
            self.assertEqual([n for n, _ in seen], C.STAGES)
            self.assertEqual(sorted(os.listdir(tmp)).count("ledger.json"), 1)
            by = dict(seen)
            # after estimate: every point open, every estimate present, nothing run
            e = by["estimate"]["points"]
            self.assertTrue(all(p["status"] == "open" and p["evaluated"]["estimate"] and not p["evaluated"]["run"]
                                for p in e.values()))
            # after calibrate: eps per regime and the random draw are recorded, with n and 1/(n+1)
            cal = by["calibrate"]["calibration"]["regimes"]
            self.assertEqual(len(cal), 2)
            for c in cal.values():
                self.assertEqual(c["n"], 1)
                self.assertAlmostEqual(c["bound_probability"], 0.5)
                self.assertEqual(len(c["eps"]), 3)
            self.assertEqual(by["calibrate"]["calibration"]["seed"], 0)
            # after certify_off: points far behind the front are certified off at the estimate level, with eps
            off = [p for p in by["certify_off"]["points"].values() if p["status"] == "certified_off"]
            self.assertTrue(off)
            self.assertTrue(all(p["level"] == "estimate" and p["eps"] and p["entry"] > 1 for p in off))
            self.assertFalse(any(p["evaluated"]["run"] and p["status"] == "certified_off" and p["level"] == "estimate"
                                 and p["entry"] <= 1 for p in by["certify_off"]["points"].values()))
            # after the band: lambda is reported; after certify: statuses and margins are filled in
            self.assertEqual(by["run_band"]["lambda"], 1.0)
            fin = by["certify"]["points"]
            for p in fin.values():
                if p["status"] != "open":
                    self.assertIn(p["level"], ("estimate", "run"))
                    if p["status"] == "certified_on":
                        self.assertEqual(p["level"], "run")
            self.assertIn("certified_on", by["certify"]["counts"])
            # the last stage lists at most the allowance
            self.assertLessEqual(len(by["escalate"]["escalate"]), 3)

    def test_without_a_bound_nothing_is_certified_against_measurement(self):
        case = Case(30, 2)
        with tempfile.TemporaryDirectory() as tmp:
            s, _ = search(case, tmp, bound=None, allowance=2)
            led = s.run()
            self.assertNotIn("certified_on", led["counts"])
            self.assertIn("not applied", led["guarantee"])
            self.assertTrue(led["escalate"])
            self.assertEqual(led["run_front"], case.exact_front())

    def test_runs_that_fail_are_not_run_again_and_do_not_count_toward_lambda(self):
        case = Case(20, 4)
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock()

            class Failing(FakeRunner):
                def run(self, job, limits):
                    out = super().run(job, limits)
                    if job.kind == "run" and job.key == "p003":
                        return P.Outcome(job.key, job.kind, P.TIMEOUT, {"error": "timeout"}, None, 9.0, 1, "timeout")
                    return out
            s, runner = search(case, tmp, clock=clock, runner=Failing(case, clock))
            s.run()
            s2, runner2 = search(case, tmp, clock=clock, runner=Failing(case, clock))
            led = s2.run()
            self.assertEqual(runner2.calls, [])
            self.assertFalse(led["points"]["p003"]["evaluated"]["run"])


class Eps(unittest.TestCase):
    def test_a_run_over_its_regimes_eps_widens_that_regime(self):
        case = Case(30, 6)
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock()
            s, _ = search(case, tmp, clock=clock)
            s.s_estimate()
            s.s_calibrate()
            before = dict(s.eps)
            # one regime's next run is worse than anything the calibration saw
            reg = sorted(before)[0]
            victim = next(k for k in sorted(case.points, key=lambda p: p.key) if s.regime(k.key) == reg and not s.run_v(k.key))
            case.truth[victim.key] = [case.est[victim.key][0] + 1.0] + case.truth[victim.key][1:]
            s.s_certify_off()
            s.store.put(P.Outcome(victim.key, "run", P.OK, {}, doc_of(case.truth[victim.key], case.regime[victim.key]), 1, 1))
            s.eps = s.eps_of()
            self.assertGreater(s.eps[reg][0], before[reg][0])
            other = [r for r in before if r != reg][0]
            self.assertEqual(s.eps[other], before[other])

    def test_guaranteed_never_narrows_and_adaptive_does(self):
        rows = {"r": [[0.5, 0, 0]] + [[0.01, 0, 0]] * 40}
        with tempfile.TemporaryDirectory() as tmp:
            g, _ = search(Case(3, 0), tmp, mode="guaranteed")
            a, _ = search(Case(3, 0), tmp, mode="adaptive", quantile=0.9)
            self.assertEqual(g.eps_of(rows)["r"][0], 0.5)
            self.assertAlmostEqual(a.eps_of(rows)["r"][0], 0.01)

    def test_calibration_draw_is_seeded_and_charged_and_reused(self):
        case = Case(40, 9)
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2, tempfile.TemporaryDirectory() as t3:
            a, ra = search(case, t1, calib=2, seed=5)
            b, _ = search(case, t2, calib=2, seed=5)
            c, _ = search(case, t3, calib=2, seed=6)
            la, lb, lc = a.run(), b.run(), c.run()
            pick = lambda l: {r: v["points"] for r, v in l["calibration"]["regimes"].items()}
            self.assertEqual(pick(la), pick(lb))
            self.assertNotEqual(pick(la), pick(lc))
            runs = [k for k, kind in ra.calls if kind == "run"]
            self.assertEqual(len(runs), len(set(runs)), "a calibration point was run twice")
            self.assertTrue(la["spent"]["wall_s"] >= len(runs))


class Escalate(unittest.TestCase):
    def test_oracle_reveals_in_order_up_to_the_allowance_and_settles_by_measurement(self):
        case = Case(30, 8)
        with tempfile.TemporaryDirectory() as tmp:
            s0, _ = search(case, tmp, bound=0.3, allowance=0)
            led0 = s0.run()
            self.assertTrue(led0["open_ranked"])
        table = {k: C.figures_of(v) for k, v in case.truth.items()}
        with tempfile.TemporaryDirectory() as tmp:
            s, _ = search(case, tmp, bound=0.3, allowance=2, oracle=C.Oracle(table))
            led = s.run()
            self.assertLessEqual(len(led["revealed"]), 2)
            self.assertEqual(led["revealed"], led["escalate"])
            self.assertEqual(led["revealed"], led0["open_ranked"][:len(led["revealed"])])
            for k in led["revealed"]:
                self.assertTrue(led["points"][k]["evaluated"]["measurement"])
                self.assertEqual(led["points"][k]["level"] or "measurement", "measurement")
        with tempfile.TemporaryDirectory() as tmp:
            s, _ = search(case, tmp, bound=0.3, allowance=4)
            led = s.run()
            self.assertEqual(led["escalate"], led0["open_ranked"][:4])
            self.assertEqual(led["revealed"], [])

    def test_open_only_by_the_estimates_error_returns_to_the_run(self):
        """A point settled by a run in the second pass was open after the first and not bound-limited."""
        case = Case(40, 13)
        with tempfile.TemporaryDirectory() as tmp:
            s, runner = search(case, tmp, bound=0.001)
            led = s.run()
            ran = {k for k, kind in runner.calls if kind == "run"}
            for k, e in led["points"].items():
                if e["status"] != "open":
                    continue
                self.assertNotIn("only by the estimate's error", e["reason"], k)

    def test_hook_orders_the_band(self):
        case = Case(30, 3)
        seen = []

        def hook(cands, search_):
            seen.append(len(cands))
            return sorted((c["key"] for c in cands), reverse=True)
        with tempfile.TemporaryDirectory() as tmp:
            s, runner = search(case, tmp, order="hook", order_hook=hook)
            led = s.run()
            self.assertTrue(seen)
            self.assertTrue(led["complete"])
            self.assertEqual(led["run_front"], case.exact_front())


class View(unittest.TestCase):
    def test_finalists_are_a_ranked_deduplicated_view_of_the_ledger(self):
        case = Case(30, 14)
        with tempfile.TemporaryDirectory() as tmp:
            s, _ = search(case, tmp, bound=0.01)
            led = s.run()
        fin = C.finalists_view(led)
        keys = [k for k, _ in fin]
        self.assertEqual(len(keys), len(set(keys)))
        want = {m["key"] for m in led["front"]}
        self.assertEqual(set(keys), want)
        tput = [led["points"][k]["values"][C.M_X] for k in keys]
        self.assertEqual(tput, sorted(tput, reverse=True))
        for k, st in fin:
            e = led["points"][k]
            self.assertEqual(st, "certified" if e["status"] == "certified_on" else "open")
            self.assertNotEqual(e["status"], "certified_off")


class Runner(unittest.TestCase):
    def test_a_point_over_its_memory_cap_is_killed_and_reported(self):
        out, err, rc, status, peak, wall = P.run_capped(
            [sys.executable, "-I", "-c", "b = bytearray(400 * 2**20)\nimport time\ntime.sleep(5)"], 20.0, 150 * 2**20)
        self.assertEqual(status, P.RSS_CAP)
        self.assertLess(wall, 5.0)
        self.assertGreater(peak, 150 * 2**20)

    def test_a_slow_point_is_killed_at_its_timeout(self):
        t0 = time.time()
        _, err, rc, status, _, _ = P.run_capped([sys.executable, "-I", "-c", "import time; time.sleep(30)"], 0.5, 2**33)
        self.assertEqual(status, P.TIMEOUT)
        self.assertLess(time.time() - t0, 10)

    def test_a_point_that_exceeds_its_cap_is_retried_alone_under_the_whole_budget(self):
        calls = []

        class R(P.Runner):
            def run(self, job, limits):
                calls.append(limits.rss_cap_bytes)
                st = P.RSS_CAP if len(calls) == 1 else P.OK
                return P.Outcome(job.key, job.kind, st, {}, {}, 0.0, 1)
        with tempfile.TemporaryDirectory() as tmp:
            outs, _ = P.schedule([P.Job("j", "run", P.Cost(1.0, C.GIB))], R(), P.PointStore(tmp), P.Budget(1e9, 2, 8 * C.GIB))
        self.assertEqual(calls[0], 2 * C.GIB)
        self.assertEqual(calls[1], 8 * C.GIB)
        self.assertEqual(outs[0].status, P.OK)

    def test_the_store_survives_a_torn_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = P.PointStore(tmp)
            st.put(P.Outcome("k", "run", P.OK, {}, {"a": 1}, 1.0, 2))
            with open(os.path.join(tmp, "x.estimate.json"), "w") as f:
                f.write('{"key": "x", "kind"')                     # a killed writer's leftover
            self.assertIsNone(st.get("x", "estimate"))
            self.assertEqual(st.get("k", "run").result, {"a": 1})


class Cost(unittest.TestCase):
    def test_cost_is_read_from_the_estimates_counts_and_learns_the_worst_seen(self):
        case = Case(10, 1)
        with tempfile.TemporaryDirectory() as tmp:
            s, _ = search(case, tmp)
            s.s_estimate()
            k = case.points[0].key
            c0 = s.cost(k, "run")
            self.assertIn("interim", c0.source)
            self.assertEqual(c0.wall_s, max(C.DEFAULT_COSTS["run_floor_s"], 1000.0 * C.DEFAULT_COSTS["run_s_per_step"]))
            for i in range(C.LEARN_MIN):
                s._learn(P.Outcome(case.points[i].key, "run", P.OK, {}, doc_of([0, 0, 0], "a"), 50.0, 3 * C.GIB))
            c1 = s.cost(k, "run")
            self.assertTrue(c1.source.startswith("learned"))
            self.assertGreater(c1.wall_s, c0.wall_s)


class BandMath(unittest.TestCase):
    def test_entry_agrees_with_the_definition_of_the_band(self):
        rng = random.Random(1)
        for _ in range(30):
            pts = [{"v": [rng.uniform(-1, 1) for _ in range(3)], "eps": [rng.choice([0, .1, .3]) for _ in range(3)]}
                   for _ in range(12)]
            ent = B.entry(pts, 0.02)
            for lam in (0.0, 0.5, 1.0, 2.0):
                self.assertEqual([e <= lam for e in ent], B.in_band(pts, 0.02, lam))


class AuditFixes(unittest.TestCase):
    """Behaviour found wrong in audit: each of these fails on the code before the fix."""

    def test_a_point_with_no_estimate_is_run_in_the_band(self):
        """A point the estimate could not value cannot be put behind a front: it enters the band at width 0, so the
        run front of the band still holds it."""
        case = Case(30, 5)
        victim = case.points[3].key
        # make the victim the best point of the case in truth, and give it no estimate
        case.truth[victim] = [5.0, 5.0, 5.0]

        class NoEstimate(FakeRunner):
            def run(self, job, limits):
                if job.kind == "estimate" and job.key == victim:
                    return P.Outcome(job.key, job.kind, P.ERROR, {"error": "refused"}, None, 0.0, 1, "refused")
                return super().run(job, limits)
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock()
            s, _ = search(case, tmp, clock=clock, runner=NoEstimate(case, clock))
            led = s.run()
        self.assertTrue(led["points"][victim]["evaluated"]["run"])
        self.assertIn(victim, led["run_front"])
        self.assertEqual(led["run_front"], sorted(B.front(case.truth, sorted(case.truth))))

    def test_a_timeout_caused_by_the_end_of_the_wall_is_not_stored_as_the_points_failure(self):
        """A point cut off because the budget ran out is unfinished, not slow: a resumed search must run it."""
        class Cut(P.Runner):
            def run(self, job, limits):
                if limits.timeout_s < 5.0:
                    return P.Outcome(job.key, job.kind, P.TIMEOUT, {}, None, limits.timeout_s, 1, "timeout")
                return P.Outcome(job.key, job.kind, P.OK, {}, {"ok": 1}, 1.0, 1)
        clock = Clock()
        with tempfile.TemporaryDirectory() as tmp:
            st = P.PointStore(tmp)
            _, stopped = P.schedule([P.Job("j", "run", P.Cost(0.1, C.GIB))], Cut(), st,
                                    P.Budget(2.0, 1, 8 * C.GIB, clock))
            self.assertIsNone(st.get("j", "run"))
            self.assertEqual(stopped, "wall")
            outs, _ = P.schedule([P.Job("j", "run", P.Cost(0.1, C.GIB))], Cut(), st, P.Budget(100.0, 1, 8 * C.GIB, clock))
            self.assertEqual(outs[0].status, P.OK)

    def test_a_point_really_too_slow_is_stored_as_failed_and_not_run_again(self):
        class Slow(P.Runner):
            def run(self, job, limits):
                return P.Outcome(job.key, job.kind, P.TIMEOUT, {}, None, limits.timeout_s, 1, "timeout")
        with tempfile.TemporaryDirectory() as tmp:
            st = P.PointStore(tmp)
            P.schedule([P.Job("j", "run", P.Cost(0.1, C.GIB))], Slow(), st, P.Budget(1e9, 1, 8 * C.GIB), 1.0)
            self.assertEqual(st.get("j", "run").status, P.TIMEOUT)

    def test_a_rerun_of_a_finished_search_changes_nothing_even_when_a_run_widened_a_regime(self):
        """Resume is idempotent: the second command certifies the same points and returns the same ledger,
        although band runs showed an error above the calibration sample's."""
        regimes = {"a": [0.05, 0.10, 0.02]}
        case = Case(40, 3, regimes)
        # the truth differs from the estimate by more than the calibrated eps at some points of the regime
        rng = random.Random(9)
        for k in sorted(case.truth)[::4]:
            case.est[k] = [case.truth[k][j] + 3 * regimes["a"][j] * rng.choice([-1, 1]) for j in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock()
            first = search(case, tmp, clock=clock)[0].run()
            runner2 = FakeRunner(case, clock)
            second = search(case, tmp, clock=clock, runner=runner2)[0].run()
        self.assertEqual(runner2.calls, [], "a finished search ran something again")
        for k in ("counts", "lambda", "complete", "run_front", "front", "eps", "escalate"):
            self.assertEqual(second[k], first[k], k)
        self.assertEqual({k: (p["status"], p["level"]) for k, p in second["points"].items()},
                         {k: (p["status"], p["level"]) for k, p in first["points"].items()})

    def test_a_point_certified_off_stays_off_when_it_is_read_again_against_a_smaller_bound(self):
        """A theorem's finding is not reopened by a later reading, even one that first settled the point itself."""
        case = Case(30, 2)
        with tempfile.TemporaryDirectory() as tmp:
            s, _ = search(case, tmp, bound=1e6)
            s.run()
            off = sorted(s.theorem_off)
            self.assertTrue(off)
            for b in (1e6, 0.5, 0.0, None, 3.0):
                s.bound = b
                s.apply_reading()
                for k in off:
                    self.assertEqual(s.status[k]["status"], "off", (b, k))

    def test_a_widened_regime_voids_the_certificate_of_a_point_it_now_reaches_and_the_point_is_run(self):
        regimes = {"a": [0.05, 0.10, 0.02]}
        case = Case(40, 3, regimes)
        rng = random.Random(9)
        for k in sorted(case.truth)[::4]:
            case.est[k] = [case.truth[k][j] + 3 * regimes["a"][j] * rng.choice([-1, 1]) for j in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            s, _ = search(case, tmp)
            led = s.run()
        for k, p in led["points"].items():
            if p["status"] == "certified_off":
                self.assertFalse(p["evaluated"]["run"] and (p["entry"] or 0) <= 1.0, k)
                self.assertGreater(p["entry"], 1.0, k)

    def test_the_name_of_a_point_does_not_depend_on_the_directory_its_router_config_is_in(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            for d, text in ((a, "x: 1\n"), (b, "x: 1\n")):
                os.makedirs(os.path.join(d, "routing"))
                with open(os.path.join(d, "routing", "rr.yaml"), "w") as f:
                    f.write(text)
            cfg = lambda d: {"tp": 4, "concurrency": 8, "router_config": os.path.join(d, "routing", "rr.yaml")}
            self.assertEqual(C.point_key(cfg(a)), C.point_key(cfg(b)))
            with open(os.path.join(b, "routing", "rr.yaml"), "w") as f:
                f.write("x: 2\n")
            self.assertNotEqual(C.point_key(cfg(a)), C.point_key(cfg(b)))
            self.assertNotEqual(C.point_key({**cfg(a), "tp": 8}), C.point_key(cfg(a)))


class Laws(unittest.TestCase):
    """The band theorem and the search's invariants, as laws over random cases."""

    def _exact_front_ids(self, case, ids):
        return sorted(B.front({k: case.truth[k] for k in ids}, sorted(ids)))

    def test_the_band_holds_the_exact_front_when_the_estimates_error_is_within_eps(self):
        rng = random.Random(4)
        for seed in range(25):
            n = rng.choice([8, 20, 45])
            case = Case(n, 100 + seed)
            pts = [{"v": case.est[k], "eps": REGIMES[case.regime[k]]} for k in sorted(case.truth)]
            keys = sorted(case.truth)
            ent = B.entry(pts)
            band = [k for k, e in zip(keys, ent) if e <= 1.0]
            exact = B.front(case.truth, keys)
            self.assertTrue(set(exact) <= set(band), seed)
            self.assertEqual(sorted(B.front(case.truth, band)), sorted(exact), seed)

    def test_entry_is_unchanged_by_the_order_of_the_points(self):
        rng = random.Random(8)
        for _ in range(20):
            pts = [{"v": [rng.uniform(-1, 1) for _ in range(3)], "eps": [rng.choice([0, .1, .3]) for _ in range(3)]}
                   for _ in range(14)]
            ent = B.entry(pts)
            perm = list(range(len(pts)))
            rng.shuffle(perm)
            ent2 = B.entry([pts[i] for i in perm])
            self.assertEqual([ent2[perm.index(i)] for i in range(len(pts))], ent)

    def test_larger_eps_never_certifies_more_points_off(self):
        rng = random.Random(12)
        for _ in range(20):
            pts = [{"v": [rng.uniform(-1, 1) for _ in range(3)], "eps": [rng.choice([0, .1, .3]) for _ in range(3)]}
                   for _ in range(14)]
            wide = [{"v": p["v"], "eps": [2 * e + 0.05 for e in p["eps"]]} for p in pts]
            off = {i for i, e in enumerate(B.entry(pts)) if e > 1}
            off_wide = {i for i, e in enumerate(B.entry(wide)) if e > 1}
            self.assertTrue(off_wide <= off)

    def test_adding_a_dominated_point_never_changes_the_front(self):
        rng = random.Random(3)
        for _ in range(25):
            vals = {f"p{i}": [rng.uniform(-1, 1) for _ in range(3)] for i in range(12)}
            ks = sorted(vals)
            before = sorted(B.front(vals, ks))
            host = rng.choice(ks)
            vals["new"] = [x - rng.uniform(0.01, 0.5) for x in vals[host]]
            after = sorted(B.front(vals, sorted(vals)))
            self.assertEqual(after, before)

    def test_lambda_never_falls_as_more_points_are_run(self):
        case = Case(40, 6)
        with tempfile.TemporaryDirectory() as tmp:
            s, _ = search(case, tmp)
            s.run("certify_off")
            keys, _ = s.compute_band()
            order = sorted(keys, key=lambda k: (s.entries[k], k))
            ran, last = [False] * len(keys), 0.0
            ent = [s.entries[k] for k in keys]
            for k in order:
                ran[keys.index(k)] = True
                lam, _ = B.lam_reached(ent, ran)
                self.assertGreaterEqual(lam, last)
                last = lam
            ran = [True] * len(keys)
            self.assertEqual(B.lam_reached(ent, ran), (1.0, True))

    def test_permuting_the_points_changes_nothing_in_the_search(self):
        case = Case(30, 14)
        outs = []
        for perm in (False, True):
            c2 = Case(30, 14)
            if perm:
                c2.points = list(reversed(c2.points))
            with tempfile.TemporaryDirectory() as tmp:
                led = search(c2, tmp)[0].run()
            outs.append(led)
        for k in ("counts", "lambda", "run_front", "eps", "front"):
            self.assertEqual(outs[0][k], outs[1][k], k)
        self.assertEqual({k: p["status"] for k, p in outs[0]["points"].items()},
                         {k: p["status"] for k, p in outs[1]["points"].items()})


if __name__ == "__main__":
    unittest.main()
