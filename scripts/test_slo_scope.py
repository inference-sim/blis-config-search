#!/usr/bin/env python3
"""SLO scope agrees across feasibility, rates, ranking, and exported report data."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pareto
import report
import run_blis
import run_experiment as experiment
import slo


class SloScope(unittest.TestCase):
    def record(self, global_tpot=10., instance_tpot=40.):
        return {
            "returncode": 0, "error": None,
            "metrics": {"tokens_per_sec": 6400., "injected_requests": 100,
                        "completed_requests": 100, "itl_p99_ms": 15.},
            "deployment": {"gpus": 16},
            "measured": {"metrics": {
                "ttft_p90_ms": {"value": 14000., "scope": "cluster"},
                "tpot_p90_ms": {"value": global_tpot, "scope": "cluster"},
                "tpot_p99_ms": {"value": 15., "scope": "cluster"},
                "ttft_p99_ms": {"value": 22000., "scope": "cluster"},
                "tpot_mean_ms": {"value": 10., "scope": "cluster"},
                "interactivity_mean": {"value": 150., "scope": "cluster"},
            }},
            "metrics_all_instances": [{"instance_id": "slow", "ttft_p90_ms": 21000.,
                                      "tpot_p90_ms": instance_tpot, "tpot_p99_ms": 50.,
                                      "itl_p99_ms": 50., "interactivity_mean": 20.}],
        }

    def test_opt_in_changes_gates_and_rates_without_changing_data(self):
        rec = self.record()
        limits = {"ttft_p90": 15000., "tpot_p90": 30.}
        self.assertFalse(experiment.servable(rec, limits, 16)[0])
        self.assertEqual(run_blis.per_user_rate(rec, "p90")[0], 25.)
        raw = copy.deepcopy(rec)
        experiment.apply_slo_scope(rec, "cluster", limits)
        self.assertTrue(experiment.servable(rec, limits, 16)[0])
        self.assertEqual(run_blis.per_user_rate(rec, "p90")[0], 100.)
        self.assertEqual(report._per_user_rate(rec, stat="p90")[0], 100.)
        self.assertTrue(report._feasible(rec, {}, {"ttft_p90_ms": 15000., "tpot_p90_ms": 30.})[0])
        self.assertEqual(rec["measured"], raw["measured"])
        self.assertEqual(rec["metrics_all_instances"], raw["metrics_all_instances"])
        self.assertEqual(run_blis.worst_figure(rec, "tpot_p90_ms")[0], 40.,
                         "the original worst-instance function retains its meaning")
        self.assertEqual(run_blis.per_user_rate(json.loads(json.dumps(rec)), "p90")[0], 100.)
        experiment.apply_slo_scope(rec, "worst_instance", limits)
        self.assertFalse(experiment.servable(rec, limits, 16)[0])

    def test_cluster_does_not_fall_back_to_instance_or_legacy_data(self):
        rec = self.record()
        experiment.apply_slo_scope(rec, "cluster", {})
        del rec["measured"]["metrics"]["tpot_p90_ms"]
        rec["metrics"]["tpot_p90_ms"] = 1.
        self.assertIsNone(run_blis.per_user_rate(rec, "p90")[0])
        self.assertFalse(experiment.servable(rec, {"tpot_p90": 30.}, 16)[0])
        rec.pop("measured")
        self.assertIsNone(run_blis.per_user_rate(rec, "p90")[0])

    def test_switching_back_restores_default_aggregate_metadata(self):
        rec = self.record()
        rec["feasibility_aggregate"] = copy.deepcopy(run_blis.FEASIBILITY_AGGREGATE)
        original = copy.deepcopy(rec)
        limits = {"itl_p99": 20.}
        experiment.apply_slo_scope(rec, "cluster", limits)
        saved = json.loads(json.dumps(rec))
        experiment.apply_slo_scope(saved, "worst_instance", limits)
        self.assertEqual(saved, original)
        self.assertIsNot(saved["feasibility_aggregate"], run_blis.FEASIBILITY_AGGREGATE)

    def test_global_over_cap_and_incomplete_runs_still_fail(self):
        rec = self.record()
        experiment.apply_slo_scope(rec, "cluster", {})
        rec["measured"]["metrics"]["tpot_p90_ms"]["value"] = 30.001
        self.assertFalse(experiment.servable(rec, {"tpot_p90": 30.}, 16)[0])
        rec["metrics"]["completed_requests"] = 99
        self.assertFalse(report._feasible(rec, {}, {})[0])

    def test_percentile_and_mean_interactivity_floors_follow_scope(self):
        rec = self.record()
        for scope, expected in (("worst_instance", False), ("cluster", True)):
            experiment.apply_slo_scope(rec, scope, {})
            for key in ("interactivity_p90", "interactivity_mean"):
                with self.subTest(scope=scope, key=key):
                    limits = {key: 60.}
                    floor = {"tok_per_s_per_user": 60., **experiment.per_user_basis(limits, scope)}
                    self.assertEqual(experiment.servable(rec, limits, 16)[0], expected)
                    self.assertEqual(report._feasible(rec, floor, {})[0], expected)
        self.assertEqual(run_blis.per_user_rate(rec, "mean", run_blis.MEAN_RATE)[0], 150.,
                         "mean of rates differs from 1000 / mean TPOT")

    def test_default_p99_and_alias_follow_scope(self):
        rec = self.record()
        self.assertEqual(run_blis.per_user_rate(rec)[0], 20.)
        experiment.apply_slo_scope(rec, "cluster", {})
        self.assertAlmostEqual(run_blis.per_user_rate(rec)[0], 1000/15)
        self.assertTrue(experiment.servable(rec, {"itl_p99": 20.}, 16)[0])

    def test_pareto_axis_and_winner_change_with_scope(self):
        objective = pareto.objective_of({"ranking": "pareto"})
        winners = []
        for scope in ("worst_instance", "cluster"):
            rows = []
            basis = experiment.per_user_basis({"tpot_p90": "100ms"}, scope)
            for name, gt, it in (("a", 10., 40.), ("b", 20., 25.)):
                rec = self.record(gt, it)
                experiment.apply_slo_scope(rec, scope, {})
                row = experiment.run_row(rec, {}, name, "", "s", 100, 16,
                                         {"tpot_p90": 100.}, {"tpot_p90": "100ms"})
                row.update(servable=True, total_tokens_per_sec_per_gpu=100.)
                rows.append(row)
            winners.append(experiment.ranked_best(rows, objective, basis)["label"])
            front = experiment.pareto_report([], rows, objective, basis)
            self.assertEqual(front["x_basis"], basis)
            if scope == "cluster":
                self.assertEqual(front["overall"]["total"]["members"][0]["interactivity"], 100.)
                self.assertIn("cluster", pareto.describe(objective, basis))
        self.assertEqual(winners, ["b", "a"])

    def test_full_export_and_report_regeneration(self):
        import test_experiment as fixtures
        import build_gallery
        import explore_data
        doc = fixtures.spec()
        doc["scenario"].update(slo_scope="cluster", slo={"ttft_p90": "15s", "tpot_p90": "30ms"})
        rec = self.record()

        def fake_run(*args, **kwargs):
            cfg = dict(kwargs.get("config") or args[11])
            return {**copy.deepcopy(rec), "cmd": None, "config": cfg,
                    "config_hash": run_blis._config_hash(cfg), "concurrency": cfg["concurrency"]}

        with tempfile.TemporaryDirectory() as out, mock.patch.object(run_blis, "run_one", fake_run):
            checkpoint = str(Path(out) / "attempts.jsonl")
            result = experiment.run_experiment(doc, fixtures.BLIS, "/c", "/r", out, verbose=False,
                                               checkpoint_runs=checkpoint)
            directory = Path(out) / doc["name"]
            scenario = json.loads((directory / "scenario.json").read_text())
            runs = [json.loads(line) for line in (directory / "runs.jsonl").read_text().splitlines()]
            self.assertEqual(scenario["slo_scope"], "cluster")
            self.assertEqual(scenario["interactivity_floor"]["scope"], "cluster")
            self.assertTrue(all(report._feasible(r, scenario["interactivity_floor"], scenario["slos"])[0]
                                for r in runs))
            card = build_gallery.validate_and_project(str(directory))[1]
            self.assertIn("cluster tpot_p90_ms", card["floor"])
            explore = explore_data.build(str(directory))
            self.assertEqual(explore["slo_scope"], "cluster")
            self.assertEqual(explore["per_user_of"], "tpot_p90_ms")
            self.assertEqual(result["pareto"]["x_basis"]["scope"], "cluster")
            self.assertTrue(all(row["servable"] for s in result["sweeps"] for row in s["rows"]))
            self.assertTrue(all(r["slo_scope"] == "cluster" for r in runs))
            attempts = [json.loads(line) for line in Path(checkpoint).read_text().splitlines()]
            self.assertTrue(all(r["slo_scope"] == "cluster" for r in attempts))
            saved = experiment.load_recorded([str(directory / "runs.jsonl")])
            with mock.patch.object(run_blis, "run_one", side_effect=AssertionError("must reuse saved run")):
                resumed = experiment.run_experiment(doc, fixtures.BLIS, "/c", "/r", out,
                                                    verbose=False, recorded=saved)
                self.assertTrue(all(row["servable"] for s in resumed["sweeps"] for row in s["rows"]))
                doc["scenario"]["slo_scope"] = "worst_instance"
                restated = experiment.run_experiment(doc, fixtures.BLIS, "/c", "/r", out,
                                                     verbose=False, recorded=saved)
                self.assertFalse(any(row["servable"] for s in restated["sweeps"] for row in s["rows"]))
                reused = [json.loads(line) for line in (directory / "runs.jsonl").read_text().splitlines()]
                self.assertTrue(all(r["feasibility_aggregate"]["metrics"] ==
                                    slo.figures({"ttft_p90": 15000., "tpot_p90": 30.}) for r in reused))
            # Restate policy from saved raw metrics without a new simulator run.
            for r in runs:
                experiment.apply_slo_scope(r, "worst_instance", {})
                self.assertFalse(experiment.servable(r, {"ttft_p90": 15000.}, 16)[0])

    def test_scope_validation(self):
        import test_experiment as fixtures
        import validate_experiment as validator
        for scope, accepted in (("cluster", True), ("worst_instance", True), ("unknown", False)):
            doc = fixtures.spec()
            doc["scenario"]["slo_scope"] = scope
            errors = validator.validate(doc, fixtures.BLIS, fixtures.ROUTING)
            self.assertEqual(not any("slo_scope" in error for error in errors), accepted)


if __name__ == "__main__":
    unittest.main()
