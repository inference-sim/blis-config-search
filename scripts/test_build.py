#!/usr/bin/env python3
"""Hermetic tests for the site data build (no BLIS, no network).

    python3 -I scripts/test_build.py

Covers: run-dir validation (valid / malicious / out-of-range), the row projection, build
determinism, the pins, and the catalog ingester shape + graceful degradation when a sibling
repo is absent.
"""
import json
import os
import re
import shutil
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import build_gallery as bg
import build_catalog as bc

PASS = 0
FAIL = 0


def check(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"  FAIL: {msg}")


def _mk_run_dir(d, run_id, workload="chatbot", hardware="h100"):
    os.makedirs(d, exist_ok=True)
    scenario = {"run_id": run_id, "model": "qwen3-14b", "hardware": hardware,
                "gpu_budget": 8, "workload": {"preset": workload},
                "interactivity_floor": {"tok_per_s_per_user": 50, "itl_p99_ms_max": 20}, "headroom": 0.8}
    pareto = {"finalists": [{"label": "4x TP2", "config": {"tp": 2, "num_instances": 4},
              "gpus": 8, "c_use": 24, "at_c_use": {"tokens_per_sec": 1842.0,
              "tokens_per_sec_per_gpu": 230.3, "tok_per_s_per_user": 68.0, "itl_p99_ms": 14.7}}],
              "winner": {"label": "4x TP2", "variant": "", "reason": "test"}}
    json.dump(scenario, open(os.path.join(d, "scenario.json"), "w"))
    json.dump(pareto, open(os.path.join(d, "pareto.json"), "w"))
    json.dump({"totals": {"configs": 3, "runs": 12, "servable": 5}},
              open(os.path.join(d, "experiment.json"), "w"))
    open(os.path.join(d, "runs.jsonl"), "w").close()


def test_winner_with_a_knob_variant():
    print("test_winner_with_a_knob_variant")
    # pareto.json names the winner with its knob delta ("64x TP4xDP2 + EP (least-loaded
    # routing)") because several finalists share a topology once knobs are swept. Matching the
    # bare label once fell back to the LAST finalist and showed the wrong winner on the site.
    tmp = tempfile.mkdtemp()
    try:
        rd = os.path.join(tmp, "qwen3-14b-h100-chatbot-0002")
        _mk_run_dir(rd, "qwen3-14b-h100-chatbot-0002")
        at = {"tokens_per_sec": 2500.0, "tokens_per_sec_per_gpu": 312.5,
              "tok_per_s_per_user": 80.0, "itl_p99_ms": 12.0}
        pareto = {"finalists": [
            {"label": "4x TP2", "variant": "least-loaded routing",
             "config": {"tp": 2, "num_instances": 4}, "gpus": 8, "c_use": 32, "at_c_use": at},
            {"label": "4x TP2", "variant": "", "config": {"tp": 2, "num_instances": 4},
             "gpus": 8, "c_use": 24, "at_c_use": {"tokens_per_sec": 1842.0,
             "tokens_per_sec_per_gpu": 230.3, "tok_per_s_per_user": 68.0, "itl_p99_ms": 14.7}}],
            "winner": {"chosen": "4x TP2 (least-loaded routing)", "label": "4x TP2",
                       "variant": "least-loaded routing", "reason": "test"}}
        json.dump(pareto, open(os.path.join(rd, "pareto.json"), "w"))
        _, row = bg.validate_and_project(rd)
        check(row["winner"]["tps"] == 2500.0,
              f"the knob-variant winner is matched, not the last finalist "
              f"(got tps={row['winner']['tps']})")
        check(row["winner"].get("variant") == "least-loaded routing",
              f"the winner row carries its knob delta (got {row['winner'].get('variant')!r})")
        # every finalist row must carry its variant, or the site cannot tell them apart either
        check(all("variant" in f for f in row["finalists"]),
              "every finalist row carries a variant field")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_winner_mismatch_raises_not_falls_back():
    print("test_winner_mismatch_raises_not_falls_back")
    # A winner that matches no finalist means the report is inconsistent: raise, never guess.
    tmp = tempfile.mkdtemp()
    try:
        rd = os.path.join(tmp, "qwen3-14b-h100-chatbot-0003")
        _mk_run_dir(rd, "qwen3-14b-h100-chatbot-0003")
        pareto = {"finalists": [{"label": "4x TP2", "config": {"tp": 2, "num_instances": 4},
                  "gpus": 8, "c_use": 24, "at_c_use": {"tokens_per_sec": 1842.0,
                  "tokens_per_sec_per_gpu": 230.3, "tok_per_s_per_user": 68.0, "itl_p99_ms": 14.7}}],
                  "winner": {"label": "8x TP1", "variant": "", "reason": "test"}}
        json.dump(pareto, open(os.path.join(rd, "pareto.json"), "w"))
        try:
            bg.validate_and_project(rd)
            check(False, "a named winner matching no finalist should raise")
        except bg.Invalid:
            check(True, "winner that matches no finalist raises Invalid")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_card_floor_names_the_per_user_figure():
    print("test_card_floor_names_the_per_user_figure")
    # #185: the legacy itl_p99 slot holds TPOT, and interactivity_mean is itself the rate, not a TPOT.
    tmp = tempfile.mkdtemp()
    try:
        rd = os.path.join(tmp, "qwen3-14b-h100-chatbot-0005")
        _mk_run_dir(rd, "qwen3-14b-h100-chatbot-0005")
        _, row = bg.validate_and_project(rd)
        check(row["floor"] == "50 tok/s/user (TPOT p99 ≤ 20 ms)", f"legacy floor names TPOT (got {row['floor']!r})")
        for of, want in (("interactivity_mean", "60 tok/s/user (worst-instance interactivity_mean)"),
                         ("tpot_p90_ms", "60 tok/s/user (1000 / worst-instance tpot_p90_ms)")):
            sc = json.load(open(os.path.join(rd, "scenario.json")))
            sc["interactivity_floor"] = {"tok_per_s_per_user": 60, "of": of}
            json.dump(sc, open(os.path.join(rd, "scenario.json"), "w"))
            _, row = bg.validate_and_project(rd)
            check(row["floor"] == want, f"floor on {of} reads {want!r} (got {row['floor']!r})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_gallery_renders_no_standalone_html():
    print("test_gallery_renders_no_standalone_html")
    # The SPA is the only report surface now (#69): the gallery copies the SPA's data files and
    # no longer renders a standalone index.html beside them.
    tmp = tempfile.mkdtemp()
    try:
        rd = os.path.join(tmp, "qwen3-14b-h100-chatbot-0004")
        _mk_run_dir(rd, "qwen3-14b-h100-chatbot-0004")
        out = os.path.join(tmp, "site")
        bg.build(os.path.dirname(rd), out)
        dest = os.path.join(out, "qwen3-14b-h100-chatbot-0004")
        check(not os.path.exists(os.path.join(dest, "index.html")),
              "the gallery no longer renders a standalone index.html (#69)")
        check(os.path.isfile(os.path.join(dest, "scenario.json")),
              "the run's data files are still copied for the SPA")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_build_refuses_to_wipe_reports():
    print("test_build_refuses_to_wipe_reports")
    tmp = tempfile.mkdtemp()
    try:
        reports = os.path.join(tmp, "reports")
        run = os.path.join(reports, "qwen3-14b-h100-chatbot-0004")
        _mk_run_dir(run, "qwen3-14b-h100-chatbot-0004")
        for out in (reports, tmp, run, bg.ROOT, os.path.join(bg.ROOT, "no-such-dir")):
            try:
                bg.build(reports, out)
                check(False, f"--out {out} is refused")
            except SystemExit:
                check(True, f"--out {os.path.basename(out)} is refused")
        check(os.path.isdir(run), "reports/ survives")
        out = os.path.join(tmp, "site")
        bg.build(reports, out)
        check(not os.path.exists(os.path.join(out, "qwen3-14b-h100-chatbot-0004", "runs.jsonl")),
              "the raw runs.jsonl ledger is not published")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_validation():
    print("test_validation")
    tmp = tempfile.mkdtemp()
    try:
        rd = os.path.join(tmp, "qwen3-14b-h100-chatbot-0001")
        _mk_run_dir(rd, "qwen3-14b-h100-chatbot-0001")
        run_id, row = bg.validate_and_project(rd)
        check(run_id == "qwen3-14b-h100-chatbot-0001", "valid run_id projected")
        check(row["winner"]["tps"] == 1842.0, "winner tps projected")
        check(row["hardware"] == "H100", "hardware uppercased")
        check((row["n_runs"], row["n_servable"]) == (12, 5), "experiment totals projected")
        check(row["caveat"] == "", "a coherent ledger carries no caveat")

        # bad run_id (directory name)
        bad = os.path.join(tmp, "Bad_Name!!")
        _mk_run_dir(bad, "x")
        try:
            bg.validate_and_project(bad)
            check(False, "bad dir name should raise")
        except bg.Invalid:
            check(True, "bad dir name raises Invalid")

        # Hardware is validated by FORM, not against an allowlist. An allowlist drifted from the
        # catalog in both directions and, when it was made to READ the catalog, turned this pure
        # offline transform into something that depended on a sibling clone -- so it passed
        # locally and failed in CI, where no ../blis-catalog exists. BLIS already refuses a chip
        # it cannot price (NS-6); what this build needs is that the value is a safe token.
        for hw in ("b200", "b300", "l40s", "gb200-nvl72", "a100-80"):
            ok_dir = os.path.join(tmp, f"qwen3-14b-{hw}-chatbot-0003")
            _mk_run_dir(ok_dir, f"qwen3-14b-{hw}-chatbot-0003", hardware=hw)
            try:
                _, row = bg.validate_and_project(ok_dir)
                check(row["hardware"] == hw.upper(), f"real catalog part {hw!r} is accepted")
            except bg.Invalid as e:
                check(False, f"{hw!r} should be accepted, got {e}")

        # ... while an unsafe value still raises, since hardware reaches file names and the page.
        for hw in ("../etc", "Z Z", "a" * 64, "9bad", ""):
            badhw = os.path.join(tmp, "qwen3-14b-bad-chatbot-0004")
            _mk_run_dir(badhw, "qwen3-14b-bad-chatbot-0004", hardware=hw)
            try:
                bg.validate_and_project(badhw)
                check(False, f"unsafe hardware {hw!r} should raise")
            except bg.Invalid:
                check(True, f"unsafe hardware {hw!r} raises Invalid")
    finally:
        shutil.rmtree(tmp)


def test_build_determinism():
    print("test_build_determinism")
    tmp = tempfile.mkdtemp()
    try:
        reports = os.path.join(tmp, "reports")
        _mk_run_dir(os.path.join(reports, "qwen3-14b-h100-chatbot-0001"), "qwen3-14b-h100-chatbot-0001")
        _mk_run_dir(os.path.join(reports, "qwen3-14b-h200-multidoc-0002"), "qwen3-14b-h200-multidoc-0002",
                    workload="multidoc", hardware="h200")
        o1, o2 = os.path.join(tmp, "s1"), os.path.join(tmp, "s2")
        exp = os.path.join(reports, "qwen3-14b-h100-chatbot-0001", "experiment.json")
        json.dump({"name": "qwen3-14b-h100-chatbot-0001", "totals": {"runs": 1},
                   "scenario": {"slo": {"itl_p99": "20ms"}, "concurrency": [8]},
                   "sweeps": [{"name": "s", "narrative": "n", "rows": [
                       {"concurrency": 8, "config": {"tp": 2, "num_instances": 4, "concurrency": 8},
                        "servable": True, "tokens_per_sec_per_gpu": 230.3}]}]}, open(exp, "w"))
        rows = bg.build(reports, o1)
        bg.build(reports, o2)
        e1 = os.path.join(o1, "qwen3-14b-h100-chatbot-0001", "explore.json")
        check(os.path.exists(e1), "a report with sweeps gets an explore.json beside its page")
        check(os.path.exists(e1) and open(e1).read() == open(e1.replace(o1, o2)).read(),
              "explore.json byte-identical across builds (determinism)")
        check(not os.path.exists(os.path.join(o1, "qwen3-14b-h200-multidoc-0002", "explore.json")),
              "a report without sweeps gets no explore.json")
        d1 = open(os.path.join(o1, "scenarios.json")).read()
        check(d1 == open(os.path.join(o2, "scenarios.json")).read(),
              "scenarios.json byte-identical across builds (determinism)")
        check([r["run_id"] for r in rows] == sorted(r["run_id"] for r in rows), "rows sorted by run_id")
        check(all("records" not in r for r in json.loads(d1)),
              "run records are not inlined; the explorer loads its own explore.json")
        # A rebuild into the same dir must not keep files from a report that is gone.
        shutil.rmtree(os.path.join(reports, "qwen3-14b-h200-multidoc-0002"))
        bg.build(reports, o1)
        check(not os.path.exists(os.path.join(o1, "qwen3-14b-h200-multidoc-0002")),
              "a removed report leaves nothing behind in the output")
    finally:
        shutil.rmtree(tmp)


def test_catalog_workload_kinds():
    """The two arms of the catalog's workloads/ namespace, on a fixture.

    test_catalog() below reads the real sibling repos, which are ABSENT in CI, so its
    workload assertions never run there. These do: a hand-built catalog with one shape
    and one replay pins the projection contract hermetically.
    """
    tmp = tempfile.mkdtemp()
    try:
        wdir = os.path.join(tmp, "catalog", "workloads")
        os.makedirs(wdir)
        with open(os.path.join(wdir, "sharegpt.yaml"), "w", encoding="utf-8") as f:
            f.write("prefix_tokens: 0\n"
                    "prompt: {tokens: 208, tokens_stdev: 231, tokens_min: 4, tokens_max: 1013}\n"
                    "output: {tokens: 185, tokens_stdev: 190, tokens_min: 4, tokens_max: 979}\n")
        # the replay arm, shaped as blis-catalog's agentx-mvp.yaml is
        with open(os.path.join(wdir, "agentx-mvp.yaml"), "w", encoding="utf-8") as f:
            f.write('_comment: "provenance prose the loader discards"\n'
                    "replay:\n"
                    "  scenario: inferencex-agentx-mvp\n"
                    "  harness_version: 0.12.0\n"
                    "  corpus:\n"
                    "    loader: semianalysis_cc_traces_weka_062126_256k\n"
                    "    source:\n"
                    "      huggingface: semianalysisai/cc-traces-weka-062126-256k\n"
                    "      revision: 8fecd2fc56694469f758f0afbbb6335ad3043740\n"
                    "  category: coding\n"
                    '  thinking: "on"\n')
        wl = {w["name"]: w for w in bc.build(tmp)["workloads"]}
        check(set(wl) == {"sharegpt", "agentx-mvp"}, "both workload arms are projected")

        sg = wl["sharegpt"]
        check(sg["kind"] == "shape", "a prompt/output file projects as a shape")
        check((sg["isl_mean"], sg["osl_mean"]) == (208, 185), "shape ISL/OSL means projected")
        check(sg["scenario"] is None and sg["corpus"] is None, "a shape carries no replay provenance")

        ax = wl["agentx-mvp"]
        check(ax["kind"] == "replay", "a top-level replay: file projects as a replay")
        check(ax["scenario"] == "inferencex-agentx-mvp", "replay scenario projected")
        check(ax["corpus"] == "semianalysisai/cc-traces-weka-062126-256k", "replay corpus projected")
        check(ax["corpus_revision"] == "8fecd2fc", "corpus revision shortened for display")
        check(ax["harness_version"] == "0.12.0", "harness version projected as a string")
        check(ax["thinking"] == "on", "thinking projected as text, never a bool")
        # the point of the fix: absent distributions must stay absent, not read as 0
        check(ax["isl_mean"] is None and ax["osl_mean"] is None and ax["prefix_tokens"] is None,
              "a replay states no ISL/OSL distribution and no scalar prefix")
    finally:
        shutil.rmtree(tmp)


def test_fetch_fields_reads_both_engines_at_the_pinned_commit():
    """Since M3.2 the engine field lists are files of inference-sim at BLIS_SHA (engines/vllm and
    engines/sglang); there is no engine pin of its own."""
    print("test_fetch_fields_reads_both_engines_at_the_pinned_commit")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import fetch_fields
    sha = "0" * 40
    check(fetch_fields.fields_url(sha, "engines/vllm/fields.json")
          == f"https://raw.githubusercontent.com/inference-sim/inference-sim/{sha}/engines/vllm/fields.json", "url")
    check([k for k, _, _ in fetch_fields.ENGINES] == ["vllm", "sglang"], "both engines")
    check(re.fullmatch(r"[0-9a-f]{40}", fetch_fields.pinned_sha()) is not None, "BLIS_SHA is a commit")


def test_clone_stack_fetches_the_pinned_commit_sparsely():
    """scripts/clone_stack.sh fetches BLIS_SHA (a commit, not a ref) with only substrate/catalog and
    substrate/registry checked out, and refuses a checkout that is not the pinned commit."""
    print("test_clone_stack_fetches_the_pinned_commit_sparsely")
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "src")
        def git(*a, cwd=src):
            return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                                   *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
        os.makedirs(os.path.join(src, "substrate", "catalog"))
        os.makedirs(os.path.join(src, "substrate", "registry"))
        os.makedirs(os.path.join(src, "sim"))
        git("init", "-q", "-b", "main")
        for rel in ("substrate/catalog/a", "substrate/registry/b", "sim/c"):
            open(os.path.join(src, rel), "w").write("x")
        git("add", "."); git("commit", "-qm", "c0")
        sha = git("rev-parse", "HEAD")
        git("config", "uploadpack.allowAnySHA1InWant", "true")
        script = open(os.path.join(ROOT, "scripts", "clone_stack.sh")).read()
        # point the script at the local repository and a pin file naming its commit
        fake = os.path.join(tmp, "repo")
        os.makedirs(os.path.join(fake, "scripts"))
        open(os.path.join(fake, "pins.env"), "w").write(f"BLIS_REF={sha}\nBLIS_SHA={sha}\n")
        script = script.replace("https://github.com/inference-sim/inference-sim.git", "file://" + src)
        open(os.path.join(fake, "scripts", "clone_stack.sh"), "w").write(script)
        dest = os.path.join(tmp, "out")
        r = subprocess.run(["sh", os.path.join(fake, "scripts", "clone_stack.sh"), dest], capture_output=True, text=True)
        check(r.returncode == 0, f"clone_stack: {r.stderr}")
        check(os.path.exists(os.path.join(dest, "substrate", "catalog", "a")), "catalog checked out")
        check(not os.path.exists(os.path.join(dest, "sim", "c")), "the rest of the tree is not")
        open(os.path.join(fake, "pins.env"), "w").write(f"BLIS_REF={sha}\nBLIS_SHA={'1' * 40}\n")
        r = subprocess.run(["sh", os.path.join(fake, "scripts", "clone_stack.sh"), os.path.join(tmp, "bad")],
                           capture_output=True, text=True)
        check(r.returncode != 0, "a checkout that is not the pinned commit is refused")


def test_derived_pins_match_gomod():
    """The derived block in pins.env must equal what inference-sim's go.mod says at BLIS_REF.

    This is the guard for the drift that motivated sync_pins.py: KERNEL_REF was a hand-typed line
    reading v0.3.0 while inference-sim v0.15.0's go.mod requires blis-latency-kernel v0.5.0. A
    stale cost-model version misreports what priced a latency number, so it has to be mechanical.

    SKIPS when ../inference-sim is absent -- a contributor without the sibling checkout cannot
    derive anything, and blocking them would be worse than trusting the committed block. CI clones
    the pin, so the check still runs where it matters. That asymmetry is deliberate.
    """
    print("test_derived_pins_match_gomod")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import sync_pins

    repo = os.path.join(ROOT, os.pardir, "inference-sim")
    if not os.path.isdir(os.path.join(repo, ".git")):
        print("  (skipped: no ../inference-sim checkout to derive from)")
        return

    pins = bc.read_pins()
    ref = pins.get("BLIS_SHA")
    try:
        derived = sync_pins.derive(ref, repo)
    except LookupError:
        print(f"  (skipped: {ref} not readable in ../inference-sim)")
        return

    for key, want in sorted(derived.items()):
        check(pins.get(key) == want,
              f"pins.env {key}={pins.get(key)!r} but go.mod at {ref} says {want!r} "
              f"-- run: python3 -I scripts/sync_pins.py")
    # A key pins.env states that go.mod no longer does would publish a dependency the pinned
    # binary does not have.
    for key in sync_pins.DERIVED.values():
        if key in pins:
            check(key in derived,
                  f"pins.env states {key} but go.mod at {ref} has no such dependency")

    # The block must be machine-generated, so the markers have to survive edits to the file.
    with open(os.path.join(ROOT, "pins.env"), encoding="utf-8") as f:
        text = f.read()
    check(sync_pins.BEGIN in text and sync_pins.END in text,
          "pins.env lost the generated derived-pins block markers")
    # ...and the hand-pinned refs must NOT be inside it, or a regeneration would clobber them.
    _, _, rest = text.partition(sync_pins.BEGIN)
    block, _, _ = rest.partition(sync_pins.END)
    assigned = {ln.partition("=")[0].strip() for ln in block.splitlines()
                if ln.strip() and not ln.strip().startswith("#") and "=" in ln}
    for key in ("BLIS_REF", "BLIS_SHA"):
        check(key not in assigned,
              f"{key} is hand-pinned and must live outside the generated block")
    # Conversely every assignment inside the block must be a derived key, or sync_pins would
    # silently drop a hand-pin on the next regeneration.
    check(assigned <= set(sync_pins.DERIVED.values()),
          f"generated block assigns non-derived keys: {sorted(assigned - set(sync_pins.DERIVED.values()))}")


def test_displayed_stack_survives_a_fresh_clone():
    """Every row of the footer's dependency stack must come from pins.env.

    The regression this guards is the one already fixed for inference-sim, left in place for its
    two neighbours: `versions["blis-catalog"]` / `["blis-registry"]` are a `git describe` of
    ../blis-catalog and ../blis-registry, and NOTHING clones those as siblings in CI --
    actions/checkout takes this repo alone. So both pills read the literal string "absent" on the
    deployed site, while a developer with sibling checkouts saw real numbers locally and could not
    reproduce it.

    Asserted against a siblings dir that does not exist, which is exactly the CI condition.
    """
    print("test_displayed_stack_survives_a_fresh_clone")
    pins = bc.read_pins()
    cat = bc.build("/nonexistent-siblings-xyz")
    stack = cat["stack"]

    # the flat `versions` map is left as it was -- it still degrades to "absent", by design
    check(cat["versions"]["blis-substrate"] == "absent",
          "precondition: without a checkout the describe yields 'absent'")

    want = {
        # The ROOT is deliberately NOT BLIS_REF. It is what PRICED the committed reports, which is
        # what _priced_by resolves: a bumped pin did not price the older reports, so publishing
        # the pin here would claim a simulator priced runs it never saw. The DEPS below are the
        # pin, because they describe the stack that pin resolves to. Both halves still have to
        # come from pins.env rather than a sibling describe, which is this test's subject.
        "inference-sim": bc._priced_by(pins),
        "blis-substrate": pins.get("SUBSTRATE_REF"),
        "blis-vllm": pins.get("VLLM_REF"),
        "llm-d-router": pins.get("ROUTER_REF"),
    }
    rows = [stack["root"]] + list(stack["deps"])
    # Not a fixed count: a derived dep legally absent from go.mod at the pinned ref (blis-vllm
    # before BLIS v0.14.0) yields no row at all. So assert against what pins.env actually states.
    expected = {k for k, v in want.items() if v}
    check({r["name"] for r in rows} == expected,
          f"stack rows {sorted(r['name'] for r in rows)} != pinned {sorted(expected)}")
    for row in rows:
        exp = want.get(row["name"])
        check(exp, f"unexpected stack row {row['name']!r} (no pins.env key states it)")
        check(row["version"] == exp,
              f"{row['name']} should show the pinned {exp!r}, got {row['version']!r}")
        check("absent" not in row["version"],
              f"{row['name']} reads 'absent' on a fresh clone -- it must come from pins.env")
        check(row["note"], f"{row['name']} should carry a note saying what it does")

    # BLIS is the root; the rest are what it resolves to, never peers of it
    check(stack["root"]["name"] == "inference-sim",
          "the simulator binary is the root dependency, not one of several peers")
    # The substrate has a row only while pins.env pins it (before M3.2); after, it is a directory of
    # inference-sim and the root row stands for it.
    check(("blis-substrate" in [d["name"] for d in stack["deps"]]) == bool(pins.get("SUBSTRATE_REF")),
          "the substrate has a row exactly when pins.env pins it separately")


def test_pins_are_the_single_source_of_the_sim_version():
    """pins.env is the authority for "which simulator priced these reports".

    Three surfaces have to agree, or the site publishes a version that no run was made with:
      * pins.env            -- BLIS_REF / BLIS_SHA (read by build_catalog + the workflow)
      * SETUP.md            -- what a human clones by hand
      * run-experiment.yml  -- what CI clones; it must source pins.env, not hard-code a ref

    The regression this guards: `versions["inference-sim"]` used to be a `git describe` of an
    ambient ../inference-sim checkout. Nothing is ingested from that repo, so the pill published
    whatever branch a developer left lying around (v0.7.10-40-g220aa1dd, off the pinned tag's
    ancestry entirely), and read "absent" in CI, which clones the pin to ./upstream instead.
    """
    print("test_pins_are_the_single_source_of_the_sim_version")
    pins = bc.read_pins()
    ref, sha = pins.get("BLIS_REF"), pins.get("BLIS_SHA")
    check(bool(ref) and bool(sha), "pins.env must define BLIS_REF and BLIS_SHA")
    check(len(sha or "") == 40, "BLIS_SHA should be a full 40-char commit sha")

    # The pill names what PRICED the committed reports, and is never a description of some
    # sibling checkout. While no report predates the pin those are the same string; a pin bump
    # makes them diverge, and then publishing BLIS_REF would claim the new simulator priced runs
    # it never saw. So the reports are asked first, via their recorded pinned_stack.blis.
    cat = bc.build("/nonexistent-siblings-xyz")
    pill = cat["versions"]["inference-sim"]
    check("absent" not in pill,
          "the sim version must not depend on a sibling checkout being present")
    recorded = []
    rdir = os.path.join(ROOT, "reports")
    if os.path.isdir(rdir):
        for name in sorted(os.listdir(rdir)):
            p = os.path.join(rdir, name, "scenario.json")
            if not os.path.isfile(p):
                continue
            with open(p) as f:
                got = ((json.load(f).get("pinned_stack") or {}).get("blis"))
            if got and got not in recorded:
                recorded.append(got)
    for v in recorded:
        check(v in pill, f"a report priced by {v} must be represented in the pill, got {pill!r}")

    # ...and the three branches of that rule, on synthetic report dirs rather than the real
    # gallery, so the test keeps meaning after the next pin bump.
    tmp = tempfile.mkdtemp()
    try:
        def _report(name, blis):
            d = os.path.join(tmp, name)
            os.makedirs(d)
            with open(os.path.join(d, "scenario.json"), "w") as f:
                json.dump({"pinned_stack": {"blis": blis}}, f)

        pin = {"BLIS_REF": "v9.9.9"}
        empty = os.path.join(tmp, "no-reports-here")
        os.makedirs(empty)
        check(bc._priced_by(pin, empty) == "v9.9.9",
              "with no committed report to go on, the pill falls back to the pin")
        check("unpinned" in bc._priced_by({}, empty),
              "with neither a pin nor a report, the pill says so instead of guessing")
        _report("a", "v9.9.9")
        _report("b", "v9.9.9")
        check(bc._priced_by(pin, tmp) == "v9.9.9",
              "reports that all agree with the pin publish as that one version")
        _report("c", "v9.9.8")
        check(bc._priced_by(pin, tmp) == "v9.9.9, v9.9.8",
              "a gallery spanning two simulators must name both, pin first, not read as one")
        check(bc._priced_by({"BLIS_REF": "v9.9.7"}, tmp) == "v9.9.9, v9.9.8",
              "a pin nothing was priced by is not published as having priced anything")
    finally:
        shutil.rmtree(tmp)

    # SETUP.md documents the same pin a human would clone
    with open(os.path.join(ROOT, "SETUP.md")) as f:
        setup = f.read()
    check(". ./pins.env" in setup and 'fetch -q --depth 1 origin "$BLIS_REF"' in setup and '"$BLIS_SHA"' in setup,
          "SETUP.md should clone and verify what pins.env pins, by sourcing it")
    check(ref not in setup and sha not in setup,
          "SETUP.md should not copy the pinned release or commit (X23): pins.env is the one place")

    # CI must read pins.env rather than carry its own copy of the refs.
    with open(os.path.join(ROOT, ".github", "workflows", "run-experiment.yml")) as f:
        exp_wf = f.read()
    check(". ./pins.env" in exp_wf, "run-experiment.yml should source pins.env")
    check('"$BLIS_REF"' in exp_wf, "run-experiment.yml should take BLIS_REF from pins.env")
    check(f"--branch {ref} " not in exp_wf,
          "run-experiment.yml hard-codes the sim ref; source it from pins.env instead")
    # It must CHECK the sha, by reading it from pins.env -- a literal sha here would be a second
    # copy of the pin, which is the drift pins.env exists to prevent.
    check("$BLIS_SHA" in exp_wf, "run-experiment.yml should verify BLIS_SHA from pins.env")
    check(sha not in exp_wf, "run-experiment.yml hard-codes the sha; read it from pins.env")

    # ...and the SWEEPER must check it too, not just CI. The gap this closes: only the
    # workflows verified BLIS_SHA, so `grep BLIS_SHA scripts/run_experiment.py` came back empty
    # and a contributor sweeping locally against an off-pin binary got real-looking numbers with
    # nothing in the output to say so. CI still refuses outright (it verifies on clone, above);
    # the runner WARNS, because testing against an unreleased simulator is a legitimate thing to
    # do locally and is how a pin bump gets evaluated at all.
    import run_experiment
    # The check compares a COMMIT to BLIS_SHA. It must not compare the binary digest: the same
    # tag builds to different bytes per toolchain, so a digest pin would fire on honest builds
    # (v0.12.0 is recorded with two different digests across the committed reports alone).
    with open(os.path.join(ROOT, "pins.env")) as f:
        pins_txt = f.read()
    check("BLIS_DIGEST" not in pins_txt and "BLIS_SHA256" not in pins_txt,
          "pins.env must not pin a binary DIGEST: it is build-dependent, so it would be wrong "
          "for every contributor but the one who wrote it (see test_experiment's PinCheck)")
    on_pin = {"blis": ref, "resolved": {"blis": {"sha256": "ab" * 32, "commit": sha}}}
    check(run_experiment.blis_pin_warning(on_pin, pins) == "",
          "a binary built from the pinned commit must not warn")
    off = {"blis": ref, "resolved": {"blis": {"sha256": "ab" * 32, "commit": "c" * 40}}}
    check(bool(run_experiment.blis_pin_warning(off, pins)),
          "a binary built from another commit must warn")

    # The validator reads setting names and catalog identities from the pinned binary, so the
    # binary must be built BEFORE the validate step, and the step must pass it.
    build_at = exp_wf.find("scripts/build_blis.sh")
    validate_at = exp_wf.find("validate_experiment.py")
    check(build_at != -1 and validate_at != -1 and build_at < validate_at,
          "run-experiment.yml must build the simulator BEFORE validating, so the validator can "
          "read the setting names and catalog identities from it")
    check('validate_experiment.py "$SPEC" --blis "$BLIS_BIN"' in exp_wf,
          "run-experiment.yml should validate WITH --blis")

    # The schema/validator agreement tests SKIP when jsonschema is absent, so the job that runs
    # them has to install it -- otherwise the drift guard quietly becomes a no-op and the
    # published schema can fall behind with CI still green (susiejojo review on #22).
    # Match the pip INVOCATION, not the word: a comment mentioning jsonschema would satisfy a
    # bare substring check while the package went uninstalled.
    with open(os.path.join(ROOT, ".github", "workflows", "checks.yml")) as f:
        checks_wf = f.read()
    installs = [ln.strip() for ln in checks_wf.splitlines() if "pip install" in ln]
    check(installs and all("--require-hashes -r requirements.txt" in ln for ln in installs),
          "every checks.yml job installs the hash-locked requirements.txt (X21)")
    with open(os.path.join(ROOT, "requirements.txt")) as f:
        locked = f.read()
    check("jsonschema==" in locked and "pyyaml==" in locked,
          "requirements.txt locks pyyaml and jsonschema, or SchemaAgreesWithValidator skips in CI")

    # GUIDANCE must not restate a superseded version. A doc that tells a contributor to clone a
    # ref the stack no longer uses is worse than one saying nothing: SETUP.md was correct at
    # v0.12.0 while two other docs still read "build v0.10.0 ... catalog 0.2.1",
    # and nothing failed, because only SETUP.md was checked (qa-review on #22, F2/F3).
    #
    # Historical statements are legitimate and stay: a dated measurement, a "removed in vX" note,
    # a recorded pinned_stack. So this reads only the *instructional* surfaces and asks that any
    # version they name is one pins.env actually pins.
    pinned_refs = {pins.get(k) for k in ("BLIS_REF", "SUBSTRATE_REF", "KERNEL_REF")}
    superseded = {"v0.10.0", "0.2.1", "v0.1.1"} - pinned_refs
    for rel in ("README.md", os.path.join("experiments", "README.md"),
                os.path.join("experiments", "CONTRIBUTING.md")):
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            text = f.read()
        for stale in sorted(superseded):
            check(stale not in text,
                  f"{rel} names superseded ref {stale}; cite pins.env instead of a version")


def test_pins_name_no_independent_catalog_or_registry():
    """CFG-1: a committed report is priced with the pinned release's embedded data, so pins.env has
    no catalog or registry pin of its own, and no workflow clones either repository."""
    print("test_pins_name_no_independent_catalog_or_registry")
    pins = bc.read_pins()
    check("CATALOG_REF" not in pins and "REGISTRY_REF" not in pins,
          "pins.env pins a catalog or registry apart from the release that embeds them")
    check(not any(pins.get(k) for k in ("SUBSTRATE_REF", "VLLM_REF", "SGLANG_REF")),
          "the substrate and the engines are directories of inference-sim (M3.2): pins.env pins none of them")
    wf = os.path.join(ROOT, ".github", "workflows")
    for fn in sorted(os.listdir(wf)):
        with open(os.path.join(wf, fn)) as f:
            text = f.read()
        check("blis-catalog.git" not in text and "blis-registry.git" not in text,
              f"{fn} clones the legacy catalog or registry repository")
        if "run_experiment.py" in text or "blis_pin.py regen" in text or "blis_pin.py smoke" in text:
            check("--data-override" not in text, f"{fn} would price a committed report with overridden data")


def test_lexicon_mirror_is_in_sync():
    """The shared report vocabulary (issue #13) lives at report/lexicon.json; web/src/lexicon.json
    is a byte-identical mirror, because Vite cannot import from outside web/. A mirror that drifts
    is worse than no sharing at all -- it looks shared and is not -- so the build fails on it."""
    print("test_lexicon_mirror_is_in_sync")
    canon = os.path.join(ROOT, "report", "lexicon.json")
    mirror = os.path.join(ROOT, "web", "src", "lexicon.json")
    check(os.path.exists(canon), "report/lexicon.json is missing")
    if not os.path.exists(mirror):
        check(False, "web/src/lexicon.json is missing (copy report/lexicon.json over it)")
        return
    with open(canon, "rb") as a, open(mirror, "rb") as b:
        ca, cb = a.read(), b.read()
    check(ca == cb, "web/src/lexicon.json has drifted from report/lexicon.json; "
                    "copy the canonical file over it")
    lex = json.loads(ca)
    # the dashboard and the report both key off these, so a rename here must be deliberate
    check(lex["objective"]["key"] == "tpg", "the shared objective is no longer tok/s per GPU")
    for key in lex["operating_columns"]:
        src = lex["metrics"].get(key) or lex["facets"].get(key, {})
        check(bool(src.get("label")), f"operating column {key} has no label")
        check(bool(src.get("help")), f"operating column {key} has no help text")


def test_catalog():
    print("test_catalog")
    cat = bc.build(os.path.join(ROOT, os.pardir, "blis-substrate"))
    # against a blis-substrate checkout beside this repo if present; else graceful empty
    if cat["models"]:
        names = {m["name"] for m in cat["models"]}
        check("qwen3-14b" in names, "qwen3-14b in catalog")
        q = next(m for m in cat["models"] if m["name"] == "qwen3-14b")
        check(q["arch"] == "dense" and q["layers"] == 40, "qwen3-14b dense/40 layers")
        glm = next((m for m in cat["models"] if m["name"] == "glm-5.3-flash"), None)
        if glm:
            check(glm["arch"] == "MoE" and glm["experts"] == 288, "glm-5.3-flash MoE/288 experts")
        hw = {h["name"] for h in cat["hardware"]}
        check("h100" in hw and "h200" in hw, "h100/h200 in hardware")
        wl = {w["name"] for w in cat["workloads"]}
        # The four shape presets are the floor, not the ceiling: the catalog's workloads/
        # namespace also carries trace-driven entries (agentx-mvp, and more over time), so
        # asserting an exact set made this test fail the moment upstream added one. Assert
        # the presets are present and every entry is projected, which is the contract.
        check(wl >= {"chatbot", "summarization", "contentgen", "multidoc"},
              "the four shape presets are all present")
        check(all(w["kind"] in ("shape", "replay") for w in cat["workloads"]),
              "every workload is projected as a shape or a replay")
        shapes = [w for w in cat["workloads"] if w["kind"] == "shape"]
        check(all(w["isl_mean"] and w["osl_mean"] for w in shapes),
              "every shape states prompt and output means")
        for w in cat["workloads"]:
            if w["kind"] != "replay":
                continue
            # a replay's provenance is the only thing worth showing about it, so it must
            # project; its distributions must stay absent rather than read as zeros
            check(w["scenario"] and w["corpus"], f"replay {w['name']} projects scenario + corpus")
            check(w["isl_mean"] is None and w["prefix_tokens"] is None,
                  f"replay {w['name']} states no ISL/OSL distribution")
        sg = next((w for w in cat["workloads"] if w["name"] == "sharegpt"), None)
        if sg:  # present once blis-catalog#(sharegpt) lands; skipped against an older checkout
            # 223/200, the MEASURED pair the catalog states, with its provenance in the file:
            # ShareGPT_V3_unfiltered_cleaned_split.json under Qwen/Qwen2.5-14B, vLLM's three-rule
            # filter (min_len 4, max_prompt_len 1024 on the prompt ALONE, max_total_len 2048), over
            # the 82,744 qualifying pairs. The old 208/185 here predates https://github.com/inference-sim/blis-catalog/issues/44 landing
            # the measurement; reading the 1024 as a COMBINED cap is the specific error that review
            # caught, and its signature is osl_max ~979 instead of the correct 1917.
            check(sg["kind"] == "shape" and sg["isl_mean"] == 223 and sg["osl_mean"] == 200,
                  f"sharegpt preset projects its measured ISL/OSL "
                  f"(got {sg.get('isl_mean')}/{sg.get('osl_mean')}, expected 223/200)")
    else:
        print("  (sibling repos absent — catalog empty; that is the graceful path)")

    # graceful degradation: nonexistent siblings
    empty = bc.build("/nonexistent-siblings-xyz")
    check(empty["models"] == [] and empty["versions"]["blis-substrate"] == "absent",
          "absent siblings -> empty catalog + 'absent' version")


def test_workflows_sane():
    print("test_workflows_sane")
    import yaml as _yaml
    pg = os.path.join(ROOT, ".github", "workflows", "pages.yml")
    ptxt = open(pg).read()
    check(_yaml.safe_load(ptxt) is not None, "pages.yml parses")
    pdoc = _yaml.safe_load(ptxt)
    deploy_if = pdoc["jobs"]["deploy"]["if"]
    check("refs/heads/main" in deploy_if and "push" in deploy_if, "live publish gated to main pushes")
    check("clean-exclude: pr-preview/" in ptxt, "live publish keeps the PR previews")
    main_push = next(st for st in pdoc["jobs"]["deploy"]["steps"]
                     if "github-pages-deploy-action@" in st.get("uses", ""))
    check(main_push["with"].get("force") is False,
          "live publish rebases instead of force-pushing over a concurrent preview")
    deploy_uses = [st.get("uses", "") for st in pdoc["jobs"]["deploy"]["steps"]]
    check(any(u.startswith("actions/checkout@") for u in deploy_uses),
          "live publish checks out the repo (the deploy action needs a git working tree)")
    preview_if = pdoc["jobs"]["preview"]["if"]
    check("head.repo.full_name == github.repository" in preview_if,
          "PR previews are same-repo only (no fork build published)")
    check("umbrella-dir: pr-preview" in ptxt, "PR previews live under pr-preview/, apart from the root")
    # The deploy comment is posted by our own step, gated on our own wait (pr-preview-action's
    # wait fails when a newer gh-pages push supersedes the build), so check that chain.
    psteps = pdoc["jobs"]["preview"]["steps"]
    wait = next((st for st in psteps if st.get("id") == "wait-pages"), {})
    comment = next((st for st in psteps if "sticky-pull-request-comment@" in st.get("uses", "")), {})
    check("pages/builds" in wait.get("run", "") and "built" in wait.get("run", "")
          and "steps.wait-pages.outcome == 'success'" in comment.get("if", "")
          and comment.get("with", {}).get("header") == "pr-preview"
          and "-X POST" in wait.get("run", "")
          and pdoc["jobs"]["preview"]["permissions"].get("pages") == "write",
          "the preview comment waits for the Pages build (and may request one Pages skipped)")
    check('grep -m1 "^$tip "' in wait.get("run", "") and 'grep -q "^$tip errored' not in wait.get("run", ""),
          "the tip-errored fail-fast reads only the tip's newest build, so a queued rebuild resets it")
    check("github.event.pull_request.number" in str(pdoc["concurrency"]["group"]),
          "pages runs are grouped per PR, so batch PRs don't cancel each other's previews")

    # CI checks product correctness only: an edit of a pull request's title or body starts no run
    # of checks.yml, pin-compat.yml or the others (#140, #141), and nothing runs on a schedule of
    # the shared process checks. Two workflows listen for `edited`: ci-retarget.yml, which does
    # nothing unless the base changed, and blis.yml, because the pinned shared check still reads the
    # pull request's title and body (a text check must see a text edit).
    wfd = os.path.join(ROOT, ".github", "workflows")
    for fn in sorted(os.listdir(wfd)):
        wdoc = _yaml.safe_load(open(os.path.join(wfd, fn)))
        pr_types = ((wdoc.get(True) or {}).get("pull_request") or {}).get("types") or []
        check(("edited" in pr_types) == (fn in ("ci-retarget.yml", "blis.yml")),
              f"{fn}: only ci-retarget.yml and blis.yml run on an edit")
        check("pull_request.body" not in open(os.path.join(wfd, fn)).read(), f"{fn} reads no pull request text")
    blis_wf = _yaml.safe_load(open(os.path.join(wfd, "blis.yml")))
    check("schedule" not in blis_wf[True] and "nightly" not in blis_wf["jobs"],
          "blis.yml has no scheduled nightly job")
    check("github.event.changes.base" in _yaml.safe_load(open(os.path.join(wfd, "ci-retarget.yml")))["jobs"][
          "dispatch-checks"]["if"], "ci-retarget.yml acts only on a change of base")

    # The deterministic sweeper needs no approval gate (no LLM in the path), but it must still
    # never write to main or publish: its only output is a bot PR.
    rx = os.path.join(ROOT, ".github", "workflows", "run-experiment.yml")
    rtxt = open(rx).read()
    check(_yaml.safe_load(rtxt) is not None, "run-experiment.yml parses")
    check("pull-requests: write" in rtxt, "run-experiment opens a PR rather than pushing to main")
    check("--base main --head" in rtxt, "run-experiment targets main through a PR")
    check("pages: write" not in rtxt, "run-experiment never publishes directly")
    check("validate_experiment.py" in rtxt, "run-experiment validates before building BLIS")
    check("pins.env" in rtxt, "run-experiment builds the pinned stack from pins.env")
    # The bot PR is deterministic sweeper output, not LLM output, so it carries no
    # LLM-attribution footer.
    check("Generated with [Claude Code]" not in rtxt, "run-experiment's bot PR claims no LLM authorship")

    # A job that pushes a bot branch must check out the default branch: a branch cut from the
    # triggering commit carries its workflow files, and once main's differ GITHUB_TOKEN's push is
    # refused (run 41486677858 lost three batch PRs to this after a 10h sweep).
    wfdir = os.path.join(ROOT, ".github", "workflows")
    for fn in sorted(os.listdir(wfdir)):
        doc = _yaml.safe_load(open(os.path.join(wfdir, fn)))
        for jname, job in (doc.get("jobs") or {}).items():
            steps = job.get("steps") or []
            if not any("git push origin" in (st.get("run") or "") for st in steps):
                continue
            co = next((st for st in steps if st.get("uses", "").startswith("actions/checkout@")), {})
            ref = (co.get("with") or {}).get("ref")
            # The default branch, or (regen-reports.yml only) the dispatch's `base`: that job cuts a
            # new branch only from the default branch, and onto any other base it pushes its
            # reports/-only commits to the existing branch itself (`HEAD:$BASE_BRANCH`).
            text = open(os.path.join(wfdir, fn)).read()
            ok = ref == "${{ github.event.repository.default_branch }}" or (
                fn == "regen-reports.yml"
                and ref == "${{ github.event.inputs.base || github.event.repository.default_branch }}"
                and 'git push origin "HEAD:$BASE_BRANCH"' in text
                and "COMMIT_TO_BASE: ${{ (github.event.inputs.base || github.event.repository.default_branch) != github.event.repository.default_branch }}" in text)
            check(ok, f"{fn} job {jname} pushes a branch, so it must branch from the default branch")

    ck = os.path.join(ROOT, ".github", "workflows", "checks.yml")
    ctxt = open(ck).read()
    check(_yaml.safe_load(ctxt) is not None, "checks.yml parses")
    check("validate_experiment.py experiments/" in ctxt,
          "checks.yml validates every committed experiment spec")
    check("test_experiment.py" in ctxt, "checks.yml runs the experiment pipeline tests")


# A P/D EndpointPickerConfig with a prefix-based decider, the shape of the router's reference file.
PD_ARM = """apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: approx-prefix-cache-producer
- type: prefix-cache-scorer
- type: queue-scorer
- type: prefill-filter
- type: decode-filter
- type: max-score-picker
- type: prefix-based-pd-decider
  parameters:
    nonCachedTokens: 256
- type: disagg-profile-handler
  parameters:
    deciders:
      prefill: prefix-based-pd-decider
schedulingProfiles:
- name: prefill
  plugins:
  - pluginRef: prefill-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 2
  - pluginRef: queue-scorer
    weight: 1
- name: decode
  plugins:
  - pluginRef: decode-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 2
  - pluginRef: queue-scorer
    weight: 1
"""


def test_explore_data():
    """explore.json: rows share one key list, router arms resolve to their parsed chain."""
    print("test_explore_data")
    import explore_data
    import run_blis
    tmp = tempfile.mkdtemp()
    try:
        rd = os.path.join(tmp, "m-h100-x")
        os.makedirs(os.path.join(rd, "routing"))
        arm = ("# GENERATED by scripts/run_experiment.py from routing/pd-prefix.yaml.\n"
               "# Overrides: prefix-based-pd-decider nonCachedTokens 256\n"
               + PD_ARM)
        open(os.path.join(rd, "routing", "pd-prefix-0123456789.yaml"), "w").write(arm)
        row = lambda cfg, ok: {"concurrency": 8, "config": dict(cfg, concurrency=8), "servable": ok,
                               "tokens_per_sec_per_gpu": 10.0, "tokens_per_sec": 80.0,
                               "tok_per_s_per_user": 30.0, "itl_p99_ms": 12.0, "ttft_p99_ms": 400.0}
        exp = {"name": "m-h100-x", "scenario": {"slo": {"itl_p99": "20ms"}, "concurrency": [8]},
               "totals": {"runs": 2}, "sweeps": [
                   {"name": "colo", "narrative": "n1", "configs": 1, "rows": [
                       row({"tp": 8, "num_instances": 1}, True)]},
                   {"name": "pd", "narrative": "n2", "configs": 1, "rows": [
                       row({"prefill_tp": 8, "prefill_instances": 1, "decode_tp": 8, "decode_instances": 1,
                            "router_config": "reports/m-h100-x/routing/pd-prefix-0123456789.yaml"}, False)
                       | {"variant": "pd-prefix (nonCachedTokens 256)"}]}]}
        json.dump(exp, open(os.path.join(rd, "experiment.json"), "w"))
        d = explore_data.build(rd)
        width = 2 + len(d["keys"]) + len(d["metrics"]) + 1
        check(all(len(r) == width for r in d["rows"]), "every row has sweep, load, keys, metrics, ok")
        ki = 2 + d["keys"].index("router_config")
        check(d["rows"][1][ki] == "pd-prefix-0123456789", "router_config is reduced to the arm id")
        r = d["routers"]["pd-prefix-0123456789"]
        check(r["family"] == "pd-prefix" and r["override"].endswith("nonCachedTokens 256"),
              "a generated arm keeps its family and the override that made it")
        check(not r["yaml"].startswith("#"), "the shown YAML drops the generator header")
        cats = {p["type"]: p["category"] for p in r["chain"]["plugins"]}
        check(cats["prefix-based-pd-decider"] == "decider" and cats["prefill-filter"] == "filter"
              and cats["queue-scorer"] == "scorer", "plugins are sorted into the stages they play")
        check([p["name"] for p in r["chain"]["profiles"]] == ["prefill", "decode"],
              "P/D configs keep one scheduling profile per pool")
        check(d["rows"][0][-1] == 1 and d["rows"][1][-1] == 0, "servable is the last column")
        check([d["variants"][i] for i in d["variant"]] == ["", "pd-prefix (nonCachedTokens 256)"],
              "each row keeps the variant caption the dashboard shows")
        check("warnings" not in d and "warning" not in d, "a report with no skipped-rule warning adds no field")
        exp["sweeps"][0]["rows"][0]["rule_warnings"] = ["max_model_len exceeds the window", "another"]
        json.dump(exp, open(os.path.join(rd, "experiment.json"), "w"))
        w = explore_data.build(rd)
        check([w["warnings"][i] for i in w["warning"]] == ["max_model_len exceeds the window; another", ""],
              "each row keeps its skipped-rule warnings as one caption")
        del exp["sweeps"][0]["rows"][0]["rule_warnings"]
        json.dump(exp, open(os.path.join(rd, "experiment.json"), "w"))
        check(explore_data.build(tmp) is None, "a dir without experiment.json has no explorer data")
        check(d["routers"]["default"]["chain"]["profiles"][0]["steps"][2]
              == {"ref": "prefix-cache-scorer", "weight": 3},
              "runs with no router config are drawn with llm-d-router's built-in default")
        # runs.jsonl leaves the shared tp/num_instances off P/D rows and keeps the sweeping host's
        # absolute router path; both must still match their explore row.
        recs = [{"sweep": "colo", "concurrency": 8, "config": {"tp": 8, "num_instances": 1, "concurrency": 8},
                 "cmd": ["blis", "run", "--concurrency", "8"], "deployment": {"scenario": "a.yaml"}},
                {"sweep": "pd", "concurrency": 8, "cmd": ["blis", "run", "--prefill-instances", "1"],
                 "deployment": {"scenario": "b.yaml"},
                 "config": {"prefill_tp": 8, "prefill_instances": 1, "decode_tp": 8, "decode_instances": 1,
                            "concurrency": 8, "router_config": "/home/runner/x/reports/m-h100-x/routing/pd-prefix-0123456789.yaml"}}]
        with open(os.path.join(rd, "runs.jsonl"), "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in reversed(recs)))
        cmds = explore_data.commands(rd)["runs"]
        check([c[0] for c in cmds] == ["blis run \\\n  --concurrency 8", "blis run \\\n  --prefill-instances 1"],
              "each explore row gets its own run's command, matched by config, not file order")
        check(cmds[1][1:] == ["b.yaml", {"scenario": "b.yaml"}],
              "a scenario that cannot be regenerated ships the deployment it priced instead")
        recipe = explore_data._recipe(
            ["./upstream/blis", "run", "--scenario", "s.yaml", "--scenarios", "reports/x/scenarios",
             "--registry", "./blis-registry", "--catalog", "./blis-catalog", "--defaults-filepath",
             "./upstream/defaults.yaml", "--workload", "chatbot", "--prompt-tokens", "256"], "chatbot")
        check("upstream" not in recipe and "--workload " not in recipe and "--scenarios scenarios" in recipe
              and '--catalog "$SUBSTRATE_CATALOG"' in recipe and "--prompt-tokens 256" in recipe,
              "the shown command drops CI paths and inert flags, keeping what BLIS reads")
        # A multi-node run priced over a non-IB fabric (issue #71): the fabric is part of the
        # scenario hash, so _scenario must regenerate with the RECORDED fabric or the panel shows
        # nothing. A record predating the field falls back to IB, which is what it was priced on.
        par16 = {"tp": 8, "pp": 1, "dp": 1}
        for fab, dep_extra in (("roce-200g", {"fabric": "roce-200g"}), ("ib-400g", {})):
            nm = run_blis.scenario_name("m", "h100", "0.32.0", par16, {"block_size": 16}, 16, fab) + ".yaml"
            dep16 = {"scenario": nm, "parallel": par16, "engine": {"block_size": 16},
                     "num_instances": 16, **dep_extra}
            exp16 = {"name": "m-h100-x", "pinned_stack": {"engine_version": "0.32.0"},
                     "scenario": {"model": "m", "hardware": "h100"}}
            got = explore_data._scenario(rd, exp16, dep16)
            check(got is not None and got[0] == nm,
                  f"a {fab} multi-node run regenerates to its recorded scenario name")
            check(f"fabric: {fab}" in got[1], f"the regenerated scenario names {fab}")
        # A SINGLE-NODE run in a non-IB spec: run_one normalizes the fabric to the default before
        # hashing (single node prices no cross-node traffic), so the recorded name is the IB one and
        # _scenario -- which reconstructs from the recorded fabric: None -- must still match it.
        par1 = {"tp": 8, "pp": 1, "dp": 1}
        nm1 = run_blis.scenario_name("m", "h100", "0.32.0", par1, {"block_size": 16}, 1,
                                     run_blis.DEFAULT_FABRIC) + ".yaml"
        dep1 = {"scenario": nm1, "parallel": par1, "engine": {"block_size": 16},
                "num_instances": 1, "fabric": None}
        got1 = explore_data._scenario(rd, {"name": "m-h100-x", "pinned_stack": {"engine_version": "0.32.0"},
                                           "scenario": {"model": "m", "hardware": "h100"}}, dep1)
        check(got1 is not None and got1[0] == nm1,
              "a single-node run in a non-IB spec still regenerates (fabric normalized to default)")
        check("fabric:" not in got1[1], "a single-node scenario names no fabric")
        # A run whose spec omits knobs the sweep sets elsewhere (issue #68): the shown file names
        # the default it ran at, as a comment, so it still parses to exactly what BLIS read.
        noted = explore_data._scenario(rd, {"name": "m-h100-x", "pinned_stack": {"engine_version": "0.32.0"},
                                            "scenario": {"model": "m", "hardware": "h100"}}, dep1,
                                       {"max_num_seqs": 256, "speculative_method": "off", "block_size": 16})
        check(noted[0] == nm1 and '# max_num_seqs: 256' in noted[1] and '# speculative_method: "off"' in noted[1]
              and "# block_size" not in noted[1], "an unset spec knob is shown with its default; a stated one is not")
        load = lambda t: list(explore_data.yaml.safe_load_all(t))
        check(load(noted[1]) == load(got1[1]),
              "the default comments leave the scenario BLIS reads unchanged")
        pd_dep = {"engine": {}, "parallel": {"pd": {"connector": "NixlConnector", "prefill": {"engine": {"max_model_len": 262144}},
                                                    "decode": {"engine": {"max_model_len": 262144}}}}}
        replay = ["blis", "replay", "--max-context-length", "max_model_len", "--seed", "1"]
        check("--max-context-length 262144" in explore_data._recipe(replay, None, pd_dep),
              "the shown replay command passes the resolved max_model_len, not the placeholder")
        check("--max-context-length max_model_len" in explore_data._recipe(replay, None, {}),
              "a deployment with no recorded max_model_len keeps the placeholder")
        real = os.path.join(ROOT, "reports", "kimi-k2-5-h200-multidoc-pd")
        if os.path.exists(real):
            got = explore_data.commands(real)
            check(all(r and r[1] in got["scenarios"] for r in got["runs"]),
                  "every committed run's scenario regenerates to its recorded file name")
            routers = {l.split('"')[1] for t in got["scenarios"].values() for l in t.splitlines()
                       if "endpoint_picker_config" in l}
            check(routers and all(os.path.isfile(os.path.normpath(os.path.join(ROOT, "scenarios", r))) for r in routers),
                  "every shown router path, per-report or stock routing/, resolves from scenarios/")
        # Hermetic: the committed reports' knob sets move with each regeneration.
        with tempfile.TemporaryDirectory() as led:
            with open(os.path.join(led, "runs.jsonl"), "w") as f:
                for c in (4, 8):
                    f.write(json.dumps({"config": {"concurrency": c},
                                        "deployment": {"engine": {"max_num_batched_tokens": 8192}}}) + "\n")
            check(explore_data.defaults(led, ["max_num_batched_tokens"]) == {"max_num_batched_tokens": 8192},
                  "an unset knob's default is read from the deployments it ran")
        ps = {"blis": "v9.0.0", "catalog": "1.0.0", "registry": "v2.0.0",
              "resolved": {"blis": {"commit": "a" * 40}, "catalog": {"commit": "b" * 40}}}
        st = explore_data.setup({"pinned_stack": ps, "scenario": {"replay": {"corpus": ".corpus/t.jsonl", "corpus_sha256": "c" * 64}}})
        check("--branch v9.0.0" in st["script"] and "a" * 40 in st["script"] and "export SUBSTRATE_REGISTRY" in st["script"]
              and "shasum -a 256 -c" in st["script"],
              "the setup script installs the report's own recorded stack, checks each tag's commit and the corpus")
        routed = explore_data.setup({"pinned_stack": dict(ps, router="v1.0.0-blis.9")})["stack"]
        check({"name": "router", "repo": "llm-d-router", "ref": "v1.0.0-blis.9", "commit": None} in routed,
              "the setup lists the llm-d-router fork the report recorded")
        sw = explore_data.setup({"name": "m", "pinned_stack": ps})["sweep"]
        check("run_experiment.py reports/m/spec.yaml" in sw and "--out repro/" in sw,
              "reproducing the sweep runs the report's own spec into repro/, not over reports/")
        check(explore_data.setup({}) is None, "a ledger with no pinned_stack ships no setup")
        pins = explore_data._PINS
        now = {"blis": pins["BLIS_REF"], "substrate": pins.get("SUBSTRATE_REF", "in-tree")}
        check(not explore_data.setup({"pinned_stack": now})["pins_moved"]
              and explore_data.setup({"pinned_stack": dict(now, blis="v0.0.1")})["pins_moved"],
              "the sweep tab says when today's pins would sweep a different stack than the report's")
        # A ledger that records no engine release cannot be reconstructed: no release is assumed,
        # in particular not the vLLM 0.29.0 that ledgers from before #57 were swept with.
        old = run_blis.scenario_name("m", "h100", "0.29.0", par1, {"block_size": 16}, 1,
                                     run_blis.DEFAULT_FABRIC) + ".yaml"
        ghost = explore_data._scenario(rd, {"name": "m-h100-x", "pinned_stack": {},
                                            "scenario": {"model": "m", "hardware": "h100"}},
                                       dict(dep1, scenario=old))
        check(ghost is None, "a ledger with no recorded engine release names no scenario")
        rid, gone = explore_data._router_entry("routing/renamed-away.yaml", rd)
        check(rid == "renamed-away" and gone["chain"] is None,
              "a shared router file removed since the sweep degrades instead of failing the build")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_build_script_stamps_the_pinned_release_tag():
    """The simulator calls a build released only when the linker stamps cmd.buildRelease with a release
    tag; an unstamped build makes every Result "unreleased", and the sweeper refuses its report. The
    build script stamps the tag pins.env names. While pins.env names a commit (an open stack) there is
    no tag, none is invented, and the build is plain; anything else is refused."""
    print("test_build_script_stamps_the_pinned_release_tag")
    import subprocess
    tmp = tempfile.mkdtemp()
    try:
        bindir, up = os.path.join(tmp, "bin"), os.path.join(tmp, "up")
        os.makedirs(bindir); os.makedirs(up)
        fake = os.path.join(bindir, "go")
        with open(fake, "w") as f:
            f.write('#!/bin/sh\npwd > "$FAKE_GO_LOG"; echo "$@" >> "$FAKE_GO_LOG"\n')
        os.chmod(fake, 0o755)
        log = os.path.join(tmp, "log")
        env = dict(os.environ, PATH=bindir + os.pathsep + os.environ["PATH"], FAKE_GO_LOG=log)
        repo = os.path.join(tmp, "repo")
        os.makedirs(os.path.join(repo, "scripts"))
        shutil.copy(os.path.join(ROOT, "scripts", "build_blis.sh"), os.path.join(repo, "scripts"))

        def build(ref):
            with open(os.path.join(repo, "pins.env"), "w") as f:
                f.write(f"BLIS_REF={ref}\n")
            if os.path.exists(log):
                os.remove(log)
            return subprocess.run(["sh", os.path.join(repo, "scripts", "build_blis.sh"), up], env=env,
                                  capture_output=True, text=True)

        r = build("v1.2.3")
        check(r.returncode == 0, f"build_blis.sh runs the build: {r.stderr}")
        with open(log) as f:
            where, args = f.read().splitlines()
        check(os.path.realpath(where) == os.path.realpath(up), "the build runs inside the simulator checkout")
        check("-X github.com/inference-sim/inference-sim/cmd.buildRelease=v1.2.3" in args,
              f"the build stamps pins.env's BLIS_REF: {args}")
        # The package, not main.go: a file-list build carries no module information, and the
        # simulator refuses to run without it.
        check(args.endswith("-o blis ."), f"the binary is DIR/blis, built as a package: {args}")
        r = build("a" * 40)
        check(r.returncode == 0 and "unreleased" in r.stderr, f"a commit pin builds, and says it is unreleased: {r.stderr}")
        with open(log) as f:
            args = f.read().splitlines()[1]
        check("buildRelease" not in args, "no release tag is invented for a commit")
        check(args.endswith("-o blis ."), f"a commit pin builds the package too: {args}")
        check(build("main").returncode != 0, "a branch name is neither a tag nor a commit: refused")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_released_build_check_names_unstamped_rows():
    """check_released_build.py is the CI gate on a real sweep: it fails on any ledger row whose Result
    says the build was not a tagged release, and names the cause."""
    print("test_released_build_check_names_unstamped_rows")
    import subprocess
    tmp = tempfile.mkdtemp()
    try:
        def ledger(rows):
            os.makedirs(os.path.join(tmp, "r"), exist_ok=True)
            with open(os.path.join(tmp, "r", "runs.jsonl"), "w") as f:
                f.write("".join(json.dumps(r) + "\n" for r in rows))
            return subprocess.run([sys.executable, "-I", os.path.join(ROOT, "scripts", "check_released_build.py"),
                                   os.path.join(tmp, "r")], capture_output=True, text=True)
        good = {"data": "embedded", "released_build": True}
        check(ledger([good, good]).returncode == 0, "rows priced by a tagged release pass")
        bad = ledger([good, {"data": "embedded", "released_build": False}])
        check(bad.returncode == 1 and "not a tagged release" in bad.stderr, f"an unstamped row fails: {bad.stderr}")
        check(ledger([]).returncode == 1, "an empty ledger proves nothing and fails")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_run_experiment_picks_only_top_level_specs():
    """run-experiment's plan step runs experiments/*.yaml only, never a file beside a spec
    (./routing/, ./workloads/), and a change to such a file reruns the specs that name it (#198)."""
    import subprocess
    import yaml as _yaml
    wf = _yaml.safe_load(open(os.path.join(ROOT, ".github", "workflows", "run-experiment.yml")))
    script = next(st["run"] for st in wf["jobs"]["plan"]["steps"] if st.get("id") == "pick")
    tmp = tempfile.mkdtemp()
    try:
        def git(*a):
            subprocess.run(["git", "-C", tmp, *a], check=True, capture_output=True)

        def write(rel, text):
            os.makedirs(os.path.dirname(os.path.join(tmp, rel)), exist_ok=True)
            with open(os.path.join(tmp, rel), "w") as f:
                f.write(text)

        def pick(**env):
            out = os.path.join(tmp, "out")
            open(out, "w").close()
            pr = subprocess.run(["bash", "-c", script], cwd=tmp, capture_output=True, text=True,
                                env={**os.environ, "REQUESTED": "", "BEFORE": "", "GITHUB_OUTPUT": out, **env})
            return pr.returncode, (json.loads(open(out).read().split("=", 1)[1]) if pr.returncode == 0 else pr.stderr)

        git("init", "-q")
        git("config", "user.email", "t@example.org")
        git("config", "user.name", "t")
        write("experiments/a.yaml", "router: {endpoint_picker_config: [./routing/g.yaml]}\n")
        write("experiments/b.yaml", "scenario: {workload_spec: ./workloads/w.yaml}\n")
        write("experiments/routing/g.yaml", "plugins: []\n")
        write("experiments/workloads/w.yaml", "scenario: x\n")
        git("add", "-A")
        git("commit", "-qm", "one")
        write("experiments/routing/g.yaml", "plugins: [x]\n")
        write("experiments/workloads/w.yaml", "scenario: y\n")
        git("commit", "-qam", "two")
        check(pick() == (0, ["experiments/a.yaml", "experiments/b.yaml"]),
              f"a changed ./ file reruns the specs that name it, never itself: {pick()}")
        write("experiments/b.yaml", "scenario: {workload_spec: ./workloads/w.yaml}\nname: b\n")
        git("commit", "-qam", "three")
        check(pick() == (0, ["experiments/b.yaml"]), f"a changed spec runs once: {pick()}")
        check(pick(REQUESTED="all") == (0, ["experiments/a.yaml", "experiments/b.yaml"]),
              f"`all` lists the top-level specs only: {pick(REQUESTED='all')}")
        rc, err = pick(REQUESTED="experiments/routing/g.yaml")
        check(rc != 0 and "not a file beside one" in err, f"a file beside a spec cannot be requested: {err}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_build_script_stamps_the_pinned_release_tag()
    test_released_build_check_names_unstamped_rows()
    test_winner_with_a_knob_variant()
    test_winner_mismatch_raises_not_falls_back()
    test_card_floor_names_the_per_user_figure()
    test_gallery_renders_no_standalone_html()
    test_build_refuses_to_wipe_reports()
    test_validation()
    test_build_determinism()
    test_explore_data()
    test_catalog_workload_kinds()
    test_pins_are_the_single_source_of_the_sim_version()
    test_fetch_fields_reads_both_engines_at_the_pinned_commit()
    test_clone_stack_fetches_the_pinned_commit_sparsely()
    test_derived_pins_match_gomod()
    test_displayed_stack_survives_a_fresh_clone()
    test_pins_name_no_independent_catalog_or_registry()
    test_lexicon_mirror_is_in_sync()
    test_catalog()
    test_workflows_sane()
    test_run_experiment_picks_only_top_level_specs()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
