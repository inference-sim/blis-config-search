# `report.json`: the narrative seam

A report draws on four inputs: three measurements (`scenario.json`, `pareto.json`, `runs.jsonl`)
and **`report.json`**, the narrative, which `scripts/run_experiment.py` writes from the spec and
the measured results. It carries the prose, the hero panel, the numbered findings, the operating-
point table, and the glossary, and is rendered by the React SPA under `web/`.

It is **optional**. Without it the report still shows the header, the explorer over every run, and
an auto operating-point table — just without the analysis. With it, you get the full article. The
reader is **defensive**: every field below degrades gracefully if absent.

Keep the prose grounded in the run's actual numbers (cite `pareto.json` / `runs.jsonl`). Prose
strings may contain inline HTML, including glossary links
`<a class="gl" href="#g-ID" data-def="short definition">term</a>`.

```jsonc
{
  "title": "Serving GLM-5.3-Flash on sixteen H100s",   // <h1>; falls back to model/hardware
  "standfirst": "A configuration search over … .",      // the lede sentence under the title
  "meta": ["BLIS discrete-event simulation", "…"],       // small sans-serif tags under the standfirst

  // Hero panel: up to 3 cells. The last renders in the accent "what to run" style.
  "hero": [
    {"h": "What was tested", "html": "…inline HTML allowed…"},
    {"h": "What was found",  "html": "…"},
    {"h": "What to run",     "html": "…", "run": true}
  ],

  // Section 1 is always "The measurements" + the explorer; this is its intro prose.
  "explore_prose": ["…", "…"],

  // Numbered findings (sections 2…N). Each may carry a figure + a prose block; both optional.
  "sections": [
    {
      "num": 2,
      "title": "The operating curve, and where it stops",
      "figure": "operating_curve",      // see "Figures" below; omit for a prose-only section
      // The caption's first sentence is SHARED, from report/lexicon.json — do not write it here.
      // `caption_note` appends what is specific to THIS run (inline HTML allowed).
      "caption_note": "Here that is a four-fold spread in capacity.",
      "prose": ["paragraph one…", "paragraph two…"]
    }
  ],

  // "What to run" section (number defaults to 9). Prose + an operating-point table.
  // The table is DERIVED from runs.jsonl whenever there are runs — see "The shared lexicon".
  "recommendation_num": 9,
  "recommendation_prose": ["…", "…"],
  "operating_points": [
    // FALLBACK ONLY: used when the run dir has no usable ledger. With runs.jsonl present the
    // table is derived from the records instead, so both report surfaces show the same rows.
    // `flags` keys are read in the lexicon's fixed order (tp, dp, epw, ni, bs, mnbt, mns, gmu,
    // mtp, route, pd — any subset).
    {"conc": 20, "flags": {"tp": 4, "ni": 4, "mnbt": 8192, "mns": 256, "mtp": 0},
     "pu": 70.0, "cl": 1471.5, "itl": 14.29, "hit": null}
  ],

  // Glossary (section number defaults to 10). `id` must match the `href="#id"` used in prose.
  "glossary": [
    {"id": "g-per-user-token-rate", "term": "per-user token rate",
     "def": "The bold one-line definition.", "long": "Optional extra sentence(s)."}
  ]
}
```

## The shared lexicon

The site renders the same runs on **two** surfaces: this standalone report and the React
dashboard in `web/`. They had grown two vocabularies for one set of numbers and, worse, two
ranking objectives for "What to run" — the report ranked operating points by per-user rate while
the dashboard ranked them by tok/s per GPU, so at high load the two tables recommended *different*
configurations for the same scenario (issue #13).

Both surfaces now read **`report/lexicon.json`**:

| block | what it fixes |
|---|---|
| `objective` | the one ranking rule for "What to run" (tok/s per GPU, with explicit tiebreaks), plus the blurb that *states* it to the reader |
| `metrics` / `facets` | one label, unit, rounding and one-line definition per RECORDS field |
| `axes` | the axis titles the figures draw |
| `figures` | per figure: title, axis refs, the shared caption, and the "how to read it" line |
| `flags` / `flag_skip` | the deploy flags the operating table prints, and the values worth no ink |
| `operating_columns` | which columns that table shows, in order |

`scripts/lexicon.py` is the Python reader. `web/src/lexicon.json` is a **byte-identical mirror**
(Vite cannot import from outside `web/`), and `scripts/test_build.py` fails the build if the two
drift. Change `report/lexicon.json`, then copy it over the mirror.

**So:** do not write a metric name, an axis title, or a ranking rule into `report.json`. Add it to
the lexicon (both copies) and let both surfaces read it.

## `RECORDS` field reference (what the explorer consumes)

Assembled in `scripts/explore_data.py`. Knobs the engine doesn't vary come through constant (e.g.
`route: "default"`, `mtp: 0`) and the explorer automatically hides single-value dimensions.

`id, src, conc, tp, dp, ni, gpus, series, route, pd, mtp, mnbt, mns, a2a, epw,`
`pu (per-user tok/s: the row's tok_per_s_per_user, on the basis of the floor + pareto; null when unmeasured),`
`cl (=tokens_per_sec), itl (=itl_p99_ms, the worst instance's TPOT p99), ttft (=ttft_p99_ms),`
`hit (prefix hit or null), to (timed out), drop (unservable), p95 (=e2e_p95_ms),`
`ok (met completion+floor+SLOs; absent SLO metric = violation), status, viol[] (reasons when not ok)`

### The basis of every figure

Every figure a report shows, ranks on or gates on is the Result's **measured window**, the
profiling window after warm-up, at the **cluster** scope. Every latency gate (TTFT, end-to-end and
TPOT, at the statistic its `scenario.slo` key names) is also judged on the worst instance, rebuilt
from the measured window's per-request rows (`phase == "profile"`, grouped by the instance that
served them, percentile by linear interpolation). The `itl_p99` gate reads TPOT, the per-request
time per output token. A user's rate is 1000 over that request's TPOT in ms, and
`tok_per_s_per_user` is the worst instance's rate at the per-user statistic: at a percentile, 1000
over its TPOT at that percentile (p99 unless the spec states another), which is the users' rate at
the matching percentile from the slow end; with `interactivity_mean` stated, its mean of each
request's tok/s (the registry's `interactivity_mean`), not 1000 over the mean TPOT, which is lower.
`interactivity_floor.statistic` and `.of` name a stated statistic. A spec that states none takes the
Pareto x axis and each row's `interactivity` from the Result's `interactivity_mean` (the mean of each
request's tok/s, `pareto.x_basis.of`), not `interactivity_of_mean_tpot`; a spec whose only per-user
statistic is a `tpot_<stat>` cap keeps `1000 / tpot_<stat>_ms`, labelled so in `pareto.x_basis`. Whole-run figures include warm-up and drain and are never ranked on. The
report states this in `scenario.json` (`basis`, `scope`) and in its meta line. A ledger that mixes
records with and without a basis is flagged, not rendered as one comparison.

An experiment may opt into `scenario.slo_scope: cluster`. Its latency gates read the Result's
pooled measured-window figures, and its per-user rate, interactivity floor and stated Pareto
rate axis use that same scope. The selected scope is kept as `slo_scope: cluster` on ledger
records and `scenario.json`, and as `scope: cluster` in the floor and Pareto basis. Missing
pooled figures cannot fall back to instance figures. Omitting the option, or selecting
`worst_instance`, preserves the instance guard described above.

### `runs.jsonl` records

A record keeps the run's inputs and outputs as written. The fields added with the measured window:

| field | what |
|---|---|
| `basis` | `measured_window`: the basis of `metrics` and of everything derived from it |
| `measured.metrics` | the Result's top-level `metrics`, verbatim, each `{value, samples}`, under BLIS's names (`interactivity_mean`, `interactivity_p50`, `itl_*`, `ttft_p50_ms`, `e2e_p50_ms`, ...) |
| `measured.metric_defs` | the Result's `metric_defs`, verbatim, when the document has them; absent otherwise |
| `measured.window` | the Result's measured window: start, end, duration, requests |
| `measured.instances` | per-instance TTFT, end-to-end and TPOT figures for the window, and `interactivity_mean` (the mean of each request's 1000 / TPOT in ms), rebuilt from the per-request rows until the simulator emits them (inference-sim #2087) |
| `whole_run` | the whole-run cluster aggregate, raw data only; nothing ranks or displays it |
| `server_series` | the Result's per-engine diagnostic series (`reports.engine.cluster.server_series`), present only when the spec set `scenario.replay.server_series_interval_s`; nothing ranks or displays it |
| `predicted_memory` | each pool's predicted GPU memory at start-up, keyed by pool role (`colocated`, or `prefill` and `decode`): the Result's `reports.kernel.<pool>.memory`, verbatim (BLIS's `poolMemory`, [`cmd/result_memory.go`](https://github.com/inference-sim/inference-sim/blob/b0376728deeddd49281c4f16b0d7b01e3368d9b8/cmd/result_memory.go) in inference-sim): `per_gpu` and `per_replica` byte splits (`device_total_bytes`, `budget_bytes`, `weights_bytes`, `kv_pool_bytes`, ...), `gpus_per_replica`, `block_size_tokens`, `kv_bytes_per_block`, `num_gpu_blocks`, `kv_blocks`. Absent when the Result has no such block (a simulator release that predates it); nothing ranks or displays it |
| `config_key` | the hash of `config` with `concurrency` removed: the records of one configuration across loads share it |

`config_hash` is unchanged: the hash of the whole `config`, so one run at one load. `measured` is
absent, not empty, when the Result has no top-level `metrics`. BLIS's `interactivity_p90` is
`1000 / tpot_p90` (the record's `tpot_p90_ms`, TPOT computed per request), the slow tail of the
per-user distribution (the benchmark client's per-user p10), not its p90. One record:
`interactivity_p90` 104.2155 = 1000 / 9.5955 `tpot_p90_ms`. The registry's `itl_*`, as
`measured.metrics` keeps it, is a different, pooled figure (every gap between output tokens), not
TPOT; the legacy `itl_*` slots of `metrics` and `measured.instances` hold TPOT. BLIS's `interactivity_mean` is the mean over requests of each one's tok/s (formula
`user_tps`), and `interactivity_of_mean_tpot` is `1000 / tpot_mean`, which is lower.
