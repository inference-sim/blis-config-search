# blis-config-search

Deterministic BLIS experiment sweeps, and the static site that publishes their reports.

```
experiments/<name>.yaml  ──▶  scripts/run_experiment.py  ──▶  reports/<name>/  ──▶  web/ (GitHub Pages)
   the spec                     expand · filter · run · rank     (bot PR)
```

An **experiment** is one scenario plus a few sweeps that tell one story: colocated vs.
disaggregated, drafting off vs. on, one routing policy vs. another. You write the spec, by hand or
with any AI assistant ([how to create a spec](experiments/CONTRIBUTING.md)); everything after it is
deterministic and runs in CI.

| Path | What it is |
|---|---|
| `experiments/` | the specs, their [JSON Schema](experiments/schema.json), the [format reference](experiments/README.md) and the [guide to writing one](experiments/CONTRIBUTING.md) |
| `scripts/validate_experiment.py` | rejects a bad spec before any run (unknown knobs, impossible GPU arithmetic, SLOs without units) |
| `scripts/run_experiment.py` | the sweeper, **no LLM**: same spec + same [`pins.env`](pins.env) gives the same report |
| `scripts/run_blis.py` | runs one BLIS config and records it |
| `reports/` | committed run dirs, the source of truth the site is built from |
| `scripts/build_gallery.py` | `reports/` → `site/` (JSON + one HTML report per run dir, rendered by `scripts/report.py`) |
| `web/` | the Vite + React site, static on GitHub Pages |

## Submit an experiment

Write `experiments/<name>.yaml` (the site's Submit tab drafts one; [experiments/CONTRIBUTING.md](experiments/CONTRIBUTING.md) goes from a question to a spec), then:

```bash
python3 -I scripts/fetch_fields.py fields.json   # optional: without --fields the binary is asked (`blis fields --scenario`)
python3 -I scripts/validate_experiment.py experiments/<name>.yaml --blis ./blis --fields fields.json
python3 -I scripts/run_experiment.py experiments/<name>.yaml --dry-run --blis ./blis --fields fields.json   # check the run budget
```

and open a PR. CI validates it (no secrets, safe for forks); after merge the sweeper runs and a
bot PR adds `reports/<name>/`. To run a sweep yourself, see [`SETUP.md`](SETUP.md).

## Site

```bash
cd web && npm ci && npm run dev   # or: build | test | typecheck
```

`npm run dev/build` first runs `build_gallery.py` and copies `site/` into `public/data/` under web/ (built, not committed)
(`REUSE_SITE=1` skips the rebuild). Vite's `base: './'` keeps every request relative, so
the built `dist/` under web/ serves from any static host with no server.
