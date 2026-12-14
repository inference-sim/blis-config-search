# TEMPORARY fixture: the inference-sim commands

The hermetic tests need the output of `blis fields`, `blis schema`, `blis schema validate`
and `blis catalog resolve`. No released inference-sim has those commands yet: they are
being added in inference-sim#2077 (task H of milestone M1). Until a build that has them is
pinned in `pins.env`, the executable `blis` in this directory prints the same data, copied
from the commits the M1 branches pin:

| File | Copied from |
|---|---|
| `fields-vllm.json` | inference-sim `engines/vllm/fields.json` at b6f67247, the v0.25.0 tag (the first field lists with `write_as`, inference-sim#3019) |
| `fields-sglang.json` | inference-sim `engines/sglang/fields.json` at b6f67247 |
| `deployment.schema.json`, `scenario.schema.json`, `result.schema.json` | blis-substrate `contracts/schema/` at 800ae26398590cb4f4f5c41fb4d89a33930ecff2 |
| `metrics.json` | `blis metrics --json` of inference-sim v0.18.1 (dfa898752ccbacc8d0ecab8e434fc9c4c7373587), the metric registry of the substrate it pins |
| `catalog.json` | the names under blis-substrate `catalog/models/` and `catalog/hardware/` at 800ae263 |

Only tests read this directory. Scripts take the real binary with `--blis`. Delete the
directory, and the tests' references to it, once a pinned build has the commands.

From M3.2 a scenario names no `engine.version` (design LIF-6): the build fixes the release. The stand-in's
`scenario.schema.json` drops `version` from `scenario.Engine` and its `fields` refuses a scenario that names one
("field version not found in type scenario.Engine"), as the M3.2 build does.

The stand-in's `run --check` and `replay --check` print a valid check document, or refuse a scenario
that carries `REFUSED-AT-STARTUP`, as `blis run --check` (inference-sim#3019) refuses one.
