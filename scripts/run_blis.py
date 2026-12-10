#!/usr/bin/env python3
# run_blis.py -- the ONE place a sweep invokes BLIS and records a single run.
#
#   python3 -I scripts/run_blis.py ...        (importable: run_experiment.py reuses run_one())
#
# BLIS is driven on the **blis-latency-kernel** backend. The kernel reads the deployment (model,
# hardware, tp/pp/dp/ep, engine knobs) from a committed SCENARIO and REFUSES
# --model/--hardware/--tp/--dp/--enable-expert-parallel on the CLI. So a candidate's per-instance
# topology is written into a generated Scenario+Deployment YAML; only workload, concurrency, instance
# counts and seed stay on the CLI. The scheduling policy is an engine-block key (scheduling_policy):
# inference-sim removed --scheduler and --preemption-policy.
#
# Every candidate key is classified to its scenario/CLI slot; UNKNOWN or NOT-YET-SUPPORTED keys are
# REJECTED (recorded as an error row), never silently dropped -- else two candidates could differ in
# the ledger yet run the identical command.
#
# Pinned stack: see pins.env, the single source of truth for the BLIS/catalog/registry refs that
# price every run (scripts/test_build.py checks the docs and workflows against it). The registry
# must carry the 7 coefficient sets named below, incl cost-model-memory and cost-model-fabric.
import argparse, hashlib, json, os, re, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blis_cli  # noqa: E402
import settings  # noqa: E402

# cost-model-fabric is the cross-node/cross-rack interconnect term, and it is a coefficient set of
# the pinned simulator release's embedded registry. Every one of upstream's 40 Muse scenarios names it, so a scenario this script generates
# names it too.
#
# It is NOT a hard requirement -- a scenario omitting it runs rc=0 -- which is exactly why it is
# listed here rather than left to chance. Measured on the Muse armB layout (h100 roce, 2 nodes,
# tp8 x pp2), holding the workload fixed: 48.61 tok/s with the set against 48.38 without, so the
# term is small on this layout but real, and omitting it is a silent mispricing rather than an
# error. The size of the gap is a property of this layout and should not be read as a bound: it
# prices the links a collective actually crosses, so a layout that crosses more of them pays more.
COEFFICIENTS = ["cost-model-primitives", "cost-model-collectives", "cost-model-host-overheads",
                "cost-model-attention", "cost-model-recurrent", "cost-model-memory",
                "cost-model-fabric"]

# --- candidate-key classification (allowlist; anything else is rejected, never silently ignored) ---
# A candidate's keys are classified by the names the simulator publishes (settings.Vocabulary):
# a pool-layout key goes to the scenario's `parallel:` block, an engine setting to its `engine:`
# block. This module keeps no list of settings (CFG-3). An unknown key is REJECTED (recorded as an
# error row), never silently dropped.
# Speculative decoding IS priced by the kernel (since BLIS v0.12.0 + registry v0.2.0; v0.14.0 added
# only the five extra fields above). It is a nested `speculative: {method, num_spec_tokens}` block
# on the pool's engine (the pinned engine model's engineconfig.Engine.Speculative), so the two
# candidate keys below are folded into that block rather than emitted as flat engine fields.
#
# The ACCEPTANCE (how many drafted tokens land) is not a deployment property: it depends on the
# model, drafter and traffic. BLIS resolves it from the registry's acceptance/ profiles, selected
# by the workload's category and thinking mode, and REFUSES a drafting scenario whose acceptance
# does not resolve ("its acceptance does not resolve: ... state one"). So a spec-decode run must
# also carry the selectors -- see SPECULATIVE_CLI.
SCENARIO_SPECULATIVE = ("speculative_method", "num_speculative_tokens", "speculative_draft_model")
# Acceptance selectors / overrides. These are CLI, not scenario: they describe the WORKLOAD's
# acceptance behaviour, not the deployment.
SPECULATIVE_CLI = {"speculative_category": "--speculative-category",
                   "speculative_thinking": "--speculative-thinking",
                   "speculative_acceptance_length": "--speculative-acceptance-length",
                   "speculative_acceptance_rate": "--speculative-acceptance-rate",
                   "speculative_fallback_category": "--speculative-fallback-category"}
CLI_FLAGS = {"num_instances": "--num-instances", "concurrency": "--concurrency"}
# Simulator options that are bare switches (`--pd-transfer-contention`): passed when true, left off
# when false, because the flag takes no value. A sweep states them under `simulator:`.
CLI_SWITCHES = {"pd_transfer_contention": "--pd-transfer-contention"}
# The DEPLOYMENT-level `router:` block's three fields (blis-schemas spec/deployment/deployment.go,
# pinned in pins.env): router_config is the EndpointPickerConfig this deployment routes with, as a
# path; epp_flags and manifests are each one candidate's resolved list. See ROUTING_MOVED below
# for why router_config replaced the former --routing-policy flag.
SCENARIO_ROUTER = ("router_config", "epp_flags", "manifests")
PARALLEL_DEFAULTS = {"tp": 1, "pp": 1, "dp": 1, "enable_expert_parallel": False}


# The GPUs in a node are the catalog entry's where it fixes them (GB200 NVL72: 4 per tray), else the
# specification's (`scenario.cluster.gpus_per_node`). No constant: a node of 8 is a fact about an HGX
# server, not about every chip (blis-config-search #96).


def cluster_node_size(blis, catalog, hardware, stated=None):
    """(gpus_per_node, write_it): the node size of `hardware`, and whether the scenario states it.

    A chip whose catalog entry fixes the size gets that size, and the scenario states nothing, so
    the substrate's one resolver fills it (with the rack size) and a restated different value is
    refused there. Any other chip needs the specification to state it.
    """
    fixed = blis_cli.chip_packaging(blis, hardware, catalog)["gpus_per_node"]
    if fixed:
        if stated is not None and stated != fixed:
            raise ConfigError(f"scenario.cluster.gpus_per_node is {stated}, but the catalog fixes {hardware} "
                              f"at {fixed}: omit it")
        return int(fixed), False
    if not stated:
        raise ConfigError(f"the catalog fixes no node size for {hardware}: state scenario.cluster.gpus_per_node")
    return int(stated), True


def ask_field_list(blis, catalog, sc):
    """The engine's field list from `blis fields --scenario`, on a one-node probe of the spec's model and
    hardware (#158). Asked once per binary and engine; later calls without --fields reuse it."""
    def probe():
        stated = (sc.get("cluster") or {}).get("gpus_per_node")
        fixed = blis_cli.chip_packaging(blis, sc.get("hardware"), catalog)["gpus_per_node"]
        engine = dict(engine_defaults(), **(sc.get("engine") or {}))
        if settings.ENGINE_KIND == "vllm":
            engine.setdefault("block_size", default_block_size(catalog, sc.get("model"), sc.get("hardware")))
        node = int(fixed or stated or 1)
        return scenario_yaml(sc.get("model"), sc.get("hardware"), {"tp": node, "pp": 1, "dp": 1}, engine,
                             "fields-probe", node_size=node, states_node_size=not fixed)
    try:
        return blis_cli.fields(blis, settings.ENGINE_KIND, scenario=probe, catalog=catalog)
    except blis_cli.BlisCommandError as e:
        raise blis_cli.BlisCommandError(f"{e}; pass --fields FILE (scripts/fetch_fields.py)"
                                        + ("" if catalog else ", or --catalog so the probe states the model's "
                                           "block size")) from e


# Cross-node cost resolves from the fabric (a catalog networks/ entry), required once nodes > 1.
DEFAULT_FABRIC = "ib-400g"   # InfiniBand NDR 400 Gb/s; the standard H100 multi-node interconnect
# The ONE engine value the runner supplies when a spec omits it. Every other omitted knob is left
# out of the generated scenario, so the engine applies vLLM's own default and records it as an
# "engine assumption" in the run's log (the README's promise: an omitted knob takes the vLLM
# default). quantization and cache_dtype stay unset for the same reason: the checkpoint's format
# governs. `block_size` depends on the MODEL: see default_block_size(), which fills it in per run.
#
# `max_model_len` is the exception because blis-vllm's v0.32.0 makes it MANDATORY ("must be stated;
# an unstated or auto window is the model's or the memory's"). 32768 is this runner's choice, not
# vLLM's (vLLM's is the model's own window). Do not state it in every spec: a spec that does not
# care about the window should not pin one.
ENGINE_DEFAULTS = {"max_model_len": 32768}


def engine_defaults():
    """The settings the runner states for the engine kind in use: vLLM's mandatory window; none for SGLang."""
    return dict(ENGINE_DEFAULTS) if settings.ENGINE_KIND == "vllm" else {}
# A DSA sparse-MLA model's indexer runs on 64-token kernel blocks, so a stated block_size must be a
# multiple of 64 or the engine refuses the layout at startup (blis-latency-kernel sparse_mla.go,
# `dsaBlockSize`). vLLM v0.31.0 picks 64 for these models for the same reason.
DSA_BLOCK_SIZE = 64
DEFAULT_BLOCK_SIZE = 16     # vLLM's own default for everything else
# The DeepSeek-V4 family runs its OWN FlashMLA backends, not the DSA ones, and their kernel block
# depends on the PART as well as the architecture (blis-latency-kernel@v0.3.0 sparse_mla.go:95,
# `v4BlockSize`): DeepSeek-V4 runs 256 everywhere, while DeepSeek-V4.1 runs 64 on Hopper (SM90) and
# 128 on everything newer. A flat DSA 64 therefore fails every V4.1 Blackwell run ("block_size 64
# on a DeepSeek-V4-family model: its sparse attention and indexer run 128-token kernel blocks on
# this part"). The kernel would pick the right value itself, but only when block_size is UNSET --
# and the adapter refuses that ("deployment states no block_size"), so it is computed here.
V4_ARCH = "DeepseekV4ForCausalLM"
V41_ARCH = "DeepseekV41ForCausalLM"
V4_BLOCK_SIZE = 256             # DeepSeek-V4, every part
V41_BLOCK_SIZE_HOPPER = 64      # DeepSeek-V4.1 on SM90
V41_BLOCK_SIZE_NEWER = 128      # DeepSeek-V4.1 on Blackwell and later
HOPPER_CC_MAJOR = 9             # compute capability 9.x == Hopper (SM90)
# inference-sim's v0.12.0 ("Merge llm-d-r into main: all routing through the embedded llm-d router",
# #2000) REMOVED every routing/admission CLI flag this runner used to emit. Routing is now a real
# llm-d EndpointPickerConfig named by the scenario's deployment-level `router:` block, so the knob
# is `router_config` (a path to an EPP YAML) rather than a policy name. The authoritative mapping
# from each former flag is inference-sim docs/guide/routing.md, "From BLIS's former routing
# features". Note that round-robin / least-loaded / always-busiest are DROPPED outright there --
# "the llm-d router has no such policy" -- so `least-loaded`, the biggest lever the earlier
# campaigns measured, has no exact equivalent; the nearest are a `queue-scorer` or
# `load-aware-scorer` profile with `max-score-picker`, or `random-picker`.
ROUTING_MOVED = (
    "removed in inference-sim's v0.12.0: routing is now an llm-d EndpointPickerConfig named by the "
    "scenario's `router:` block -- pass `router_config` (a path to an EPP YAML) instead. See "
    "docs/guide/routing.md 'From BLIS's former routing features' for the per-flag mapping; "
    "round-robin/least-loaded/always-busiest are dropped upstream (nearest: a queue-scorer or "
    "load-aware-scorer profile with max-score-picker, or random-picker)")
# --- P/D disaggregation ------------------------------------------------------------------------
#
# A disaggregated run states TWO pools -- one `role: prefill`, one `role: decode` -- and BLIS
# routes each request's prefill and decode to the matching pool. The constraints below are
# BLIS's own, read from blis-vllm compat/build/pools.go (openPools) and blis-schemas
# spec/deployment/validate.go, not inferred:
#
#   * `--prefill-instances` + `--decode-instances` must equal `--num-instances`: "in a
#     disaggregated run every instance is a prefill or a decode instance, so the counts must
#     add up" (pools.go:155). An instance with no role would run the first pool's engine.
#   * A prefill pool REQUIRES `pd_transfer.connector`, and BLIS models only NIXL's handoff:
#     NixlConnector / NixlPullConnector / NixlPushConnector, or a MultiConnector over one
#     (RequireNIXLHandoff, pools.go:218).
#   * The two pools must AGREE on `block_size` (a handoff moves whole blocks), on KV cache
#     format, on `dp` (one replica factor applies to both pools) and on the speculative config
#     (one draft width per run). Each disagreement is a hard refusal upstream, so they are
#     checked here -- a refusal costs a whole sweep of identical errors otherwise.
#   * blis-schemas refuses a prefill pool with no decode pool, a decode pool with no prefill
#     pool, and a colocated pool alongside either (validate.go:499-506).
#   * Pools never share a node, so a P/D run always spans >= 2 nodes and needs `cluster.fabric`.
PD_ROLES = ("prefill", "decode")
# Per-role layout/engine knobs, as `<role>_<knob>` candidate keys (prefill_tp, decode_block_size).
# Flat rather than nested so a candidate dict stays one level deep, like every other config.
# Per-role DRAFTING keys exist only to be refused with the real reason. BLIS applies one
# speculative configuration to the whole run ("one speculative configuration applies to the run,
# so the pools must agree"), so `prefill_num_speculative_tokens` is not a narrower knob than
# `num_speculative_tokens` -- it is a misunderstanding of where drafting is configured. Accepting
# the key here and rejecting it in resolve_pd gives that message instead of "unknown key".
PD_SPECULATIVE = tuple(f"{r}_{k}" for r in PD_ROLES for k in SCENARIO_SPECULATIVE)
PD_CLI = {"prefill_instances": "--prefill-instances", "decode_instances": "--decode-instances"}
# The handoff connector is a DEPLOYMENT field (`pd_transfer.connector`), not a flag, so it is
# accepted as a candidate key and consumed by resolve_pd rather than emitted on the CLI.
PD_DEPLOYMENT = ("pd_connector",)
# BLIS prices only NIXL handoffs; the default is the plain connector llm-d deploys.
NIXL_CONNECTORS = ("NixlConnector", "NixlPullConnector", "NixlPushConnector", "MultiConnector")
DEFAULT_PD_CONNECTOR = "NixlConnector"
# Knobs a P/D run must hold IDENTICAL across its two pools (see the module note above). Drafting
# is NOT here: it is one configuration per run rather than a per-pool knob, so a per-role
# drafting key is refused outright (PD_SPECULATIVE) and the folded `speculative` block is
# compared separately.
# Transcribed from blis-vllm's v0.32.0 compat/build/pools.go, not guessed: block_size (:172) and
# dp (:188) are each checked on their own, and requireSameKVCacheFormat (:329) compares exactly
# four cache-format fields. `quantization` was listed here and is NOT compared by any of them --
# it is the weights' format, which a handoff never moves -- so a P/D sweep over it is legitimate.
PD_MUST_MATCH = ("dp", "block_size", "cache_dtype", "mamba_cache_dtype",
                 "mamba_ssm_cache_dtype", "mamba_cache_mode")

# Candidate keys this runner refuses, with the reason (do not silently drop).
# The scheduler and preemption victim are the engine's scheduling_policy, an engine-block key a sweep
# states like any other; inference-sim removed the flags that restated it.
SCHEDULING_MOVED = ("the scheduler and preemption policy are the engine's: state the engine-block key "
                    "scheduling_policy (fcfs or priority, vLLM's), which sets both; inference-sim "
                    "removed --scheduler and --preemption-policy")
UNSUPPORTED = {
    "scheduler": SCHEDULING_MOVED,
    "preemption_policy": SCHEDULING_MOVED,
    "routing_policy": ROUTING_MOVED,
    "routing_scorers": ROUTING_MOVED,
    "admission_policy": ROUTING_MOVED,
    "prefill_routing_scorers": ROUTING_MOVED,
    "decode_routing_scorers": ROUTING_MOVED,
    "prefill_decode_instances":
        "--prefill-decode-instances is not supported: a blis-schemas deployment's roles are "
        "colocated, prefill and decode, so no scenario describes a shared instance's engine",
    "encode_instances":
        "--encode-instances is not supported: there is no encode role in a blis-schemas "
        "deployment",
}


class ConfigError(ValueError):
    pass


# The KV tier's candidate keys (a sweep's `offload:` block): the primary CPU tier's size in bytes
# (0 for no tier) and its policy; `offload_tiers`, extra device tiers below it (fs/obj devices such
# as nvme_gen4 or s3); and `offload_p2p`, a p2p secondary tier (a peer instance's host memory).
SCENARIO_OFFLOAD = frozenset({"offload_cpu_bytes", "offload_eviction_policy", "offload_tiers", "offload_p2p"})


def merge_nested(base, over):
    """`over` laid on `base`, a nested block merged field by field rather than replaced whole.

    A block neither side overrides is shared with `base`, not copied (resolve_pd relies on that for
    `speculative`: the method the runner fills in later reaches both pools).
    """
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge_nested(out[key], value)
        else:
            out[key] = value
    return out


def classify_config(config, vocab, node_size=None, pool_offload=False):
    """Split a candidate into (parallel, engine, cli, router); raise ConfigError on unknown keys.

    `vocab` is the settings.Vocabulary of the simulator that will run the candidate: its pool-
    layout keys go to `parallel`, its engine settings to `engine`.

    The speculative keys are folded into engine["speculative"], the nested block the schema wants,
    and the acceptance selectors go to the CLI.

    `pool_offload` says the simulator's deployment schema lets a pool state its own offload block
    (blis_cli.supports_pool_offload); a disaggregated candidate's CPU tier is refused without it.

    A DISAGGREGATED candidate (one carrying `prefill_instances`/`decode_instances` or any
    `prefill_*`/`decode_*` layout key) additionally gets a `pd` block on the returned parallel
    dict, holding each role's resolved layout and engine. See the P/D note at the top of this
    module for the constraints BLIS enforces on it.
    """
    parallel, engine, cli, router = dict(PARALLEL_DEFAULTS), engine_defaults(), {}, {}
    spec = {}
    pd_parallel = {r: {} for r in PD_ROLES}
    pd_engine = {r: {} for r in PD_ROLES}
    offload = {}
    pd_offload = {r: {} for r in PD_ROLES}
    for k, v in config.items():
        role, _, knob = k.partition("_")
        if k in UNSUPPORTED:
            raise ConfigError(f"{k!r}: {UNSUPPORTED[k]}")
        elif k in vocab.parallel:
            parallel[k] = v
        elif k in vocab.engine_names():
            # A block is copied: the runner fills its fields (speculative.method) per run.
            engine[k] = dict(v) if isinstance(v, dict) else v
        elif k in SCENARIO_SPECULATIVE:
            if settings.ENGINE_KIND != "vllm":
                # These three keys fold into vLLM's nested `speculative` block, which no other engine
                # takes; folding them would hand SGLang a block it refuses, one run at a time.
                own = sorted(n for n in vocab.engine_names() if n.startswith("speculative_"))
                raise ConfigError(
                    f"{k!r}: the runner's drafting keys are vLLM's; a {settings.ENGINE_KIND} sweep states "
                    f"drafting in the engine's own settings ("
                    f"{', '.join(own) if own else 'none are listed by ' + vocab.source}), "
                    f"each as the engine names it")
            spec[k] = v
        elif k in SPECULATIVE_CLI:
            cli[k] = v
        elif k in SCENARIO_OFFLOAD:
            offload[k[len("offload_"):]] = v
        elif k in SCENARIO_ROUTER:
            router[k] = v
        elif k in PD_CLI or k in PD_DEPLOYMENT:
            cli[k] = v
        elif k in CLI_FLAGS:
            cli[k] = v
        elif k in CLI_SWITCHES:
            if not isinstance(v, bool):
                raise ConfigError(f"{k!r}: {v!r} is not true or false (it is a bare flag)")
            cli[k] = v
        elif role in PD_ROLES and knob in SCENARIO_OFFLOAD:
            pd_offload[role][knob[len("offload_"):]] = v
        elif role in PD_ROLES and knob in vocab.parallel:
            pd_parallel[role][knob] = v
        elif role in PD_ROLES and (knob in vocab.engine_names() or k in PD_SPECULATIVE):
            # A nested block is copied, as the shared one is: resolve_pd merges it field by field.
            pd_engine[role][knob] = dict(v) if isinstance(v, dict) else v
        else:
            raise ConfigError(
                f"{k!r}: unknown key: not a pool-layout key or engine setting in {vocab.source}, "
                f"and not one of this runner's own keys "
                f"({', '.join(sorted([*SCENARIO_SPECULATIVE, *SPECULATIVE_CLI, *SCENARIO_ROUTER, *CLI_FLAGS, *CLI_SWITCHES, *PD_CLI, *PD_DEPLOYMENT]))})")
    if spec:
        k = int(spec.get("num_speculative_tokens") or 0)
        if k > 0:
            # `method` defaults to the speculator the model's own graph declares; naming it here
            # would hardcode one model's drafter (deepseek-v4.1-flash is dspark, glm-5.2 is mtp).
            method = spec.get("speculative_method")
            # The three flat keys fold INTO the nested block, over what it already states: the
            # block's other native fields (kv_cache_dtype, rejection_sample_method, ...) stay.
            block = dict(engine.get("speculative") or {})
            block["num_spec_tokens"] = k
            if method:
                block["method"] = method
            # A separate drafter checkpoint, by catalog name; absent means the in-graph speculator.
            if spec.get("speculative_draft_model"):
                block["draft_model"] = spec["speculative_draft_model"]
            engine["speculative"] = block
        else:
            named = [n for n in ("speculative_method", "speculative_draft_model") if spec.get(n)]
            if named:
                raise ConfigError(
                    f"{named[0]} with num_speculative_tokens 0 (or unset): drafting 0 tokens is "
                    f"speculative decoding OFF, so naming a drafter would record one that never ran")
            # Drafting off: a nested block's fields would be recorded for a drafter that never ran.
            engine.pop("speculative", None)
    rc = router.get("router_config")
    if rc is not None and not os.path.exists(rc):
        # Fail here rather than let BLIS fail per-run: a typo'd EPP path would otherwise cost a
        # whole sweep of identical "no such file" rows.
        raise ConfigError(f"router_config {rc!r}: no such file")
    # pp>1 was refused through KERNEL_REF v0.4.0 ("the pinned kernel does not price pipeline
    # parallelism"). Kernel v0.5.0 prices it: each stage is a step over its share of the layers
    # (get_pp_indices), the embedding on the first and the head on the last, plus the boundary
    # send and the receiving stage's TP all-gather; the binding rank is the stage whose pool holds
    # the fewest tokens.
    #
    # It is a real lever, not merely accepted. Measured on the Muse armB layout (h100 roce, 2
    # nodes, 16 GPUs, EP on, 8 requests of 4096/64): tp8 x pp2 = 96.80 tok/s against
    # tp16 x pp1 = 99.47 at the SAME footprint -- so the two layouts price apart. The gap's size
    # is a property of that workload; it is not a bound, and pp should be swept against the
    # topology rather than assumed to cost a fixed amount.
    #
    # The boundary SEND is priced from the graph's pipeline_boundary_bytes_per_token when the
    # graph declares it; a graph without it is priced at vLLM's standard 2 x hidden_size
    # activations (inference-sim substrate/kernel/pipeline.go). So a model without the field is
    # not refused here, and the run's pipeline_stages / pipeline_binding_stage assumption warnings
    # say how the stages were priced.
    fp = footprint_gpus(parallel)
    # A multi-node single instance IS supported: the generated scenario names a fabric once the
    # pool spans nodes (see scenario_yaml), and BLIS prices the cross-node collectives from it.
    # This matters because the largest MoE models cannot fit in one node at all -- kimi-k3 needs
    # 332.3 GiB per rank at tp=8 on a 141 GiB device and only fits from tp=32 (4 nodes) up.
    # What is still refused is a footprint that STRADDLES a node boundary: pools are allocated in
    # whole nodes, so the remainder would sit idle and the cross-node term would be mispriced.
    if node_size and fp > node_size and fp % node_size:
        raise ConfigError(
            f"per-instance footprint tp*pp*dp={fp} spans {fp / node_size:.2g} nodes: a "
            f"multi-node instance must fill whole {node_size}-GPU nodes (use a footprint that "
            f"is a multiple of {node_size}, or scale out with num_instances instead)")
    pd = resolve_pd(cli, pd_parallel, pd_engine, parallel, engine, node_size)
    if pd:
        # One block for both pools is the default; a pool's own keys replace it for that pool, and a
        # size of 0 is a pool with no tier. A pool that runs a tier carries NIXL beside it as a
        # MultiConnector (vLLM refuses a NixlConnector beside an offload tier, and a
        # MultiConnector over NIXL alone), so the connector follows the pool, not the deployment.
        for role in PD_ROLES:
            # Replace, not merge: a pool drops the sweep's tiers/p2p (p2p is only rendered when true).
            own = pd_offload[role] or offload
            if own.get("cpu_bytes"):
                pd[role]["offload"] = own
        if any(pd[r].get("offload") for r in PD_ROLES):
            if not pool_offload:
                raise ConfigError("offload_cpu_bytes: this simulator's deployment schema has no per-pool "
                                  "offload (blis-substrate#307), so a disaggregated deployment cannot "
                                  "state a tier")
            # The pinned simulator refuses secondary_tiers beside a pool's MultiConnector.
            for r in PD_ROLES:
                own_off = pd[r].get("offload")
                bad = "tiers" if own_off and own_off.get("tiers") else "p2p" if own_off and own_off.get("p2p") else None
                if bad:
                    raise ConfigError(
                        f"{r}_offload_{bad}: a disaggregated pool's secondary tier or p2p option fails "
                        f"at runtime against a MultiConnector (engines/vllm/core/vllm/"
                        f"multiconnector.go:217), so a disaggregated pool's tier is cpu_bytes only "
                        f"(blis-config-search#94)")
            if pd["connector"] not in ("NixlConnector", "MultiConnector"):
                raise ConfigError(f"pd_connector {pd['connector']!r} with a CPU tier: a pool that runs a tier "
                                  f"carries NIXL as a MultiConnector, which is modelled over NixlConnector only")
    elif any(pd_offload.values()):
        raise ConfigError(f"{sorted(f'{r}_offload_{k}' for r in PD_ROLES for k in pd_offload[r])[0]!r}: a per-pool offload "
                          f"block needs a disaggregated deployment (prefill/decode pools)")
    elif offload.get("cpu_bytes"):
        parallel = {**parallel, "offload": offload}
    if cli.get("pd_transfer_contention") and not pd:
        raise ConfigError("pd_transfer_contention: concurrent handoffs only exist in a disaggregated "
                          "run, and the simulator refuses the flag on any other")
    if pd:
        parallel = {**parallel, "pd": pd}
    return parallel, engine, cli, router


def _pd_requested(cli, pd_parallel, pd_engine):
    """True when a candidate describes a disaggregated run at all.

    `pd_connector` counts: naming a handoff connector on a colocated run means the candidate
    was written as a P/D one and lost its pools, which should fail loudly rather than run as a
    single pool with the connector quietly dropped.
    """
    return bool(cli.get("prefill_instances") is not None
                or cli.get("decode_instances") is not None
                or cli.get("pd_connector") is not None
                or any(pd_parallel.values()) or any(pd_engine.values()))


def resolve_pd(cli, pd_parallel, pd_engine, base_parallel, base_engine, node_size=None):
    """Resolve a disaggregated candidate into {role: {parallel, engine, instances}}, or {}.

    Each role's layout is the shared `parallel`/`engine` overridden by that role's own
    `prefill_*`/`decode_*` keys, so a sweep states only what differs between the pools. Every
    constraint BLIS would refuse later is checked here instead -- a per-run refusal costs the
    whole sweep the same error (see the P/D note at the top of this module).
    """
    if not _pd_requested(cli, pd_parallel, pd_engine):
        return {}
    pi, di = cli.get("prefill_instances"), cli.get("decode_instances")
    if pi is None or di is None:
        missing = "decode_instances" if pi is not None else "prefill_instances"
        raise ConfigError(
            f"a disaggregated candidate states no {missing}: BLIS refuses a pool with no "
            f"counterpart pool (a prefill pool has nowhere to send KV, a decode pool no source)")
    # Checked BEFORE the pools are built: a per-role drafting key must not reach a pool's engine
    # block, where it would be written into the scenario as a field no engine accepts.
    for role in PD_ROLES:
        # `speculative` is the nested native block (its method, depth and drafter arrive as the
        # flat keys above): it is one configuration per run in either spelling.
        bad = sorted(k for k in pd_engine[role] if k in SCENARIO_SPECULATIVE or k == "speculative")
        if bad:
            raise ConfigError(
                f"{role}_{bad[0]}: drafting is one configuration per run, not per pool -- BLIS "
                f"applies one speculative configuration to the whole run, so state "
                f"{bad[0]} once for the candidate instead")
    pi, di = int(pi), int(di)
    if pi < 1 or di < 1:
        raise ConfigError(f"prefill_instances={pi}, decode_instances={di}: each role needs at "
                          f"least one instance in a disaggregated run")
    # BLIS checks this itself and refuses, but the message there names only the three numbers;
    # raising it here lets the sweeper drop the combo with the reason recorded.
    ni = cli.get("num_instances")
    if ni is None:
        cli["num_instances"] = ni = pi + di
    elif int(ni) != pi + di:
        raise ConfigError(
            f"num_instances={ni}, but prefill_instances={pi} + decode_instances={di}={pi + di}: "
            f"in a disaggregated run every instance is a prefill or a decode instance, so the "
            f"counts must add up")
    out = {}
    for role, instances in (("prefill", pi), ("decode", di)):
        par = {**{k: v for k, v in base_parallel.items() if k != "pd"}, **pd_parallel[role]}
        # The shared `speculative` block is already folded into base_engine; a per-role override
        # of it is refused above (one draft width per run). Every other nested block (`eplb`,
        # `dbo`, ...) merges field by field, as the scenario's block and a sweep's do.
        eng = merge_nested(base_engine, pd_engine[role])
        # pp>1 is priced from kernel v0.5.0 on each side of a disaggregated run too; see the
        # colocated site in classify_config for what moved and what still refuses.
        fp = footprint_gpus(par)
        if node_size and fp > node_size and fp % node_size:
            raise ConfigError(
                f"{role} pool footprint tp*pp*dp={fp} straddles a node boundary: a multi-node "
                f"pool must fill whole {node_size}-GPU nodes")
        out[role] = {"parallel": par, "engine": eng, "instances": instances,
                     "footprint_gpus_per_instance": fp}
    # The pools must agree on everything a handoff depends on. Each of these is a hard refusal
    # upstream; checking them together means one clear message instead of a sweep of them.
    for knob in PD_MUST_MATCH:
        a = out["prefill"]["parallel"].get(knob, out["prefill"]["engine"].get(knob))
        b = out["decode"]["parallel"].get(knob, out["decode"]["engine"].get(knob))
        if a != b:
            raise ConfigError(_pd_mismatch_reason(knob, a, b))
    if out["prefill"]["engine"].get("speculative") != out["decode"]["engine"].get("speculative"):
        raise ConfigError(
            "the prefill and decode pools state different speculative configurations: one "
            "speculative configuration applies to the whole run, so the pools must agree")
    connector = cli.pop("pd_connector", DEFAULT_PD_CONNECTOR)
    if connector not in NIXL_CONNECTORS:
        raise ConfigError(
            f"pd_connector {connector!r}: BLIS models NIXL's handoff (one of "
            f"{', '.join(NIXL_CONNECTORS)})")
    out["connector"] = connector
    return out


def _pd_mismatch_reason(knob, a, b):
    """Why BLIS refuses two pools that disagree on `knob` -- its own reason, not a generic one."""
    why = {
        "dp": "one replica factor applies to both pools, so their dp must match",
        "block_size": "a P/D handoff moves whole KV blocks, so the pools must page identically",
        "cache_dtype": "the handoff moves the prefill pool's KV representation into the decode "
                       "pool's blocks with no conversion modelled, so the cache formats must agree",
        # No `quantization` entry: requireSameKVCacheFormat compares cache_dtype and the three
        # mamba_* fields and does NOT compare quantization, so PD_MUST_MATCH dropped it. A reason
        # for a knob that is never checked would be dead text.
        "mamba_cache_dtype": "requireSameKVCacheFormat compares the recurrent cache format too, "
                             "and the handoff moves those pages without conversion",
        "mamba_ssm_cache_dtype": "requireSameKVCacheFormat compares the SSM cache format too, and "
                                 "the handoff moves those pages without conversion",
        "mamba_cache_mode": "requireSameKVCacheFormat compares the recurrent cache mode, which "
                            "decides the page layout the handoff has to move",
    }.get(knob, "BLIS requires the two pools to agree on this")
    return (f"the prefill pool states {knob}={a!r} and the decode pool {knob}={b!r}: {why}")


def pd_total_gpus(pd):
    """GPUs a disaggregated deployment occupies: both pools' instances x their footprints."""
    return sum(pd[r]["footprint_gpus_per_instance"] * pd[r]["instances"] for r in PD_ROLES)


def footprint_gpus(parallel):
    """GPUs one instance occupies = tp x pp x dp (EP is within the TP ranks, not an extra factor)."""
    return parallel["tp"] * parallel["pp"] * parallel["dp"]


_DSA_CACHE = {}


def is_dsa_model(catalog, model):
    """True when the model's catalog graph has a DSA sparse-MLA attention node.

    DSA is a property of the GRAPH, not of the model's name -- glm-5.3 and deepseek-v4-pro are DSA
    while qwen3-14b is not, and nothing in the names says so. Read it from the authoritative
    graph.yaml (NS-6: the catalog is the source of truth) with a plain substring scan so the runner
    keeps its no-external-yaml-dep property. An unreadable or absent graph answers False: the
    non-DSA default is the safe one, and BLIS reports the real error for a missing model anyway.
    """
    if not catalog or not model:
        return False
    key = (catalog, model)
    if key not in _DSA_CACHE:
        path = os.path.join(catalog, "models", model, "graph.yaml")
        try:
            with open(path, encoding="utf-8") as f:
                _DSA_CACHE[key] = "sparse_mla" in f.read()
        except OSError:
            _DSA_CACHE[key] = False
    return _DSA_CACHE[key]


# `blis run --workload <preset>` is never read in closed-loop mode, which is the only mode a sweep
# uses; before v0.22.0 it was SILENTLY IGNORED, and v0.22.0 refuses it under --concurrency.
# cmd/root.go resolves the workload as an if/else chain:
#
#     --workload-spec  ->  concurrency > 0  ->  workloadType == "distribution"  ->  preset loader
#
# Because every search run passes --concurrency, it takes the SECOND branch, which synthesizes from
# SynthesizeFromDistribution using the CLI distribution flags and never reads the named preset.
# Verified on v0.10.0 and v0.12.0: `chatbot`, `multidoc`, `summarization` and even a nonexistent
# `bogus-name` all produce byte-identical metrics (the 512/512-token CLI defaults). That is how
# reports came to be labelled with a workload their data does not reflect -- a committed "multidoc"
# run averages 545 prompt tokens where multidoc's shape states 10,240.
#
# The fix does not need --workload-spec (which refuses --concurrency outright: "define concurrency
# in the spec file using clients[].concurrency"). A preset IS just distribution parameters --
# SynthesizeFromPreset forwards them straight to SynthesizeFromDistribution -- and the
# concurrency branch reads exactly those CLI flags. So read the preset out of the catalog and pass
# its shape explicitly, which makes the closed-loop run price the traffic it claims.
WORKLOAD_IGNORED = (
    "`--workload <preset>` is never read when --concurrency is set (cmd/root.go resolves the "
    "concurrency branch before the preset loader; v0.22.0 refuses it under --concurrency), so "
    "the preset's shape is passed as explicit --prompt-tokens/--output-tokens flags instead")
# preset YAML key -> the CLI flag carrying it on a closed-loop run.
PRESET_SHAPE_FLAGS = (
    ("prompt", "tokens", "--prompt-tokens"),
    ("prompt", "tokens_stdev", "--prompt-tokens-stdev"),
    ("prompt", "tokens_min", "--prompt-tokens-min"),
    ("prompt", "tokens_max", "--prompt-tokens-max"),
    ("output", "tokens", "--output-tokens"),
    ("output", "tokens_stdev", "--output-tokens-stdev"),
    ("output", "tokens_min", "--output-tokens-min"),
    ("output", "tokens_max", "--output-tokens-max"),
)

_PRESET_CACHE = {}


def load_workload_shape(catalog, workload):
    """The prompt/output token shape of a catalog SHAPE preset, as {flag: value}.

    Returns {} for a replay workload (no ISL/OSL by construction -- its lengths live in the
    corpus) and raises ConfigError for a name the catalog does not carry, so a typo'd preset
    cannot quietly fall back to the 512/512 defaults the way `--workload` does.

    Parsed with a deliberately small two-level scanner rather than a YAML dependency, matching
    is_dsa_model's approach: these files are flat `prompt:`/`output:` blocks of scalars.
    """
    if not catalog or not workload:
        return {}
    key = (catalog, workload)
    if key in _PRESET_CACHE:
        return _PRESET_CACHE[key]
    path = os.path.join(catalog, "workloads", workload + ".yaml")
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError as e:
        raise ConfigError(f"workload {workload!r}: cannot read {path} ({e})")
    section, vals = None, {}
    for raw in lines:
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if not raw[0].isspace():                      # a top-level key
            section = raw.split(":", 1)[0].strip()
            # A replay workload states no shape at all; its traffic is the corpus. Refuse it here
            # rather than return {}: `blis run` would then quietly serve the 512/512 CLI defaults
            # and the run would be labelled with a replay workload it never replayed -- the same
            # mislabelling this function exists to prevent. A replay belongs on the replay path
            # (--agentic-scenario), which is a different subcommand.
            if section == "replay":
                raise ConfigError(
                    f"workload {workload!r} is a REPLAY workload, not a shape: it has no ISL/OSL "
                    f"to generate (its traffic is the recorded corpus) and cannot run through "
                    f"`blis run`. Replay it with --agentic-scenario instead.")
            continue
        if ":" not in raw or section not in ("prompt", "output"):
            continue
        k, v = raw.split(":", 1)
        vals[(section, k.strip())] = v.strip()
    out = {}
    for sec, k, flag in PRESET_SHAPE_FLAGS:
        v = vals.get((sec, k))
        if v is not None:
            try:
                out[flag] = int(v)
            except ValueError:
                continue
    if not out:
        raise ConfigError(
            f"workload {workload!r}: {path} states no prompt/output token shape; a shape preset "
            f"must carry one (a replay workload is not runnable through `blis run`)")
    _PRESET_CACHE[key] = out
    return out


PUBLIC_ACCEPTANCE_SETS = frozenset({"inferencex-golden-al"})
NON_PUBLIC_SET = "internal registry set"


def public_set(name, source):
    """(name, source) of an acceptance set as a published report may state them."""
    if not name or name in PUBLIC_ACCEPTANCE_SETS:
        return name, source
    return NON_PUBLIC_SET, None


def public_acceptance(acc):
    """The acceptance record as a published report may state it: a set outside PUBLIC_ACCEPTANCE_SETS
    is named only by NON_PUBLIC_SET, with no source, and no field repeats its name. The rung stays."""
    name = acc.get("profile_set")
    if not name or name in PUBLIC_ACCEPTANCE_SETS or name == NON_PUBLIC_SET:
        return acc
    out = {k: (v.replace(name, NON_PUBLIC_SET) if isinstance(v, str) else v) for k, v in acc.items()}
    return {**out, "profile_set": NON_PUBLIC_SET, "source": None}


def acceptance_record(doc):
    """The acceptance a drafting run was priced with, as the pinned simulator's Result records it,
    or None when the run did not speculate.

    Read from `reports.engine.cluster.acceptance` (value, layer and profile). The lookup's step,
    the key fields that differed and the K rule are the simulator's own record of the resolution,
    at `acceptance.entry.{step,differed,k_rule}`. A Result that carries them only as the
    substrate's `speculative_acceptance` workload property (input.workload_properties) is read as
    a fallback, and a field neither states is None (an empty list for `differed`); a field the
    simulator adds later is simply absent from the record until it is read here.
    """
    acc = (_engine_report(doc).get("cluster") or {}).get("acceptance")
    if not isinstance(acc, dict):
        return None
    entry = acc.get("entry") or {}
    prop = next((p for p in ((doc.get("input") or {}).get("workload_properties") or [])
                 if isinstance(p, dict) and p.get("name") == "speculative_acceptance"), {})
    return public_acceptance({"acceptance_length": acc.get("length"), "acceptance_rate": acc.get("rate"),
            "source_layer": acc.get("source_layer"),
            "profile_set": entry.get("set") or None, "profile_key": entry.get("key") or None,
            "source": entry.get("source") or None, "profile_method": entry.get("method") or None,
            "copied_from": entry.get("copied_from") or None,
            "measured_on": entry.get("measured_on") or None,
            "fallback_from": entry.get("fallback_from") or None,
            "step": entry.get("step") or prop.get("step") or None,
            "differed": entry.get("differed") or prop.get("differed") or [],
            "k_rule": entry.get("k_rule") or prop.get("k_rule") or None})


def routing_record(doc):
    """Each pool's routing-imbalance resolution from reports.kernel.<pool>.routing, or None when no pool recorded one."""
    kernel = (doc.get("reports") or {}).get("kernel")
    if not isinstance(kernel, dict):
        return None
    out = {}
    for role, prov in kernel.items():
        routing = (prov or {}).get("routing") if isinstance(prov, dict) else None
        if not isinstance(routing, dict):
            continue
        out[role] = {"source_layer": routing.get("source_layer"), "profile_set": routing.get("set") or None,
                     "profile_keys": routing.get("keys") or [], "source": routing.get("source") or None,
                     "reason": routing.get("reason") or None, "measured_on": routing.get("measured_on") or None,
                     "fallback_from": routing.get("fallback_from") or None,
                     "token_imbalance": routing.get("token_imbalance") or None,
                     "expert_imbalance": routing.get("expert_imbalance") or None}
    return out or None


def predicted_memory_record(doc):
    """Each pool's GPU memory prediction, reports.kernel.<pool>.memory verbatim, or None when no pool has one.

    The block is inference-sim's poolMemory (cmd/result_memory.go, from b0376728); copied unchanged, never recomputed.
    """
    kernel = (doc.get("reports") or {}).get("kernel")
    if not isinstance(kernel, dict):
        return None
    out = {role: prov["memory"] for role, prov in kernel.items()
           if isinstance(prov, dict) and isinstance(prov.get("memory"), dict)}
    return out or None


# A skipped rule's finding at this severity is a layout vLLM refuses at start-up, so the run is refused;
# a `warning` (max_model_len past the window, which VLLM_ALLOW_LONG_MAX_MODEL_LEN admits) is shown only.
REFUSING_SEVERITY = "error"
WARNING_SEVERITY = "warning"


def rule_findings_record(doc):
    """Each pool's reports.kernel.<pool>.skipped_rule_findings verbatim, or None when no pool lists one.

    They are the release rules BLIS does not enforce that fired on this run (#240)."""
    kernel = (doc.get("reports") or {}).get("kernel")
    if not isinstance(kernel, dict):
        return None
    out = {role: [f for f in prov["skipped_rule_findings"] if isinstance(f, dict)]
           for role, prov in kernel.items()
           if isinstance(prov, dict) and isinstance(prov.get("skipped_rule_findings"), list)}
    return {role: fs for role, fs in out.items() if fs} or None


def findings_of(findings, severity):
    """The findings of `severity` in a rule_findings_record, over every pool in its order."""
    return [f for fs in (findings or {}).values() for f in fs if f.get("severity") == severity]


def finding_text(finding):
    """What a finding says: its message, else the rule it names."""
    return str(finding.get("message") or finding.get("rule") or json.dumps(finding, sort_keys=True))


def draft_depth(run):
    """The draft depth a recorded run actually ran at, 0 when drafting was off.

    The authoritative place is the RESOLVED deployment's engine.speculative block (what BLIS was
    told); the flat candidate key is the fallback for a row written before that block existed."""
    cfg = run.get("config") or {}
    eng = ((run.get("deployment") or {}).get("engine") or {})
    return int((eng.get("speculative") or {}).get("num_spec_tokens")
               or cfg.get("num_speculative_tokens") or 0)


def run_acceptance(run):
    """The acceptance length this run was priced with, or None when none was resolved."""
    acc = ((run.get("deployment") or {}).get("acceptance") or {})
    try:
        al = float(acc.get("acceptance_length"))
    except (TypeError, ValueError):
        return None
    return al if al > 0 else None


def slo_scope(run):
    """The experiment's selected scope; old records retain the instance guard."""
    return run.get("slo_scope", "worst_instance")


def slo_metric_value(run, figure, *, legacy=False, rate=False):
    """Select one SLO figure without changing the underlying global or instance data."""
    if slo_scope(run) == "cluster":
        name = "tpot_p99_ms" if figure == "itl_p99_ms" else figure
        measured = (run.get("measured") or {}).get("metrics") or {}
        value = _figure(measured.get(name))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value), False
        return None, True
    if rate:
        return worst_rate(run, figure)
    return worst_metric(run, figure) if legacy else worst_figure(run, figure)


def worst_metric(run, key):
    """The WORST (max) value of `key` across the cluster aggregate AND every per-instance metric.

    An SLO can be met in the aggregate yet violated on one instance, so feasibility is judged on
    the worst instance -- for EVERY latency SLO, not just ITL. Judging ITL on the worst instance
    while judging TTFT/E2E on the aggregate is the same displayed-servable-while-an-instance-is-
    over split the ITL basis was reworked to remove (#19): in the committed multidoc-prefill
    ledger three rows sit under the 10s TTFT cap in the aggregate while an instance is over it
    (susiejojo review).

    The aggregate is included rather than trusted, because it is NOT always the max over the
    instances -- measured across the committed ledgers, an instance exceeds it on most rows for
    every one of the three p99 metrics. Neither side alone is the worst case.

    An idle instance reports 0, not null. For a latency metric `max` discards that naturally, and
    taking the max (never the mean) is also what stops an idle 0 from dragging the worst case
    down. Returns (worst, missing_everywhere).
    """
    vals = []
    try:
        vals.append(float((run.get("metrics") or {}).get(key)))
    except (TypeError, ValueError):
        pass
    for inst in (run.get("metrics_all_instances") or []):
        if isinstance(inst, dict):
            try:
                vals.append(float(inst.get(key)))
            except (TypeError, ValueError):
                pass
    return (max(vals), False) if vals else (None, True)


def worst_figure(run, figure):
    """`worst_metric` for a figure named by its metric-registry id (tpot_p90_ms, ttft_p50_ms, ...):
    the cluster figure is the Result's own (`measured.metrics`), so a statistic the flat record does
    not copy is still read, and the instances are the ones measured_instances rebuilt. A record with
    no measured block (written before it existed) falls back to the flat cluster figure."""
    measured = (run.get("measured") or {}).get("metrics")
    if isinstance(measured, dict) and measured:
        cluster = {figure: _figure(measured.get(figure) or {})}
    else:
        cluster = run.get("metrics") or {}
    return worst_metric({"metrics": cluster, "metrics_all_instances": run.get("metrics_all_instances")},
                        figure)


def worst_itl_p99(run):
    """The worst-instance p99 time per output token -- `worst_metric` at the key the default (p99)
    per-user rate is built on; a spec that states another statistic reads tpot_<stat>_ms (worst_figure). The slot is still called itl_p99_ms in the records, on the cluster figure and on each
    instance's; the value is TPOT (see _MEASURED_KEYS and measured_instances)."""
    return worst_metric(run, "itl_p99_ms")


# The registry's mean interactivity (formula user_tps): the mean over requests of each one's tok/s,
# 1000 / tpot_ms per request. Not interactivity_of_mean_tpot, 1000 / the mean TPOT, which is lower.
MEAN_RATE = "interactivity_mean"


def worst_rate(run, figure):
    """`worst_figure` for a per-user RATE (MEAN_RATE): the MIN over the cluster figure and every
    instance's, since a rate is higher-is-better. An instance without the figure is skipped.
    Returns (worst, missing_everywhere)."""
    vals = []
    measured = (run.get("measured") or {}).get("metrics")
    v = _figure((measured or {}).get(figure)) if isinstance(measured, dict) else None
    if v is not None:
        vals.append(float(v))
    for inst in (run.get("metrics_all_instances") or []):
        iv = inst.get(figure) if isinstance(inst, dict) else None
        if isinstance(iv, (int, float)) and not isinstance(iv, bool):
            vals.append(float(iv))
    return (min(vals), False) if vals else (None, True)


def per_user_rate(run, stat=None, of=None):
    """THE per-user token rate for a recorded run -- the one definition the search, the report's
    feasibility test and the displayed number all use (namasl review #2).

    By default the rate is 1000 / the worst p99 time per output token: the users' rate at p99 from
    the slow end, since 1000 / x is monotonic. TPOT is per request and per TOKEN, so what
    speculation gains is already in it: there is no acceptance factor to apply (the engine's decode-step
    interval, which was per step and needed one, is no longer the gate). The basis is the WORST
    INSTANCE by default; an explicit cluster scope selects the pooled Result figure. Scoring the
    displayed rate on the aggregate while testing feasibility on the worst instance is how a row came
    to be shown at 101.9 tok/s/user and simultaneously marked infeasible at 31.8 ms.

    `stat` is the statistic the spec states the rate at (slo.per_user): None or p99 is the worst p99
    above; any other is 1000 / the worst tpot_<stat>_ms (worst_figure). `of` = MEAN_RATE (a spec
    stating interactivity_mean, slo.per_user_of) is the worst instance's mean of each request's
    tok/s instead (worst_rate), and tpot_used is then None.

    Returns (rate_or_None, basis, tpot_used); basis is always "" (a direct rate), kept so callers need
    no change.
    """
    if of == MEAN_RATE:
        rate, missing = slo_metric_value(run, MEAN_RATE, rate=True)
        return (None, "", None) if missing or not rate else (rate, "", None)
    tpot, missing = (slo_metric_value(run, "itl_p99_ms", legacy=True) if stat in (None, "p99")
                     else slo_metric_value(run, f"tpot_{stat}_ms"))
    if missing or not tpot:
        return None, "", None
    return 1000.0 / tpot, "", tpot


_SPEC_CACHE = {}


def graph_speculator(catalog, model):
    """The speculator method the model's own catalog graph declares, or "" when it has none.

    The engine REQUIRES a method on a drafting deployment ('engine.speculative.method "" is not
    accepted ... it accepts deepseek_mtp, dflash, ... dspark, eagle, ...'), and the right value is
    a property of the MODEL, not of this search: deepseek-v4.1-flash drafts with `dspark`,
    glm-5.2 with `mtp`. So read it out of graph.yaml's `speculator:` block rather than hardcoding
    one model's drafter or making every caller state it.

    An empty answer means the model ships no speculator, which is also the honest signal that
    speculative decoding is not available for it.
    """
    if not catalog or not model:
        return ""
    key = (catalog, model)
    if key not in _SPEC_CACHE:
        path = os.path.join(catalog, "models", model, "graph.yaml")
        method, in_spec = "", False
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line[:1].isspace():
                        in_spec = line.startswith("speculator:")
                        continue
                    if in_spec:
                        t = line.strip()
                        if t.startswith("method:"):
                            method = t.split(":", 1)[1].strip().strip('"\'')
                            break
        except OSError:
            method = ""
        _SPEC_CACHE[key] = method
    return _SPEC_CACHE[key]


_ARCH_CACHE = {}


def model_architecture(catalog, model):
    """The architecture the model's catalog graph NAMES, or "" when unreadable.

    The kernel decides the DeepSeek-V4 family by this string and nothing else -- a 512-wide
    sparse-MLA head is not the family's mark, since GLM-5.3-Flash's sparse layers have one too
    (blis-latency-kernel sparse_mla.go, `deepseekV4Family`). So match the architecture, never the
    model's name.
    """
    if not catalog or not model:
        return ""
    key = (catalog, model)
    if key not in _ARCH_CACHE:
        path = os.path.join(catalog, "models", model, "graph.yaml")
        arch = ""
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s.startswith("architecture:"):
                        arch = s.split(":", 1)[1].strip().strip('"\'')
                        break
        except OSError:
            arch = ""
        _ARCH_CACHE[key] = arch
    return _ARCH_CACHE[key]


_CC_CACHE = {}


def compute_capability_major(catalog, hardware):
    """The major CUDA compute capability of a catalog hardware entry, or None when unstated.

    This is the only thing that distinguishes Hopper from Blackwell for block sizing: the catalog
    states `ComputeCapability: "9.0"` for h100/h200 and "10.0"/"10.3" for the Blackwell parts.
    None means "unstated", and callers treat that as Hopper -- the kernel's own fallback, which
    infers the family and records the assumption rather than failing.
    """
    if not catalog or not hardware:
        return None
    key = (catalog, hardware)
    if key not in _CC_CACHE:
        path = os.path.join(catalog, "hardware", hardware + ".yaml")
        major = None
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    # Skip the _comment_cc prose, which also contains "ComputeCapability".
                    if s.startswith("ComputeCapability:"):
                        val = s.split(":", 1)[1].strip().strip('"\'')
                        try:
                            major = int(val.split(".")[0])
                        except ValueError:
                            major = None
                        break
        except OSError:
            major = None
        _CC_CACHE[key] = major
    return _CC_CACHE[key]


def default_block_size(catalog, model, hardware=None):
    """The block_size to state when a candidate does not pin one.

    It cannot be a single constant in any direction: the kernel adapter REQUIRES a positive
    block_size on the deployment ("kernelmodel: deployment states no block_size"), so omitting it
    fails every model; a flat 16 is refused by every DSA sparse-MLA model, which is what made
    glm-5 / glm-5.2 / glm-5.2-fp8 / glm-5.3 unrunnable in this runner; and a flat 64 is refused by
    a DeepSeek-V4-family model on a Blackwell part, which is what made every deepseek-v4.1-flash
    B200 run fail. The V4 family's sizes come from `v4BlockSize` (see the constants above).
    """
    arch = model_architecture(catalog, model)
    if arch == V4_ARCH:
        return V4_BLOCK_SIZE
    if arch == V41_ARCH:
        major = compute_capability_major(catalog, hardware)
        # Unstated compute capability is treated as Hopper, matching the kernel's own inference.
        if major is None or major == HOPPER_CC_MAJOR:
            return V41_BLOCK_SIZE_HOPPER
        return V41_BLOCK_SIZE_NEWER
    return DSA_BLOCK_SIZE if is_dsa_model(catalog, model) else DEFAULT_BLOCK_SIZE


def _iter_json_objects(text):
    dec = json.JSONDecoder()
    i, n = 0, len(text)
    while i < n:
        if text[i] == "{":
            try:
                obj, end = dec.raw_decode(text, i)
            except ValueError:
                i += 1
                continue
            if isinstance(obj, dict):
                yield obj
            i = end
        else:
            i += 1


def _find_metrics_dicts(obj, out):
    if isinstance(obj, dict):
        if "tokens_per_sec" in obj:
            out.append(obj)
        for v in obj.values():
            _find_metrics_dicts(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _find_metrics_dicts(v, out)
    return out


def _all_metrics(stdout):
    out = []
    for o in _iter_json_objects(stdout):
        _find_metrics_dicts(o, out)
    return out


def _result_doc(stdout):
    """The v0.15.0 Result document on stdout, or None for an older flat MetricsOutput.

    v0.15.0's `feat(output)` made stdout ONE document (kind: Result) instead of the flat
    MetricsOutput dict every earlier pin printed. Recognised by `kind` plus the sections this
    module reads, never by `schema_version` alone -- a replay document is the same shape.
    """
    if stdout.lstrip().startswith("kind: Result"):    # see INF_NEEDS_YAML
        import yaml
        try:
            o = yaml.load(stdout, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        except yaml.YAMLError:
            return None     # truncated output fails as "no cluster metrics parsed", like JSON
        return o if isinstance(o, dict) and isinstance(o.get("engine"), dict) else None
    for o in _iter_json_objects(stdout):
        if o.get("kind") == "Result" and isinstance(o.get("engine"), dict):
            return o
    return None


# What the report ranks and gates on is the MEASURED WINDOW (CFG-4, DEV-8): the Result's top-level
# `metrics`, each figure {value, samples}. The whole run includes warm-up and the drain, and the two
# bases are never mixed. `engine.cluster.whole_run` and the per-instance engine blocks are whole-run;
# nothing here reads them (test_run_blis.MeasuredWindow pins that).
BASIS = "measured_window"

# Result schema versions. Up to version 2 a figure is {value, samples} and the cluster is implied.
# Version 3 (blis-substrate layer 10, result.Figure) makes `scope` required and adds `member`,
# `aggregate` and `over`: a figure at a pool or an instance, or an aggregate of narrower figures, is a
# different figure. This module ranks on the cluster figure only, so from version 3 it refuses a figure
# that is not cluster scope with no member, aggregate or over. The check is keyed on the version the
# document states, so it lights up with the pin bump to a simulator that writes version 3 and does
# nothing before it (test_run_blis.FigureForms). A version this module has not read is refused.
FIGURE_SCOPE_FROM_SCHEMA = 3
READ_RESULT_SCHEMAS = (1, 2, 3, 4)   # 1: the fixtures' string "1"; 2: the pinned release; 3: layer 10; 4: M3.2 (adds `estimate`; figures as in 3)
FIGURE_FORM_FIELDS = ("member", "aggregate", "over")


def result_schema_version(doc):
    """The Result's schema_version as an int, or None when it states none or not a number."""
    v = doc.get("schema_version")
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def figure_form_problems(doc):
    """Why the Result's figures cannot be ranked on, or []: a schema version this module has not read,
    or (from version 3) a figure it reads that is not cluster scope with no member, aggregate or over.
    A Result of version 2 or earlier carries no scope and is read as the cluster figure, as before."""
    version = result_schema_version(doc)
    if version is None:
        return []
    if version not in READ_RESULT_SCHEMAS:
        return [f"Result schema_version {version} is not one this runner reads {READ_RESULT_SCHEMAS}"]
    if version < FIGURE_SCOPE_FROM_SCHEMA:
        return []
    bad = []
    measured = doc.get("metrics") if isinstance(doc.get("metrics"), dict) else {}
    for name in sorted(set(_MEASURED_KEYS.values()) | {MEAN_RATE}):
        entry = measured.get(name)
        if not isinstance(entry, dict):
            continue
        extra = [k for k in FIGURE_FORM_FIELDS if entry.get(k) not in (None, "", [])]
        if entry.get("scope") != "cluster" or extra:
            what = f"scope {entry.get('scope')!r}" + "".join(f", {k} {entry[k]!r}" for k in extra)
            bad.append(f"{name} is not a cluster figure ({what})")
    return bad


# The aggregate behind the feasibility test of a latency SLO: the max, over the cluster figure and every
# instance's, of each p99 (worst_metric). A spec that caps another statistic restates `metrics` per record
# (run_experiment, slo.figures). Stated on the report so the figure that gates a row is named
# in the registry's terms: aggregate max, over instances. The `itl_p99` cap gates on tpot_p99_ms (the
# record's legacy itl_p99_ms slot holds it, _MEASURED_KEYS): the per-request (E2E - TTFT) / (tokens - 1),
# which is aiperf's ITL (inter_token_latency) and vllm bench serve's TPOT. The registry's itl_p99_ms is
# another figure, a gap per token that is zero inside a chunk and reads 0 under speculative decoding, and
# icl_p99_ms is vllm bench serve's ITL, a gap per chunk (inference-sim#2128); neither gates a row.
FEASIBILITY_AGGREGATE = {"aggregate": "max", "over": "instance", "metrics": ["ttft_p99_ms", "e2e_p99_ms", "tpot_p99_ms"]}

# The legacy flat key the rest of the module reads -> the Result's measured-window metric.
_MEASURED_KEYS = {"tokens_per_sec": "output_tok_s", "responses_per_sec": "request_throughput",
                  "ttft_mean_ms": "ttft_mean_ms", "ttft_p90_ms": "ttft_p90_ms",
                  "ttft_p95_ms": "ttft_p95_ms", "ttft_p99_ms": "ttft_p99_ms",
                  "e2e_mean_ms": "e2e_mean_ms", "e2e_p90_ms": "e2e_p90_ms",
                  "e2e_p95_ms": "e2e_p95_ms", "e2e_p99_ms": "e2e_p99_ms",
                  # The interactivity gate is the registry's per-request time per output token, tpot_*
                  # ((E2E - TTFT) / (tokens - 1) of each request, a per-TOKEN figure that already holds
                  # what speculation gains), not the engine's decode-step interval, which is per STEP
                  # (DEV-8, #92). The legacy `itl_*` slots keep their names for the ledgers and the pages
                  # and now hold the same TPOT values; the registry's pooled `itl_*` (all inter-token
                  # gaps), kept only in measured.metrics, is a different population and is never read.
                  "tpot_mean_ms": "tpot_mean_ms", "tpot_p50_ms": "tpot_p50_ms", "tpot_p90_ms": "tpot_p90_ms",
                  "tpot_p95_ms": "tpot_p95_ms", "tpot_p99_ms": "tpot_p99_ms",
                  "itl_mean_ms": "tpot_mean_ms", "itl_p90_ms": "tpot_p90_ms",
                  "itl_p95_ms": "tpot_p95_ms", "itl_p99_ms": "tpot_p99_ms",
                  "preemption_count": "preemptions",
                  # The registry's per-GPU rates the Pareto objective is stated in (pareto.py), and the
                  # interactivity of the mean TPOT, kept in the record but never ranked on: the
                  # axis is interactivity_mean, read from measured.metrics (pareto.interactivity_of).
                  # A Result that lacks a figure leaves the slot empty and the row unrated.
                  "total_tokens_per_sec_per_gpu": "total_tokens_per_second_per_gpu",
                  "output_tokens_per_sec_per_decode_gpu": "output_tokens_per_second_per_decode_gpu",
                  "interactivity_of_mean_tpot": "interactivity_of_mean_tpot"}

# Counters that live in the document's own `requests` block, under the Result's names.
_REQUEST_COUNTS = {"injected_requests": "generated", "completed_requests": "completed",
                   "still_queued": "queued_at_horizon", "still_running": "in_flight_at_horizon",
                   "timed_out_requests": "timed_out", "length_capped_requests": "length_capped"}

# Engine cluster figures as the Result states them: the allocation-failure count and the two hit rates
# (recorded on the row, never ranked or gated; cache_hit_rate_whole_run is not read).
_CLUSTER_KEYS = {"kv_allocation_failures": "kv_allocation_failures", "cache_hit_rate": "cache_hit_rate",
                 "cpu_tier_hit_rate": "cpu_tier_hit_rate"}


def _engine_report(doc):
    """The engine's own report in a Result: `reports.engine` (cluster aggregate, instances)."""
    return ((doc.get("reports") or {}).get("engine")) or {}


def _figure(entry):
    """The number in a Result metric, {value, samples}; None when the metric has no value."""
    v = entry.get("value") if isinstance(entry, dict) else entry
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _flatten_result(doc):
    """A Result document as the flat dict the rest of this module reads, on the measured window.

    Returns {} when the document has no measured-window `metrics`, so the run fails as "no cluster
    metrics parsed" and is never ranked on another basis.
    """
    measured = doc.get("metrics")
    if not isinstance(measured, dict) or not measured:
        return {}
    out = {"instance_id": "cluster"}
    for legacy, name in _MEASURED_KEYS.items():
        v = _figure(measured.get(name))
        if v is not None:
            out[legacy] = v
    cluster = _engine_report(doc).get("cluster") or {}
    for legacy, name in _CLUSTER_KEYS.items():
        if name in cluster:
            out[legacy] = cluster[name]
    for legacy, name in _REQUEST_COUNTS.items():
        if name in (doc.get("requests") or {}):
            out[legacy] = doc["requests"][name]
    dropped = (doc.get("requests") or {}).get("dropped") or {}
    out["dropped_unservable"] = sum(v for v in dropped.values() if isinstance(v, (int, float)))
    return out


def _percentile(xs, p):
    """The p-th percentile by linear interpolation between order statistics (numpy's default),
    which is the method the Result's own percentiles use: on a real run the cluster p99 rebuilt
    from request_rows equals Result.metrics to the printed digits."""
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


_ROW_LATENCY = (("ttft", "ttft_us"), ("e2e", "e2e_us"), ("tpot", "tpot_us"))
# The statistics measured_instances rebuilds per instance: the only ones a worst-instance gate can judge.
INSTANCE_PERCENTILES = (50, 90, 95, 99)
INSTANCE_STATS = ("mean", *(f"p{p}" for p in INSTANCE_PERCENTILES))


def measured_instances(doc):
    """Each instance's measured-window latency figures, rebuilt from the Result's per-request rows,
    plus a P/D run's prefill instances from the Result's per-instance measured window (_prefill_instances).

    The pinned simulator reports a per-instance block only for the whole run, so the worst-instance
    gate takes the completed non-warm-up requests that finish inside the window, grouped by the instance that served them.
    Only latencies a row carries can be rebuilt (TTFT, end-to-end, TPOT), at INSTANCE_STATS, plus
    MEAN_RATE, the mean of each request's 1000 / tpot_ms; each
    instance's legacy itl_* slots hold its TPOT, as the cluster's do, so the itl_p99 gate judges TPOT too. Remove the rebuild when the simulator emits
    the per-instance measured window for every instance (inference-sim #2087). [] when the Result has
    neither rows nor a prefill instance's window.
    """
    by = {}
    end = (doc.get("window") or {}).get("end_us")
    for r in doc.get("request_rows") or []:
        # The cluster figure counts every non-warm-up request that completed inside the window,
        # profile and grace alike; the rebuild takes the same population.
        done = (r.get("arrival_us") or 0) + (r.get("e2e_us") or 0)
        if (r.get("phase") != "warmup" and r.get("fate") == "completed" and r.get("instance")
                and (end is None or done <= end)):
            by.setdefault(r["instance"], []).append(r)
    out = []
    for inst in sorted(by):
        o = {"instance_id": inst, "requests": len(by[inst])}
        for stem, col in _ROW_LATENCY:
            xs = [r[col] / 1000.0 for r in by[inst] if isinstance(r.get(col), (int, float))]
            if not xs:
                continue
            o[f"{stem}_mean_ms"] = sum(xs) / len(xs)
            for p in INSTANCE_PERCENTILES:
                o[f"{stem}_p{p}_ms"] = _percentile(xs, p)
            if stem == "tpot":
                # The interactivity gate's slot holds the per-request TPOT on each instance, as on the
                # cluster figure (_MEASURED_KEYS), so the worst-instance gate judges the same quantity.
                for k in INSTANCE_STATS:
                    o[f"itl_{k}_ms"] = o[f"tpot_{k}_ms"]
        # The mean of each request's tok/s, as the cluster's MEAN_RATE: requests with a positive
        # TPOT (one of zero has no rate), summed in sorted order.
        rates = sorted(1e6 / r["tpot_us"] for r in by[inst]
                       if isinstance(r.get("tpot_us"), (int, float)) and r["tpot_us"] > 0)
        if rates:
            o[MEAN_RATE] = sum(rates) / len(rates)
        out.append(o)
    return out + _prefill_instances(doc, set(by))


def _prefill_instances(doc, seen):
    """A P/D run's prefill instances, which no request row names (each row names its decode instance): their
    user-level measured window, as the Result reports it (inference-sim#2246), in the shape measured_instances gives."""
    out = []
    for inst, block in sorted(((_engine_report(doc).get("instances")) or {}).items()):
        mw = (block or {}).get("measured_window") or {}
        if inst in seen or mw.get("role") != "prefill" or not mw.get("measured_user_requests"):
            continue
        o = {"instance_id": inst, "requests": mw["measured_user_requests"]}
        for stem, _col in _ROW_LATENCY:
            for k in INSTANCE_STATS:
                if isinstance(mw.get(f"{stem}_{k}_ms"), (int, float)):
                    o[f"{stem}_{k}_ms"] = mw[f"{stem}_{k}_ms"]
                    if stem == "tpot":
                        o[f"itl_{k}_ms"] = mw[f"tpot_{k}_ms"]
        if isinstance(mw.get(MEAN_RATE), (int, float)) and not isinstance(mw.get(MEAN_RATE), bool):
            o[MEAN_RATE] = mw[MEAN_RATE]
        out.append(o)
    return out


def measured_record(doc):
    """What a run record keeps of the Result's measured window, copied verbatim with BLIS's names.

    `metrics` is the Result's top-level metrics ({name: {value, samples}}), `metric_defs` its
    definitions when the document carries them (the pinned release carries none), `window` the
    measured window, and `instances` the per-instance figures measured_instances rebuilds. None
    when the document has no `metrics` block: the field is then absent, never empty.
    """
    if not isinstance(doc.get("metrics"), dict) or not doc["metrics"]:
        return None
    out = {"metrics": doc["metrics"]}
    if isinstance(doc.get("metric_defs"), dict) and doc["metric_defs"]:
        out["metric_defs"] = doc["metric_defs"]
    if isinstance(doc.get("window"), dict):
        out["window"] = doc["window"]
    inst = measured_instances(doc)
    if inst:
        out["instances"] = inst
    return out


# The simulator reads these two variables as whole-data replacement paths (a flag wins over them).
# The scripts name the blis-substrate checkout they read FILES from SUBSTRATE_CATALOG and
# SUBSTRATE_REGISTRY, so they never collide; and a default run still removes these two from the
# simulator's environment, so a caller's export cannot make it price with a path and not with its
# embedded data (CFG-1).
SIM_DATA_ENV = ("BLIS_CATALOG", "BLIS_REGISTRY")


def sim_env(data_override):
    """The environment the simulator runs in: the caller's, without SIM_DATA_ENV unless the run
    overrides the data on purpose."""
    env = dict(os.environ)
    if not data_override:
        for k in SIM_DATA_ENV:
            env.pop(k, None)
    return env


def data_of(doc):
    """What data a Result says it was priced with: "embedded" when the catalog and the registry
    both come from the simulator build's embedded data, else "override". None when the document
    records no data block. Whether the build is a tagged release (`released_data`) is a separate
    fact, read by `released_build`: a development binary prices with embedded data too."""
    d = (doc or {}).get("data")
    if not isinstance(d, dict):
        return None
    cat, reg = d.get("catalog") or {}, d.get("registry") or {}
    if cat.get("source") == "embedded" and reg.get("source") == "embedded":
        return "embedded"
    return "override"


def released_build(doc):
    """True when the Result says the build is a tagged release run on its own embedded data
    (`data.released_data`); None when it records no data block."""
    d = (doc or {}).get("data")
    return d.get("released_data") if isinstance(d, dict) else None


def result_invalid(blis, stdout):
    """Why `blis schema validate result` refuses the Result on stdout, or None (SUB-19).

    The document is written to a temporary file because the command validates a file.
    """
    fd, tmp = tempfile.mkstemp(prefix="blis-result-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(stdout)
        blis_cli.validate_document(blis, "result", tmp)
        return None
    except blis_cli.DocumentInvalid as e:
        return str(e)
    finally:
        os.unlink(tmp)


def parse_metrics(stdout):
    doc = _result_doc(stdout)
    if doc is not None:
        return _flatten_result(doc)
    cands = _all_metrics(stdout)
    for o in cands:
        if o.get("instance_id") == "cluster":
            return o
    return cands[0] if cands else {}


def parse_all_instances(stdout):
    """Per-instance figures on the measured window (see measured_instances). A pre-Result flat
    output has no measured window, so its per-instance rows are returned as they were written."""
    doc = _result_doc(stdout)
    if doc is not None:
        return measured_instances(doc)
    return [o for o in _all_metrics(stdout) if o.get("instance_id") not in (None, "cluster")]


def _completion_issue(m, cutoff=False):
    """Why a run is NOT a usable capacity/ranking point (incomplete/overloaded), else None.

    `cutoff`: the run ends a finite grace period after its sending window, as the measured AgentX
    run does. A request still running then is the window's expected tail, not overload: it is
    counted (in_flight_at_cutoff) rather than failing the run. A request still QUEUED then, or one
    dropped or timed out, is overload either way."""
    inj, comp = m.get("injected_requests"), m.get("completed_requests")
    if not cutoff:
        if inj is not None and comp is not None and inj != comp:
            return f"incomplete: injected={inj} != completed={comp}"
        for f in ("still_queued", "still_running", "dropped_unservable", "timed_out_requests"):
            v = m.get(f)
            if v:
                return f"overloaded: {f}={v}"
        return None
    for f in ("still_queued", "dropped_unservable", "timed_out_requests"):
        v = m.get(f)
        if v:
            return f"overloaded: {f}={v}"
    tail = m.get("still_running") or 0
    if inj is not None and comp is not None and inj != comp + tail:
        return f"incomplete: injected={inj} != completed={comp} + in flight at the cutoff={tail}"
    return None


def finite_grace(replay):
    """Whether a replay ends a finite grace period after its window (a stated, non-infinite one)."""
    g = (replay or {}).get("grace_period")
    return g not in (None, "") and str(g) not in INF_NEEDS_YAML


def pool_nodes(parallel, num_instances=1, node_size=8):
    """Nodes the colocated pool must hold for `num_instances` copies of this instance shape.

    BLIS v0.10.0 validates `--num-instances` against the pool's rank capacity: a pool of
    `nodes` x 8 GPUs holds floor(nodes*8 / footprint) instances, and asking for more is refused
    ("N instance(s) requested, but ...'s colocated pool holds M rank(s) at its layout"). Sizing
    the pool from ONE instance's footprint therefore capped every search at a single node's
    worth of instances; size it for the whole fleet instead."""
    total = footprint_gpus(parallel) * max(1, num_instances)
    return max(1, -(-total // node_size))           # ceil(total / the node size)


def _offload_tiers(off):
    """The ordered tier list a resolved offload dict states: the primary cpu_dram tier (from
    cpu_bytes), then each extra device tier (`tiers`, an fs/obj device below HBM)."""
    tiers = []
    if off.get("cpu_bytes"):
        tiers.append({"tier": "cpu_dram", "bytes": int(off["cpu_bytes"])})
    for t in off.get("tiers") or []:
        tiers.append({"tier": t["tier"], "bytes": int(t["bytes"])})
    return tiers


def _render_offload(off, indent):
    """The body of an `offload:` block (eviction policy, tiering spec when needed, `tiers:`, and a
    p2p secondary tier under `connector_options.secondary_tiers`), indented by `indent`; "" for a
    dict with no tier, so the block is omitted entirely."""
    tiers = _offload_tiers(off)
    if not tiers:
        return ""
    pad = " " * indent
    lines = []
    if off.get("eviction_policy"):
        lines.append(f"{pad}eviction_policy: {json.dumps(off['eviction_policy'])}")
    # A tier below the primary CPU tier, or a p2p secondary tier, only runs under the tiering
    # offloading spec at the pin (vllmengine refuses either without it); emit the spec exactly
    # then, so a CPU-only block stays byte-identical and its hashed scenario name does not move.
    if len(tiers) > 1 or off.get("p2p"):
        lines.append(f"{pad}spec: TieringOffloadingSpec")
    lines.append(f"{pad}tiers:")
    lines += [f"{pad}  - {{tier: {t['tier']}, bytes: {t['bytes']}}}" for t in tiers]
    if off.get("p2p"):
        lines.append(f"{pad}connector_options:")
        lines.append(f"{pad}  secondary_tiers:")
        lines.append(f"{pad}    - {{type: p2p}}")
    return "\n".join(lines)


def _render_router(router):
    """The `router:` deployment block (a sibling of `pools:`): `endpoint_picker_config` (a file
    beside it, by absolute path), `epp_flags` and `manifests` (one candidate's resolved list
    each, as a YAML list); "" when none are set, so an unrouted deployment omits the block
    entirely, as before."""
    router = router or {}
    rc = router.get("router_config")
    flags = router.get("epp_flags")
    manifests = router.get("manifests")
    if not (rc or flags or manifests):
        return ""
    lines = []
    if rc:
        lines.append(f"  endpoint_picker_config: {json.dumps(os.path.abspath(rc))}")
    if flags:
        lines.append("  epp_flags:")
        lines += [f"  - {json.dumps(f)}" for f in flags]
    if manifests:
        lines.append("  manifests:")
        lines += [f"  - {json.dumps(os.path.abspath(m))}" for m in manifests]
    return "\nrouter:\n" + "\n".join(lines)


def _pin_lines(obj, indent):
    """Minimal block-style YAML for a JSON-like scenario pin value (acceptance/routing): a mapping,
    a mapping nested one deep (`value`), and a list of scalars (`per_position_rates`)."""
    pad = " " * indent
    lines = []
    for k, v in obj.items():
        if isinstance(v, dict):
            lines.append(f"{pad}{k}:")
            lines += _pin_lines(v, indent + 2)
        elif isinstance(v, list):
            lines.append(f"{pad}{k}:")
            lines += [f"{pad}  - {json.dumps(item)}" for item in v]
        else:
            lines.append(f"{pad}{k}: {json.dumps(v)}")
    return lines


def _pin_block(key, pin):
    """A top-level scenario pin block (`acceptance:`/`routing:`), or "" when the scenario pins none.
    The pin is the already-parsed mapping from the spec; BLIS validates its keys (acceptance.Pin,
    routing.Pin), so it is rendered through whole."""
    if not pin:
        return ""
    return "\n" + "\n".join([f"{key}:"] + _pin_lines(pin, 2))


def _pool_offload_block(off):
    """A pool's own `offload:` block, or "" for a pool with none."""
    if not off:
        return ""
    body = _render_offload(off, 6)
    return f"    offload:\n{body}\n" if body else ""


def _pd_scenario_yaml(model, hardware, pd, name, block, fabric, router,
                      node_size, states_node_size, acceptance=None, routing=None):
    """Render a DISAGGREGATED Scenario+Deployment: one pool per role plus `pd_transfer`.

    Pools never share a node (blis-vllm places each role on its own nodes and asserts they do
    not overlap), so each pool is sized in WHOLE nodes and the cluster is their sum -- which is
    also why a P/D cluster always names a fabric: every handoff crosses nodes.
    """
    pools, total_nodes, any_offload = [], 0, False
    for role in PD_ROLES:
        spec = pd[role]
        nodes = pool_nodes(spec["parallel"], spec["instances"], node_size)
        total_nodes += nodes
        off = spec.get("offload")
        any_offload = any_offload or bool(off)
        # The pool's own connector, only where it differs from the deployment's: a pool with a tier
        # runs NIXL beside it (MultiConnector), a pool without one runs NIXL alone.
        base = pd.get("connector", DEFAULT_PD_CONNECTOR)
        want = "MultiConnector" if off else ("NixlConnector" if base == "MultiConnector" else base)
        pool_pd = f"    pd_transfer: {{connector: {want}}}\n" if want != base else ""
        pools.append(
            f"  - role: {role}\n"
            f"{pool_pd}{_pool_offload_block(off)}"
            f"    nodes: {nodes}\n"
            f"    parallel:\n{block(spec['parallel'], 6)}\n"
            f"    engine:\n{block(spec['engine'], 6)}")
    router_block = _render_router(router)
    node_size_line = f"\n  gpus_per_node: {node_size}" if states_node_size else ""
    return f"""kind: Scenario
name: {name}
engine:
  kind: {settings.ENGINE_KIND}
model: {model}
coefficients: [{", ".join(COEFFICIENTS + (["cost-model-offload-tiers"] if any_offload else []))}]{_pin_block("acceptance", acceptance)}{_pin_block("routing", routing)}
cluster:
  hardware: {hardware}
  fabric: {fabric}
  nodes: {total_nodes}{node_size_line}
---
kind: Deployment
name: {name}
pools:
{chr(10).join(pools)}
pd_transfer:
  connector: {pd.get("connector", DEFAULT_PD_CONNECTOR)}{router_block}
"""


# The engine block takes vLLM's own names from the pin at inference-sim PR 5 on (the M2 field list): the
# settings that moved are written under the argument or config object vLLM gives them, and the earlier
# names are refused ("engine key \"cudagraph_mode\" is now \"compilation_config.cudagraph_mode\"").
# The run record keeps the sweep's own names; the move happens once, where the scenario is rendered.
# TEMPORARY copy of the accuracy dashboard's table (settings.VLLM_BLOCK_MOVES) until blis-vllm#93.
VLLM_BLOCK_MOVES = (
    ("cudagraph_mode", "compilation_config.cudagraph_mode"),
    ("decoder_replay_cudagraph_capture_sizes", "compilation_config.decoder_replay_cudagraph_capture_sizes"),
    ("custom_ops", "compilation_config.custom_ops"),
    ("use_trtllm_attention", "attention_config.use_trtllm_attention"),
    ("mla_prefill_backend", "attention_config.mla_prefill_backend"),
    ("indexer_kv_dtype", "attention_config.indexer_kv_dtype"),
    ("cache_dtype", "kv_cache_dtype"),
    ("dbo.enable_dbo", "enable_dbo"),
    ("dbo.dbo_decode_token_threshold", "dbo_decode_token_threshold"),
    ("dbo.dbo_prefill_token_threshold", "dbo_prefill_token_threshold"),
    ("eplb.enable_eplb", "enable_eplb"),
    ("eplb.num_redundant_experts", "eplb_config.num_redundant_experts"),
    ("eplb.window_size", "eplb_config.window_size"),
    ("eplb.step_interval", "eplb_config.step_interval"),
    ("kv_events.enable_kv_cache_events", "kv_events_config.enable_kv_cache_events"),
    ("kv_events.publisher", "kv_events_config.publisher"),
    ("kv_events.topic", "kv_events_config.topic"),
    ("speculative.method", "speculative_config.method"),
    ("speculative.num_spec_tokens", "speculative_config.num_speculative_tokens"),
    ("speculative.draft_model", "speculative_config.model"),
    ("speculative.kv_cache_dtype", "speculative_config.kv_cache_dtype"),
    ("speculative.draft_sample_method", "speculative_config.draft_sample_method"),
    ("speculative.rejection_sample_method", "speculative_config.rejection_sample_method"),
    ("speculative.synthetic_acceptance_length", "speculative_config.synthetic_acceptance_length"),
    ("speculative.enable_adaptive_verification", "speculative_config.enable_adaptive_verification"),
    ("speculative.attention_backend", "speculative_config.attention_backend"),
)

# The engine block takes the frontend only as the variable vLLM reads ("engine key \"frontend\" is
# vLLM's environment variable VLLM_USE_RUST_FRONTEND: write env: {VLLM_USE_RUST_FRONTEND: \"1\"}").
FRONTEND_ENV = {"rust": "1", "python": "0"}


def to_vllm_block(eng):
    """The engine block with its keys in vLLM's names (VLLM_BLOCK_MOVES); a copy. Another engine
    kind's block already carries that engine's own names and is returned as it is."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in (eng or {}).items()}
    if settings.ENGINE_KIND != "vllm":
        return out
    for internal, external in VLLM_BLOCK_MOVES:
        grp, _, leaf = internal.partition(".")
        src = out.get(grp) if leaf else out
        key = leaf or grp
        if not isinstance(src, dict) or key not in src:
            continue
        value = src.pop(key)
        if leaf and not src:
            out.pop(grp, None)
        dgrp, _, dleaf = external.partition(".")
        if dleaf:
            out.setdefault(dgrp, {})[dleaf] = value
        else:
            out[dgrp] = value
    if out.get("frontend") in FRONTEND_ENV:
        out.setdefault("env", {})["VLLM_USE_RUST_FRONTEND"] = FRONTEND_ENV[out.pop("frontend")]
    return out


def scenario_yaml(model, hardware, parallel, engine, name, num_instances=1,
                  fabric=DEFAULT_FABRIC, router=None, node_size=8, states_node_size=True,
                  acceptance=None, routing=None):
    """Render a two-doc Scenario+Deployment YAML (no external yaml dep). Omitted engine keys (e.g.
    quantization when unset) let the checkpoint/engine govern.

    A `pd` block on `parallel` (written by resolve_pd) renders a DISAGGREGATED deployment: two
    role pools plus the `pd_transfer` connector, instead of one colocated pool.
    """
    def block(d, indent, top=True):
        """Render a mapping, each nested one (`speculative`, `quantization_config.moe`) as such.

        json.dumps on a dict would emit JSON-flow style, which the strict loader rejects for this
        field, so a dict value is rendered as an indented sub-block instead, at any depth.
        """
        pad = " " * indent
        out = []
        for k, v in d.items():
            if top and k in ("pd", "offload"):
                continue                  # not schema fields of the pool: they SELECT the layout / the offload block below
            if isinstance(v, dict):
                out.append(f"{pad}{k}:")
                if v:
                    out.append(block(v, indent + 2, top=False))
            else:
                out.append(f"{pad}{k}: {json.dumps(v)}")
        return "\n".join(out)
    pd = (parallel or {}).get("pd")
    if pd:
        pd = {**pd, **{r: {**pd[r], "engine": to_vllm_block(pd[r].get("engine"))} for r in PD_ROLES if r in pd}}
        return _pd_scenario_yaml(model, hardware, pd, name, block, fabric, router,
                                 node_size, states_node_size, acceptance, routing)
    engine = to_vllm_block(engine)
    nodes = pool_nodes(parallel, num_instances, node_size)
    node_size_line = f"\n  gpus_per_node: {node_size}" if states_node_size else ""
    # A multi-node cluster MUST name a fabric: BLIS resolves cross-node cost from the fabric,
    # not the chip, and refuses the scenario otherwise ("scenario.cluster.fabric: required for
    # a N-node cluster"). Single-node clusters omit it (no cross-node traffic to price).
    fabric_line = f"\n  fabric: {fabric}" if nodes > 1 else ""
    # `router:` is a DEPLOYMENT-level key (a sibling of `pools:`), not a pool key: blis-schemas
    # puts Router on Deployment. Absent means the router's built-in standalone configuration over
    # every pod, which is what every pre-v0.12.0 run effectively used.
    router_block = _render_router(router)
    # A CPU KV tier below HBM (a sweep's `offload:`): the deployment's offload block, and the coefficient set
    # that prices the tier's transfers, which the simulator requires beside it.
    off = (parallel or {}).get("offload")
    offload_block, coefficients = "", list(COEFFICIENTS)
    body = _render_offload(off, 2) if off else ""
    if body:
        offload_block = f"\noffload:\n{body}"
        coefficients.append("cost-model-offload-tiers")
    return f"""kind: Scenario
name: {name}
engine:
  kind: {settings.ENGINE_KIND}
model: {model}
coefficients: [{", ".join(coefficients)}]{_pin_block("acceptance", acceptance)}{_pin_block("routing", routing)}
cluster:
  hardware: {hardware}{fabric_line}
  nodes: {nodes}{node_size_line}
---
kind: Deployment
name: {name}
pools:
  - role: colocated
    nodes: {nodes}
    parallel:
{block(parallel, 6)}
    engine:
{block(engine, 6)}{offload_block}{router_block}
"""


def scenario_name(model, hardware, engine_version, parallel, engine, num_instances=1,
                  fabric=DEFAULT_FABRIC, router=None, node_size=8, states_node_size=True,
                  acceptance=None, routing=None):
    """The hashed file name (no .yaml) of a deployment's scenario; the router is part of the key
    because two routing arms differ ONLY in their `router:` block, and the acceptance/routing pins
    are too (two acceptance or routing arms differ ONLY in their `acceptance:`/`routing:` block)."""
    parts = [model, hardware, engine_version, parallel, engine, num_instances, fabric, router or {}]
    # Part of the key only when it differs from what every earlier scenario used (8 GPUs a node,
    # stated), so a committed report on an HGX server keeps the file name it was recorded under.
    if (node_size, states_node_size) != (8, True):
        parts += [node_size, states_node_size]
    # Appended only when pinned, so a scenario that pins neither keeps the file name it was
    # recorded under before these existed.
    if acceptance or routing:
        parts += [acceptance or {}, routing or {}]
    key = json.dumps(parts, sort_keys=True)
    return f"{model}-{hardware}-{hashlib.sha1(key.encode()).hexdigest()[:10]}"


def write_scenario(blis, scenarios_dir, model, hardware, engine_version, parallel, engine,
                   num_instances=1, fabric=DEFAULT_FABRIC, router=None, node_size=8,
                   states_node_size=True, acceptance=None, routing=None):
    """Write a scenario ATOMICALLY (temp + os.replace) so concurrent pool workers never read a
    half-written file for the same hashed deployment; return its file name.

    The file is validated with `blis schema validate scenario` before it is published (SUB-19),
    so a scenario the Go validators refuse is never written; blis_cli.DocumentInvalid says why.

    `num_instances` participates in the hash because it sets the pool's node count — two runs
    that differ only in instance count need DIFFERENT scenario files, or the second reuses a
    pool too small for it and BLIS refuses the run."""
    name = scenario_name(model, hardware, engine_version, parallel, engine, num_instances, fabric, router,
                         node_size, states_node_size, acceptance, routing)
    os.makedirs(scenarios_dir, exist_ok=True)
    path = os.path.join(scenarios_dir, name + ".yaml")
    if not os.path.exists(path):
        body = scenario_yaml(model, hardware, parallel, engine, name, num_instances,
                             fabric, router, node_size, states_node_size, acceptance, routing)
        fd, tmp = tempfile.mkstemp(dir=scenarios_dir, prefix=".tmp-", suffix=".yaml")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(body)
            blis_cli.validate_document(blis, "scenario", tmp)
            os.replace(tmp, path)           # atomic publish; a concurrent writer's replace is idempotent
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    return name + ".yaml"


def resolve_defaults(blis, defaults):
    if defaults:
        return defaults
    beside = os.path.join(os.path.dirname(os.path.abspath(blis)), "defaults.yaml")
    return beside if os.path.exists(beside) else None


def _cli_flag(key):
    """The CLI flag for a cli-slot candidate key: a deployment knob, a P/D instance count, or an
    acceptance selector."""
    for table in (CLI_FLAGS, CLI_SWITCHES, PD_CLI, SPECULATIVE_CLI):
        if key in table:
            return table[key]
    raise KeyError(key)


def _cli_args(cli):
    """The command-line words for the cli-slot keys: `--flag value`, or a bare `--flag` for a switch
    that is true (a false switch adds nothing)."""
    out = []
    for k, v in cli.items():
        if k in CLI_SWITCHES:
            if v:
                out.append(CLI_SWITCHES[k])
        else:
            out += [_cli_flag(k), str(v)]
    return out


# The Result document echoes its input, and JSON has no infinity: an infinite grace makes BLIS exit
# fatally AFTER simulating ("result: .inf has no JSON form"). A large finite grace is no stand-in --
# the measured window then runs to the grace end, so its rates shrink by orders of magnitude.
# YAML encodes `.inf`, so those runs ask for YAML; the document is otherwise the same.
INF_NEEDS_YAML = ("inf", ".inf")


def _data_args(catalog, registry):
    """The simulator's data-override flags. A committed report uses the pinned release's embedded
    catalog and registry (CFG-1), so the callers hand this None for both and no flag is passed;
    only an exploratory run (--data-override) names directories."""
    out = []
    if catalog:
        out += ["--catalog", catalog]
    if registry:
        out += ["--registry", registry]
    return out


def build_replay_cmd(blis, catalog, registry, scenarios_dir, scenario_name, seed, defaults, cli,
                     replay):
    """The `blis replay --agentic-scenario` command for a trace-REPLAY workload.

    A replay is a different subcommand, not a --workload value: `blis run --workload agentx-mvp`
    cannot replay one (the preset reader refuses a replay, and in concurrency mode --workload is
    never read, and v0.22.0 refuses it there -- see WORKLOAD_IGNORED). The corpus is real
    recorded traffic, so there is no ISL/OSL to synthesize and no --num-requests: the sending
    window (--benchmark-duration) and the lane count bound the run instead.

    `concurrency` here means SESSION-TREE LANES (live trees), not in-flight requests -- one lane
    drives a whole agentic trajectory whose sub-requests fan out from it.
    """
    cmd = [blis, "replay",
           "--scenario", scenario_name, "--scenarios", scenarios_dir,
           "--agentic-scenario", replay["scenario"],
           "--corpus", replay["corpus"],
           # Required: the harness reads the dataset's default branch rather than a pinned
           # revision, so only the file's digest ties a run to its bytes. BLIS refuses a replay
           # that states no sha256, and refuses a corpus whose digest does not match.
           "--corpus-sha256", replay["corpus_sha256"]]
    cmd += _data_args(catalog, registry)
    if resolve_defaults(blis, defaults):
        cmd += ["--defaults-filepath", resolve_defaults(blis, defaults)]
    # A workload named by file: the replay document is the file's, so the catalog's
    # descriptor is left out. BLIS still checks the corpus against the sha256 passed above.
    if replay.get("workload_spec"):
        cmd += ["--workload-spec", replay["workload_spec"]]
    # max_model_len: the deployment's own resolved window. Every trace whose peak prompt + output
    # exceeds it is DROPPED, and the AgentX corpus caps requests at 256k -- so a 32768-token
    # deployment drops the entire corpus ("no trace fits max_context_length 32768").
    if replay.get("max_context_length"):
        cmd += ["--max-context-length", str(replay["max_context_length"])]
    if replay.get("benchmark_duration"):
        cmd += ["--benchmark-duration", str(replay["benchmark_duration"])]
    if replay.get("grace_period"):
        cmd += ["--grace-period", str(replay["grace_period"])]
        if str(replay["grace_period"]) in INF_NEEDS_YAML:
            cmd += ["--format", "yaml"]
    if replay.get("corpus_cache"):
        cmd += ["--corpus-cache", replay["corpus_cache"]]
    if replay.get("server_series_interval_s") is not None:
        cmd += ["--server-series-interval-s", str(replay["server_series_interval_s"])]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    cmd += _cli_args(cli)
    return cmd


def build_cmd(blis, catalog, registry, scenarios_dir, scenario_name, workload, num_requests, seed,
              horizon, defaults, cli, shape=None):
    # BLIS selects the kernel cost-model backend from the scenario's `coefficients:` list (written
    # into the generated scenario), not a CLI flag: the old `--latency-model blis-latency-kernel`
    # flag was removed in v0.10.0 and is rejected ("unknown flag"), so it must not be passed.
    cmd = [blis, "run",
           "--scenario", scenario_name, "--scenarios", scenarios_dir]
    cmd += _data_args(catalog, registry)
    if resolve_defaults(blis, defaults):
        cmd += ["--defaults-filepath", resolve_defaults(blis, defaults)]
    if workload and not shape:
        # The shape flags carry the preset; v0.22.0 refuses --workload <preset> under --concurrency.
        cmd += ["--workload", workload]
    for flag, value in sorted((shape or {}).items()):
        cmd += [flag, str(value)]
    if num_requests is not None:
        cmd += ["--num-requests", str(num_requests)]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if horizon is not None:
        cmd += ["--horizon", str(horizon)]
    cmd += _cli_args(cli)
    return cmd


_STACK_CACHE = {}


def row_stack(blis, catalog, registry):
    """A compact per-ROW identity of the cost model that priced this run.

    report.provenance_split() detects a ledger whose rows were not all priced the same way, but its
    stack branch could never fire: the stack was recorded only at SCENARIO level, so no run row
    carried one and the branch's unit test passed by injecting a key the pipeline never wrote
    (susiejojo review #2). Recording it per row is what makes the check real -- it is what would
    have caught the v0.1.1/v0.2.0 split in the committed reports from the artifacts alone, rather
    than from the commit dates.

    Cheap: the digests/commits are resolved once per process and cached."""
    key = (blis, catalog, registry)
    if key in _STACK_CACHE:
        return _STACK_CACHE[key]
    out = {}
    for name, path in (("catalog", catalog), ("registry", registry)):
        head = None
        if path and os.path.isdir(path):
            try:
                pr = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path,
                                    capture_output=True, text=True, timeout=10)
                head = (pr.stdout or "").strip()[:12] or None if pr.returncode == 0 else None
            except (OSError, subprocess.SubprocessError):
                head = None
        if head:
            out[name] = head
    if blis and os.path.isfile(blis):
        h = hashlib.sha256()
        try:
            with open(blis, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            out["blis"] = h.hexdigest()[:12]
        except OSError:
            pass
    _STACK_CACHE[key] = out
    return out


def _config_hash(config):
    return hashlib.sha1(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def _record_shell(config, phase):
    """`config_hash` names one run (the config at its load); `config_key` names the configuration,
    so the records of one configuration across loads share it."""
    unloaded = {k: v for k, v in config.items() if k != "concurrency"}
    return {"config": config, "concurrency": config.get("concurrency"),
            "config_hash": _config_hash(config), "config_key": _config_hash(unloaded),
            "phase": phase}


def _failure_line(stderr):
    """The line that says why BLIS died: a Go panic's message, else the last fatal log, else the
    last line. A panic's last line is a bare stack frame (`main.go:19 +0x58`), which names nothing."""
    lines = [l.strip() for l in (stderr or "").splitlines() if l.strip()]
    for pick in (lambda l: l.startswith("panic:"), lambda l: "level=fatal" in l or l.startswith("fatal")):
        hits = [l for l in lines if pick(l)]
        if hits:
            return hits[-1]
    return lines[-1] if lines else ""


# --- what became of a run -----------------------------------------------------------------------
#
# A candidate the simulator or this runner REFUSES is a different fact from one that ran and missed
# an SLO: the first says nothing about the deployment's speed, the second does. Reporting both as
# "not servable" turned a sweep of refused P/D arms into a negative finding about P/D.
_LOG_MSG = re.compile(r'\bmsg="((?:[^"\\]|\\.)*)"')
_ISSUE_URL = re.compile(r"https://github\.com/[\w.-]+/[\w.-]+/issues/\d+")
# Text that differs between two candidates refused for the SAME reason and so must not split a group:
# the instance that raised it and the generated scenario's hashed file name.
_INSTANCE_PREFIX = re.compile(r"\binstance [\w-]+: ")
_SCENARIO_NAME = re.compile(r'scenario \\?"[^"\\]*\.yaml\\?"')


def refusal_reason(line):
    """(reason, issue_url) from the fatal log line the simulator printed when it refused a run.

    The reason is the log's own message with the per-candidate parts (instance id, scenario file name)
    removed, so two candidates refused for one cause share one reason string. The issue URL, if the
    message cites one, is returned apart and left in the reason as well."""
    m = _LOG_MSG.search(line or "")
    text = m.group(1).replace('\\"', '"').replace("\\\\", "\\") if m else (line or "").strip()
    text = _INSTANCE_PREFIX.sub("", text)
    text = _SCENARIO_NAME.sub("scenario", text)
    url = _ISSUE_URL.search(text)
    return text.strip(), (url.group(0) if url else None)


def outcome_of(rec):
    """(outcome, refusal) for one run record, judged from how the run ended and nothing else.

    outcome is one of
      ran            the simulator returned a usable Result (an SLO verdict is the caller's)
      refused        the simulator (a fatal log line, exit 1, or an `error` skipped-rule finding on a
                     clean exit) or this runner (an unsupported or unrenderable candidate, never
                     run) declined the candidate
      overloaded     it ran but did not finish its requests, so it is no capacity point
      timeout        it hit the run timeout
      crash          it died without a refusal message (a panic, or an exit with no fatal line)
      invalid_result it exited cleanly but its Result is unusable (refused by the schema, figures
                     that cannot be ranked on, other pricing data, no metrics)
    refusal is {"source": "engine"|"runner", "reason": ..., "issue": url or None} for a refusal,
    else None."""
    err = rec.get("error")
    rc = rec.get("returncode")
    refusing = findings_of(rec.get("skipped_rule_findings"), REFUSING_SEVERITY)
    if rc == 0 and refusing:
        # The run priced a layout vLLM refuses: BLIS's own finding is the refusal.
        reason, issue = refusal_reason(finding_text(refusing[0]))
        return "refused", {"source": "engine", "reason": reason, "issue": issue}
    if not err:
        return "ran", None
    if rc is None:
        if err.startswith(("unsupported config:", "generated scenario refused:")):
            reason = err.split(":", 1)[1].strip()
            return "refused", {"source": "runner", "reason": reason,
                               "issue": refusal_reason(reason)[1]}
        return "invalid_result", None
    if rc == -1 and (rec.get("stderr_tail") or "").strip() == "timeout":
        return "timeout", None
    if rc != 0:
        if "panic:" in err:
            return "crash", None
        if "level=fatal" in err or err.startswith("fatal"):
            reason, issue = refusal_reason(err)
            return "refused", {"source": "engine", "reason": reason, "issue": issue}
        return "crash", None
    if err.startswith(("incomplete:", "overloaded:")):
        return "overloaded", None
    return "invalid_result", None


def run_one(blis, catalog, registry, scenarios_dir, model, hardware, engine_version,
            workload, num_requests, seed, horizon, config, phase="probe", timeout=120, defaults=None,
            replay=None, fabric=DEFAULT_FABRIC, gpus_per_node=None, fields=None,
            data_override=False, acceptance=None, routing=None, verb="run", execute=None):
    """Run one kernel-priced BLIS config and return a record dict. No runs.jsonl I/O (caller writes).

    `replay` selects the trace-REPLAY path (`blis replay --agentic-scenario`) instead of
    `blis run`: pass the resolved replay descriptor (scenario/corpus/corpus_sha256/...). When it is
    None the run is a generated-workload `blis run` as before.

    `fabric` is the cluster's inter-node interconnect (a catalog networks/ class); it prices
    cross-node traffic for a multi-node run and is ignored on a single node. A trailing default
    (ib-400g) so every existing caller is byte-identical.

    `gpus_per_node` is what the specification states for a chip whose catalog entry fixes no node
    size; a chip that does fix one (GB200 NVL72) takes the catalog's and the scenario states none.

    `catalog` and `registry` are the directories the runner reads files from (a blis-substrate
    checkout at the pinned release). The simulator is told about them only when `data_override` is
    true: otherwise it prices with its embedded data (CFG-1) and the record says so.

    `fields` is the file holding the engine's field list (--fields), or None to ask the binary.

    `verb` "estimate" asks the fast form of the same scenario (a run's flags, `blis estimate`).
    `execute(cmd, timeout, env)` returns (stdout, stderr, returncode) in place of a bare subprocess,
    so a caller can cap memory and kill a slow point; the default is unchanged.
    """
    rec = _record_shell(config, phase)
    rec["data"] = "override" if data_override else "embedded"
    sim_catalog = catalog if data_override else None
    sim_registry = registry if data_override else None
    # Which cost model priced THIS row (see row_stack): makes provenance_split's stack branch able
    # to fire on real data instead of guarding an unreachable path.
    rec["pinned_stack"] = row_stack(blis, sim_catalog, sim_registry)
    try:
        node_size, states_node_size = cluster_node_size(blis, sim_catalog, hardware, gpus_per_node)
        parallel, engine, cli, router = classify_config(config, settings.vocabulary(blis, fields), node_size,
                                                            blis_cli.supports_pool_offload(blis))
        # Resolve the preset's token shape so a closed-loop run actually prices the traffic it
        # names (see WORKLOAD_IGNORED). A replay carries its lengths in the corpus, so no shape.
        shape = {} if replay else load_workload_shape(catalog, workload)
    except ConfigError as e:
        # Same row SHAPE as a real run so neither the sweeper nor the report trips on a
        # missing key (every record has wall_s, deployment, metrics, ...). returncode=None marks it
        # "not run"; error carries the reason.
        rec.update({"deployment": None, "cmd": None, "returncode": None, "wall_s": 0.0,
                    "metrics": {}, "metrics_all_instances": [], "error": f"unsupported config: {e}",
                    "stdout_tail": "", "stderr_tail": ""})
        return rec
    num_instances = cli.get("num_instances", 1)
    pd = (parallel or {}).get("pd")
    fp = footprint_gpus(parallel)
    # Fill block_size per MODEL when the candidate did not pin one (see default_block_size): the
    # adapter requires a value, and DSA models require it to be a multiple of 64.
    if settings.ENGINE_KIND == "vllm":
        engine.setdefault("block_size", default_block_size(catalog, model, hardware))
    if pd and settings.ENGINE_KIND == "vllm":
        # Both pools page identically or BLIS refuses the handoff, so ONE resolved value is
        # filled into both rather than each pool defaulting independently.
        for role in PD_ROLES:
            pd[role]["engine"].setdefault("block_size", engine["block_size"])
    # Fill the method from the DRAFTER's graph when a candidate asked for drafting without naming
    # one (the engine requires a method; see graph_speculator): the named drafter checkpoint's, else
    # the model's own. One with no speculator is refused here, naming it, not by BLIS.
    spec = engine.get("speculative") if settings.ENGINE_KIND == "vllm" else None
    if spec and not spec.get("method"):
        drafter = spec.get("draft_model") or model
        method = graph_speculator(catalog, drafter)
        if not method:
            rec.update({"deployment": None, "cmd": None, "returncode": None, "wall_s": 0.0,
                        "metrics": {}, "metrics_all_instances": [],
                        "error": (f"unsupported config: speculative decoding requested but "
                                  f"{drafter!r} declares no speculator in its catalog graph"),
                        "stdout_tail": "", "stderr_tail": ""})
            return rec
        spec["method"] = method
    # Fabric only reaches a multi-node YAML, so normalize it to the default on a single node:
    # the scenario hash then matches what the explorer reconstructs from the recorded fabric.
    multinode = bool(pd) or pool_nodes(parallel, num_instances, node_size) > 1
    fabric = fabric if multinode else DEFAULT_FABRIC
    try:
        scenario_name = write_scenario(blis, scenarios_dir, model, hardware, engine_version,
                                       parallel, engine, num_instances, fabric, router,
                                       node_size, states_node_size, acceptance, routing)
    except blis_cli.DocumentInvalid as e:
        rec.update({"deployment": None, "cmd": None, "returncode": None, "wall_s": 0.0,
                    "metrics": {}, "metrics_all_instances": [],
                    "error": f"generated scenario refused: {e}",
                    "stdout_tail": "", "stderr_tail": ""})
        return rec
    if replay:
        cmd = build_replay_cmd(blis, sim_catalog, sim_registry, scenarios_dir, scenario_name, seed,
                               defaults, cli, replay)
    else:
        cmd = build_cmd(blis, sim_catalog, sim_registry, scenarios_dir, scenario_name, workload,
                        num_requests, seed, horizon, defaults, cli, shape)
    if verb == "estimate":
        cmd[1] = "estimate"
    t0 = time.time()
    if execute is not None:
        stdout, stderr, rc = execute(cmd, timeout, sim_env(data_override))
    else:
        try:
            pr = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=sim_env(data_override))
            stdout, stderr, rc = pr.stdout, pr.stderr, pr.returncode
        except subprocess.TimeoutExpired:
            stdout, stderr, rc = "", "timeout", -1
    invalid = result_invalid(blis, stdout) if rc == 0 else None
    doc = _result_doc(stdout) if rc == 0 and not invalid else None
    metrics = parse_metrics(stdout) if rc == 0 and not invalid else {}
    seen = data_of(doc) if doc is not None else None
    findings = rule_findings_record(doc) if doc is not None else None
    refusing = findings_of(findings, REFUSING_SEVERITY)
    if rc != 0:
        error = _failure_line(stderr) or f"rc={rc}"
    elif invalid:
        error = f"Result refused: {invalid}"
    elif refusing:
        # vLLM would not start this layout, so its figures are no capacity point (outcome_of: refused).
        error = f"refused by a rule BLIS does not enforce: {finding_text(refusing[0])}"
        metrics = {}
    elif doc is not None and figure_form_problems(doc):
        error = "Result figures cannot be ranked on: " + "; ".join(figure_form_problems(doc))
        metrics = {}
    elif not metrics:
        error = "rc=0 but no cluster metrics parsed from stdout (output format changed?)"
    else:
        error = _completion_issue(metrics, cutoff=finite_grace(replay))
    # The record states the data the Result says priced the run, not the flag that asked for it.
    # A default run whose Result is not the release's embedded data is an error row: it would
    # otherwise be committed as a report priced with data it was not (CFG-1).
    if seen is not None:
        rec["data"] = seen
        rec["released_build"] = released_build(doc)
        # The binary's own version and commit ("v0.18.0+<sha>"), which pins.env cannot vouch for (#158).
        rec["simulator"] = (doc.get("revisions") or {}).get("simulator")
        if not data_override and seen != "embedded" and not error:
            error = ("priced with other data than the simulator release's embedded data "
                     "(the Result's data block does not name catalog and registry source embedded)")
    rec.update({
        # `router` and `workload` are recorded so a ledger row states the WHOLE deployment and the
        # traffic it was priced on. Without the workload field a replay row and a generated-shape
        # row were indistinguishable after the fact.
        # A disaggregated row's GPU count is BOTH pools together; `fp * num_instances` would be
        # the shared layout's footprint, which no pool necessarily runs.
        "deployment": {"parallel": parallel, "engine": engine, "num_instances": num_instances,
                       "footprint_gpus_per_instance": fp,
                       "gpus": pd_total_gpus(pd) if pd else fp * num_instances,
                       "disaggregated": bool(pd),
                       # The inter-node fabric this run was priced over, so the report shows the
                       # real interconnect instead of assuming IB. None on a single node, which
                       # prices no cross-node traffic (fabric was normalized to the default above).
                       "fabric": fabric if multinode else None,
                       # The node size the scenario was priced with, and whether the scenario states
                       # it (a chip whose catalog entry fixes it states none), so the explorer
                       # rebuilds the same scenario text and file name (#96).
                       "gpus_per_node": node_size, "states_gpus_per_node": states_node_size,
                       "scenario": scenario_name, "router": router or None,
                       # The acceptance the drafting run was priced with, as its Result
                       # records it (D8); None when drafting is off or the run failed.
                       "acceptance": acceptance_record(doc) if doc is not None else None,
                       # Each pool's routing resolution (reports.kernel.<pool>.routing); None if none.
                       "routing": routing_record(doc) if doc is not None else None,
                       "workload": ({"kind": "replay", **replay} if replay
                                    else {"kind": "shape", "preset": workload})},
        "cmd": cmd, "returncode": rc, "wall_s": round(time.time() - t0, 3),
        "metrics": metrics, "metrics_all_instances": parse_all_instances(stdout) if rc == 0 else [],
        "error": error, "stdout_tail": stdout[-2000:], "stderr_tail": stderr[-2000:],
    })
    memory = predicted_memory_record(doc) if doc is not None else None
    if memory:
        # Each pool's predicted GPU memory at start-up; absent when the Result has no such block.
        rec["predicted_memory"] = memory
    if findings:
        # Each pool's fired skipped rules, verbatim; absent when none fired.
        rec["skipped_rule_findings"] = findings
    if finite_grace(replay) and metrics:
        # Requests the grace cutoff ended mid-flight: not in any figure, and not an overload.
        rec["in_flight_at_cutoff"] = metrics.get("still_running") or 0
    if doc is not None and metrics:
        # The window every figure above is on, the Result's measured-window metrics verbatim, and
        # the whole-run aggregate kept as raw data only: nothing ranks or displays it.
        rec["basis"] = BASIS
        rec["feasibility_aggregate"] = FEASIBILITY_AGGREGATE
        measured = measured_record(doc)
        if measured:
            rec["measured"] = measured
        whole = (_engine_report(doc).get("cluster") or {}).get("whole_run")
        if whole:
            rec["whole_run"] = whole
        series = (_engine_report(doc).get("cluster") or {}).get("server_series")
        if series:
            rec["server_series"] = series
    return rec


def add_common_args(p):
    p.add_argument("--blis", default="./blis")
    p.add_argument("--fields",
                   help="the engine's field list: the pinned blis-vllm release's fields.json (scripts/fetch_fields.py). "
                        "Default: ask the binary (`blis fields --scenario` on a probe of the model and hardware)")
    p.add_argument("--catalog", default=os.environ.get("SUBSTRATE_CATALOG"),
                   help="the catalog/ of a blis-substrate checkout at the pinned release: the runner reads files from it")
    p.add_argument("--registry", default=os.environ.get("SUBSTRATE_REGISTRY"),
                   help="the registry/ of the same checkout")
    p.add_argument("--data-override", action="store_true", dest="data_override",
                   help="EXPERIMENTAL: price with --catalog/--registry instead of the simulator's embedded data; "
                        "the record is marked and the run is never a committed report")
    p.add_argument("--scenarios", required=True, help="dir to write/read generated scenario YAMLs")
    p.add_argument("--model", required=True, help="catalog short-name, e.g. glm-5.3-flash")
    p.add_argument("--hardware", required=True, help="scenario hardware key, e.g. h100")
    p.add_argument("--fabric", default=DEFAULT_FABRIC,
                   help=f"inter-node fabric (catalog networks/ class) for a multi-node run; "
                        f"ignored on a single node (default: {DEFAULT_FABRIC})")
    p.add_argument("--workload")
    p.add_argument("--num-requests", type=int, dest="num_requests")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--horizon", type=int)
    p.add_argument("--defaults", help="path to defaults.yaml (default: next to the blis binary)")
    p.add_argument("--phase", default="probe")
    p.add_argument("--timeout", type=int, default=120)
    # --- trace-REPLAY workload (blis replay --agentic-scenario) ---------------------------------
    # A replay is real recorded traffic, so it has no ISL/OSL to synthesize: naming an agentic
    # scenario switches the whole run onto `blis replay`. See build_replay_cmd.
    p.add_argument("--agentic-scenario", dest="agentic_scenario",
                   help='replay an agentic harness scenario instead of a generated workload '
                        '(e.g. "inferencex-agentx-mvp"); requires --corpus')
    p.add_argument("--corpus", help="the replay corpus file (JSONL, one trace per line)")
    p.add_argument("--corpus-sha256", dest="corpus_sha256",
                   help="the corpus file's sha256; the replay refuses a corpus that does not match")
    p.add_argument("--corpus-cache", dest="corpus_cache",
                   help="dir for parsed-corpus snapshots (output is identical with or without it)")
    p.add_argument("--benchmark-duration", dest="benchmark_duration",
                   help="the profiling sending window, e.g. 900s")
    p.add_argument("--grace-period", dest="grace_period",
                   help='how long in-flight requests may finish after the window (duration or "inf")')
    p.add_argument("--max-context-length", dest="max_context_length",
                   help='drop traces whose peak prompt+output exceeds this ("max_model_len" or a '
                        'token count). NOTE: the AgentX corpus caps requests at 256k, so a '
                        '32768-token deployment drops EVERY trace')


def replay_from_args(args):
    """The replay descriptor from parsed args, or None for a generated-workload run.

    Validated here rather than per-run: a missing corpus or digest would otherwise fail every run
    of a sweep identically, and BLIS refuses a replay that states no sha256 anyway.
    """
    if not getattr(args, "agentic_scenario", None):
        return None
    if not getattr(args, "corpus", None):
        raise ValueError("--agentic-scenario requires --corpus")
    if not os.path.exists(args.corpus):
        raise ValueError(f"--corpus {args.corpus!r}: no such file")
    if not getattr(args, "corpus_sha256", None):
        raise ValueError(
            "--agentic-scenario requires --corpus-sha256: the harness reads the dataset's default "
            "branch rather than a pinned revision, so only the file's digest ties a run to its bytes")
    r = {"scenario": args.agentic_scenario, "corpus": os.path.abspath(args.corpus),
         "corpus_sha256": args.corpus_sha256}
    for k in ("corpus_cache", "benchmark_duration", "grace_period", "max_context_length"):
        v = getattr(args, k, None)
        if v:
            r[k] = v
    return r


def require_env(args):
    """Raise ValueError (do NOT sys.exit) -- this module is imported as a library; callers in a
    main() catch it and exit."""
    missing = []
    if not args.catalog:
        missing.append("--catalog or SUBSTRATE_CATALOG (NS-6)")
    if not args.registry:
        missing.append("--registry or SUBSTRATE_REGISTRY (the runner reads acceptance profiles from it)")
    if missing:
        raise ValueError("missing required: " + "; ".join(missing))


def main():
    p = argparse.ArgumentParser(description="Run one kernel-priced BLIS config; print its record")
    add_common_args(p)
    p.add_argument("--config", required=True, help='JSON knob dict, e.g. {"tp":8,"enable_expert_parallel":true,"num_instances":2,"concurrency":32}')
    p.add_argument("--out", help="optional runs.jsonl to append to (single-run use only)")
    args = p.parse_args()
    try:
        require_env(args)
        replay = replay_from_args(args)
    except ValueError as e:
        sys.exit(str(e))
    if not args.fields:
        ask_field_list(args.blis, args.catalog, {"model": args.model, "hardware": args.hardware})
    rec = run_one(args.blis, args.catalog, args.registry, args.scenarios, args.model, args.hardware,
                  blis_cli.engine_release(args.blis, settings.ENGINE_KIND, args.fields), args.workload, args.num_requests,
                  args.seed, args.horizon,
                  json.loads(args.config), args.phase, args.timeout, args.defaults, replay,
                  fabric=args.fabric, fields=args.fields, data_override=args.data_override)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
