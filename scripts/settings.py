#!/usr/bin/env python3
"""The engine settings and pool-layout keys a spec may name, read from the simulator.

Config search keeps no list of settings (CFG-3). The engine's settings are the entries of its
field list, which `blis fields --scenario` prints at the release the binary runs; the
pool-layout keys are the properties of the deployment document's Parallelism, which `blis schema
deployment` prints (SUB-19). This module turns those two outputs into one Vocabulary that the
validator and the runner share.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blis_cli  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The pinned simulator's placements, written by knob_table.py, for rebuilding a committed run's scenario.
WRITE_AS = os.path.join(ROOT, "knobs", "write-as.json")

# The engine kind the scenarios of this process name: the spec's scenario.engine_kind, default vllm.
ENGINE_KINDS = ("vllm", "sglang")
ENGINE_KIND = "vllm"


def use_engine(kind):
    """Select the engine kind this process asks the simulator about: its field list says what is written."""
    global ENGINE_KIND
    if kind not in ENGINE_KINDS:
        raise ValueError(f"engine kind {kind!r} is none of {', '.join(ENGINE_KINDS)}")
    ENGINE_KIND = kind


def spec_engine_kind(spec):
    """The engine kind a parsed spec asks for."""
    return ((spec or {}).get("scenario") or {}).get("engine_kind") or "vllm"

# The spec's own names for fields the field list names otherwise, mapped to the field-list entry
# ("config:<name>" or "env:<NAME>"). They are config search's vocabulary, kept so committed specs
# and reports keep their keys; where each field is written is the field list's write_as.
ENGINE_BLOCK_NAMES = {
    "cache_dtype": "config:kv_cache_dtype",
    "cudagraph_mode": "config:compilation_config.cudagraph_mode",
    "custom_ops": "config:compilation_config.custom_ops",
    "decoder_replay_cudagraph_capture_sizes":
        "config:compilation_config.decoder_replay_cudagraph_capture_sizes",
    "use_trtllm_attention": "config:attention_config.use_trtllm_attention",
    "mla_prefill_backend": "config:attention_config.mla_prefill_backend",
    "indexer_kv_dtype": "config:attention_config.indexer_kv_dtype",
    "frontend": "env:VLLM_USE_RUST_FRONTEND",
    "dbo.enable_dbo": "config:enable_dbo",
    "dbo.dbo_decode_token_threshold": "config:dbo_decode_token_threshold",
    "dbo.dbo_prefill_token_threshold": "config:dbo_prefill_token_threshold",
    "eplb.enable_eplb": "config:enable_eplb",
    "eplb.num_redundant_experts": "config:eplb_config.num_redundant_experts",
    "eplb.window_size": "config:eplb_config.window_size",
    "eplb.step_interval": "config:eplb_config.step_interval",
    "kv_events.enable_kv_cache_events": "config:kv_events_config.enable_kv_cache_events",
    "kv_events.publisher": "config:kv_events_config.publisher",
    "kv_events.topic": "config:kv_events_config.topic",
    "speculative.method": "config:speculative_config.method",
    "speculative.num_spec_tokens": "config:speculative_config.num_speculative_tokens",
    "speculative.draft_model": "config:speculative_config.model",
    "speculative.kv_cache_dtype": "config:speculative_config.kv_cache_dtype",
    "speculative.draft_sample_method": "config:speculative_config.draft_sample_method",
    "speculative.rejection_sample_method": "config:speculative_config.rejection_sample_method",
    "speculative.synthetic_acceptance_length": "config:speculative_config.synthetic_acceptance_length",
    "speculative.enable_adaptive_verification":
        "config:speculative_config.enable_adaptive_verification",
    "speculative.attention_backend": "config:speculative_config.attention_backend",
}

# Spec values written in the field's own spelling: `frontend: rust` sets VLLM_USE_RUST_FRONTEND=1.
SPEC_VALUES = {"frontend": {"rust": "1", "python": "0"}}

# The write_as places a spec writes in a pool's engine block; every other field is set elsewhere.
ENGINE_PLACES = ("engine", "engine.env")


class Vocabulary:
    """The names a spec may use, as one simulator build publishes them.

    `parallel`: the pool-layout keys. `flat`: the top-level engine keys. `blocks`: each nested
    engine block and its inner keys. `release`: the engine release the field list describes.
    `source`: a phrase naming where the names came from, for messages. `kind`: the engine kind.
    `place`: spec name -> the field's write_as, for each field written in the engine block.
    `elsewhere`: field name -> write_as, for each field BLIS takes elsewhere or never.
    """

    def __init__(self, parallel, flat, blocks, release, source, status=None, kind=None, place=None,
                 elsewhere=None):
        self.parallel = frozenset(parallel)
        self.flat = frozenset(flat)
        self.blocks = {b: frozenset(v) for b, v in blocks.items()}
        self.release, self.source, self.kind = release, source, kind
        # spec name ("max_num_seqs", "speculative.method") -> its field-list entry
        self.status = dict(status or {})
        self.place = dict(place or {})
        self.elsewhere = dict(elsewhere or {})

    def engine_names(self):
        """Every top-level engine key: the flat settings and the nested blocks' names."""
        return self.flat | frozenset(self.blocks)


def renames_for(kind):
    """The engine-block renames of an engine kind: only vLLM's block spells settings differently."""
    return ENGINE_BLOCK_NAMES if kind == "vllm" else {}


def placements(field_list, renames=None):
    """(place, status, elsewhere) of a field list, each field where its write_as puts it.

    place and status are keyed by spec name: the alias of a field ENGINE_BLOCK_NAMES renames, the
    field's name for an engine setting, env.<NAME> for an environment variable. elsewhere holds the
    fields BLIS takes in the pool layout, as a flag, derives or never takes.
    """
    kind = field_list["engine"]["kind"]
    entries = {f"{f['source']}:{f['name']}": f for f in field_list["fields"]}
    bare = [k for k, e in entries.items() if not (isinstance(e.get("write_as"), dict) and e["write_as"].get("in"))]
    if bare:
        raise blis_cli.BlisCommandError(
            f"`blis fields` ({kind} {field_list['engine'].get('version')}) gives no write_as for {bare[0]} "
            f"and {len(bare) - 1} more: config search writes each field where write_as says, which "
            f"BLIS prints from v0.25.0")
    if renames is None:
        renames = renames_for(kind)
    renamed = {target: alias for alias, target in renames.items() if target in entries}
    place, status, elsewhere = {}, {}, {}
    for key, entry in entries.items():
        where = entry["write_as"]
        if where["in"] not in ENGINE_PLACES:
            elsewhere[entry["name"]] = where
            continue
        name = renamed.get(key) or (f"env.{where['path']}" if where["in"] == "engine.env" else entry["name"])
        place[name], status[name] = where, entry
    return place, status, elsewhere


def vocabulary_from(field_list, deployment_schema, renames=None):
    """A Vocabulary from a parsed field list and the deployment document's JSON Schema.

    The engine names are the fields write_as places in the engine block (placements): a field
    ENGINE_BLOCK_NAMES renames is named only by its alias, an environment variable as env.<NAME>.
    """
    place, status, elsewhere = placements(field_list, renames)
    names = set(status)
    flat = {n for n in names if "." not in n}
    blocks = {}
    for n in sorted(names - flat):
        block, _, inner = n.partition(".")
        if block not in flat:
            # A dotted name nests in the spec as it does in the engine block (quantization_config.moe.weight).
            blocks.setdefault(block, set()).add(inner.partition(".")[0])
    try:
        parallel = deployment_schema["$defs"]["deployment.Parallelism"]["properties"]
    except (KeyError, TypeError) as e:
        raise blis_cli.BlisCommandError(
            "`blis schema deployment` has no deployment.Parallelism properties") from e
    engine = field_list["engine"]
    return Vocabulary(parallel, flat, blocks, engine["version"],
                      f"`blis fields` ({engine['kind']} "
                      f"{engine['version']}) and `blis schema deployment`", status,
                      kind=engine["kind"], place=place, elsewhere=elsewhere)


def write_as_document(field_lists):
    """knobs/write-as.json: each engine's placements (spec name -> write_as), as `blis fields` gives them."""
    return {"engines": {kind: {"release": fl["engine"]["version"], "place": placements(fl)[0]}
                        for kind, fl in sorted(field_lists.items())}}


def committed_vocabulary(kind, path=WRITE_AS):
    """A Vocabulary holding the placements knob_table.py committed for `kind`, or None when it holds none:
    what rebuilds a committed run's scenario where no simulator runs (the site build)."""
    try:
        with open(path, encoding="utf-8") as f:
            entry = (json.load(f).get("engines") or {}).get(kind)
    except (OSError, ValueError):
        return None
    if not entry:
        return None
    return Vocabulary((), (), {}, entry.get("release"), os.path.relpath(path, ROOT), kind=kind,
                      place=entry.get("place"))


def _is_block(name, vocab):
    """True when the field list places fields below `name` and none at it: a mapping there holds fields."""
    return name not in vocab.place and any(n.startswith(name + ".") for n in vocab.place)


def engine_block(engine, vocab):
    """A candidate's engine settings as the pool's engine block: each field at its write_as; a copy.

    A name the field list does not place (vLLM's shorthand `moe: mxfp8` for a block's fields) is
    written as the spec names it, and the engine decides.
    """
    out = {}

    def put(path, value):
        *head, leaf = path.split(".")
        node = out
        for part in head:
            node = node.setdefault(part, {})
        node[leaf] = value

    def walk(prefix, mapping):
        for key, value in mapping.items():
            name = prefix + key
            where = vocab.place.get(name)
            if where:
                if isinstance(value, str) or isinstance(value, (int, float, bool)):
                    value = SPEC_VALUES.get(name, {}).get(value, value)
                if where["in"] == "engine.env":
                    out.setdefault("env", {})[where["path"]] = value
                else:
                    put(where["path"], value)
            elif isinstance(value, dict) and value and _is_block(name, vocab):
                walk(name + ".", value)
            else:
                put(name, value)
    walk("", engine or {})
    return out


def merge(base, over, vocab):
    """`over` laid on `base`: a mapping that holds fields (a block) merged key by key, any other value,
    a field's own mapping among them, replaced whole. A block `over` does not touch is shared, not copied."""
    def go(prefix, b, o):
        out = dict(b)
        for key, value in o.items():
            name = prefix + key
            if isinstance(value, dict) and isinstance(out.get(key), dict) and name not in vocab.place:
                out[key] = go(name + ".", out[key], value)
            else:
                out[key] = value
        return out
    return go("", base, over)


# Statuses whose field changes no decision of the engine. Sweeping one measures the same number
# in every arm, so a sweep over it is refused (VLM-3 statuses; design §5, CFG-5).
INERT = ("proven_inert", "inert_unproven")


def inert_reason(vocab, name):
    """Why sweeping `name` measures nothing, from its field-list entry, or None."""
    entry = vocab.status.get(name)
    if not entry or entry.get("status") not in INERT:
        return None
    ev = entry.get("evidence") or {}
    why = ev.get("proof") or ev.get("note") or ""
    return (f"the field list marks it {entry['status']} ({why}), so every arm of the sweep "
            f"would report the same number; state it in scenario.engine if a run should record it")


def vocabulary(blis, fields=None):
    """The Vocabulary the binary `blis` publishes, with the engine's field list from the file `fields`
    when it names one. Raises blis_cli.BlisCommandError."""
    return vocabulary_from(blis_cli.fields(blis, ENGINE_KIND, fields), blis_cli.schema(blis, "deployment"))
