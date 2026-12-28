#!/usr/bin/env python3
"""Check a layer task's hook-produced artefacts against the written task interface (UNPINNED method tool, CPU).

  python3 -B layer/tools/check_interface.py --task T [--json] [--records] [--only meta,cases,facts,iface,record]

The interface is `layer/interface/README.md` + `layer/interface/schemas/*.schema.json`: every file the task's hooks /
capture write that fixed code (the UT judge, the layer-author judge, prepare_direct, mk_runtime) reads. This tool
validates each artefact present against its schema, checks that the artefacts fixed code needs unconditionally are
present (and the conditional ones when their condition holds), and checks the cross-file consistency fixed code
assumes (cache keys, step counts, case sigs, page geometry, ...). `--records` also opens the live reference
`.pt` files (needs torch; ~1 GB per rank on a real task, memory-mapped) and checks the per-step record.

It is NOT a judge: a task that passes here can still fail `mkut.py verify ut`; a failure here names a field the
fixed code would read wrongly or not at all. It imports no framework (vllm / sglang / aiter) and never writes.
Exit 0 = no problem, 1 = problems (listed), 2 = usage error.
"""
import argparse
import glob
import hashlib
import importlib.util
import json
import os
import re
import sys

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
SCHEMA_DIR = os.path.join(LAYER, "interface", "schemas")
JUDGE_DIR = os.path.join(LAYER, "judge")

# facts ut_gates.facts_check reads unconditionally (ut_gates.py:79 FACT_FILES)
FACT_FILES = ("capture_summary", "layer", "framework", "kv", "index_sets", "act_stats", "steps", "workload")
# facts file stem -> schema file; files not listed are allowed (hooks may add facts) and not validated
FACT_SCHEMAS = {n: f"facts.{n}.schema.json" for n in FACT_FILES + (
    "checkpoint", "verify", "topk_out", "router_tie", "prefix_topk", "sglang_capture", "weight_stats", "draft")}
PREFIX_RANK_RE = re.compile(r"^prefix_rank(\d+)\.json$")
PLAIN_KV_FORMATS = ("bf16", "fp16", "fp32", "fp8_e4m3fnuz", "fp8_e4m3fn")   # ut_gates.py:2217
VERIFY = "target_verify"
DRAFT_MT_SCHEMA = "mk.mt/2"       # a drafter task (mt_cases.SCHEMA_DRAFT): facts/draft.json required
GROUPS = ("meta", "cases", "facts", "iface", "record")


class Report:
    def __init__(self, task):
        self.task, self.problems, self.warnings, self.checked = task, [], [], []

    def err(self, where, msg):
        self.problems.append({"where": where, "msg": msg})

    def warn(self, where, msg):
        self.warnings.append({"where": where, "msg": msg})


def _load_json(path):
    try:
        with open(path) as fh:
            return json.load(fh), None
    except FileNotFoundError:
        return None, "missing"
    except (OSError, ValueError) as exc:
        return None, f"not json ({exc})"


_SCHEMAS = {}


def schema(name):
    if name not in _SCHEMAS:
        with open(os.path.join(SCHEMA_DIR, name)) as fh:
            _SCHEMAS[name] = json.load(fh)
    return _SCHEMAS[name]


def validate(rep, rel, doc, schema_name):
    """Schema problems of ``doc`` (jsonschema draft 2020-12), one line per error, path-qualified."""
    import jsonschema
    v = jsonschema.Draft202012Validator(schema(schema_name), format_checker=None)
    rep.checked.append(rel)
    for e in sorted(v.iter_errors(doc), key=lambda e: list(map(str, e.absolute_path))):
        path = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in e.absolute_path) or "<root>"
        rep.err(rel, f"{path}: {e.message}")


def check_file(rep, task, rel, schema_name, required, why=""):
    doc, err = _load_json(os.path.join(task, rel))
    if err == "missing":
        if required:
            rep.err(rel, f"missing (required{': ' + why if why else ''})")
        return None
    if err:
        rep.err(rel, err)
        return None
    validate(rep, rel, doc, schema_name)
    return doc


def _fw(meta):
    """The framework name fixed code keys on (ut_gates._fw_name:280): meta.framework.name, else regime.framework."""
    return ((meta.get("framework") or {}).get("name")) or ((meta.get("regime") or {}).get("framework")) or "vllm"


def _phases(meta):
    mt = meta.get("mt") if isinstance(meta.get("mt"), dict) else {}
    return list(mt.get("phases") or meta.get("phases") or ["decode"])


def _mt_schema(meta):
    mt = meta.get("mt") if isinstance(meta.get("mt"), dict) else {}
    return mt.get("schema")


def _live_caches(kv):
    return [c for c in (kv or {}).get("caches") or [] if isinstance(c, dict) and c.get("status") != "no_cache"]


# ---------------------------------------------------------------------------------------------------------------
# per-artefact checks
# ---------------------------------------------------------------------------------------------------------------

def check_meta(rep, task):
    return check_file(rep, task, "meta.json", "meta.schema.json", True, "every judge reads it") or {}


def check_cases(rep, task):
    return check_file(rep, task, "cases.json", "cases.schema.json", True, "ut_gates.manifest_problems") or {}


def check_iface(rep, task):
    return check_file(rep, task, "run/layer_iface.json", "layer_iface.schema.json", True,
                      "family.resolve_instance / static_family_problems") or {}


def check_facts(rep, task, meta, cases):
    d = os.path.join(task, "facts")
    if not os.path.isdir(d):
        rep.err("facts/", "missing (ut_gates.facts_check: no facts dir)")
        return {}
    phases, compare = _phases(meta), (meta.get("compare") or {})
    router = compare.get("router") if isinstance(compare.get("router"), dict) else {}
    cond = {
        "checkpoint": (cases.get("weights_source") == "checkpoint", "cases.json weights_source checkpoint"),
        "verify": (VERIFY in phases, "the task declares the target_verify phase"),
        "topk_out": (isinstance(compare.get("topk_out"), dict) and bool(compare.get("topk_out")),
                     "meta.compare.topk_out declared"),
        "router_tie": (bool(router.get("tie_rel")), "meta.compare.router.tie_rel > 0"),
        "sglang_capture": (_fw(meta) == "sglang", "framework sglang (framework-keyed, ut_gates.py:917)"),
        "weight_stats": (cases.get("weights_source") == "seeded", "cases.json weights_source seeded"),
        "draft": (_mt_schema(meta) == DRAFT_MT_SCHEMA, "a drafter task (meta.mt.schema mk.mt/2, "
                                                       "ut_gates.draft_fact_problems)"),
    }
    got = {}
    for stem, sname in FACT_SCHEMAS.items():
        req, why = (True, "ut_gates.facts_check FACT_FILES") if stem in FACT_FILES else cond.get(stem, (False, ""))
        got[stem] = check_file(rep, task, f"facts/{stem}.json", sname, req, why)
    if VERIFY not in phases and os.path.isfile(os.path.join(d, "verify.json")):
        rep.err("facts/verify.json", "present in a task that declares no target_verify phase (ut_gates.py:901)")
    for f in sorted(os.listdir(d)):
        if PREFIX_RANK_RE.match(f):
            got[f[:-5]] = check_file(rep, task, f"facts/{f}", "facts.prefix_rank.schema.json", False)
    return got


def record_json_files(task):
    """{rank: [paths]} of the live reference cache's JSON sides (synth_ref.cache_path naming)."""
    cdir = os.environ.get("MK_UT_LITE_CACHE_DIR") or os.path.join(task, "cache")
    out = {}
    for p in glob.glob(os.path.join(cdir, "ref.rank*.json")):
        m = re.match(r"^ref\.rank(\d+)\.([0-9a-f]+)\.json$", os.path.basename(p))
        if m:
            out.setdefault(int(m.group(1)), []).append(p)
    return out


def current_cache_key(task):
    """The live reference key the judge would look up (the task's own ``mk_ut/synth_ref.cache_key``, stdlib only),
    or None when the task has no vendored synth_ref / it fails."""
    p = os.path.join(task, "mk_ut", "synth_ref.py")
    if not os.path.isfile(p):
        p = os.path.join(JUDGE_DIR, "synth_ref.py")
    try:
        spec = importlib.util.spec_from_file_location("mk_check_iface_synth_ref", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.cache_key(task)[0]
    except Exception:   # noqa: BLE001 -- a task without a usable synth_ref: no key, checked by the judge
        return None


def check_record_json(rep, task, meta):
    tp = int(meta.get("tp") or 1)
    files = record_json_files(task)
    key = current_cache_key(task)
    cur = {}
    for r, ps in sorted(files.items()):
        for p in ps:
            rel = os.path.relpath(p, task)
            doc, err = _load_json(p)
            if err:
                rep.err(rel, err)
                continue
            validate(rep, rel, doc, "record_meta.schema.json")
            if key and doc.get("key") == key:
                cur[r] = (p, doc)
    if not files:
        rep.warn("cache/", "no live reference cache (ref.rank<r>.<key>.json): record checks skipped (rebuilt by "
                           "synth_ref build; a frozen task normally keeps it)")
    elif key:
        miss = [r for r in range(tp) if r not in cur]
        if miss:
            rep.warn("cache/", f"no live reference for the current cache key {key[:20]} on rank(s) {miss} (stale "
                               "entries only: the judge regenerates them)")
    for p in sorted(glob.glob(os.path.join(task, "reference_io", "rank*.json"))):
        check_file(rep, task, os.path.relpath(p, task), "reference_summary.schema.json", False)
    return cur


# ---------------------------------------------------------------------------------------------------------------
# cross-file consistency (what fixed code assumes holds between artefacts)
# ---------------------------------------------------------------------------------------------------------------

def _int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def cross_checks(rep, task, meta, cases, facts, iface, records):
    kv, steps, wl = facts.get("kv") or {}, facts.get("steps") or {}, facts.get("workload") or {}
    lay, act = facts.get("layer") or {}, facts.get("act_stats") or {}
    live = _live_caches(kv)
    # kv.json caches: geometry the KV judge / prepare_direct derive slots and pages from
    for c in live:
        k = c.get("key")
        bs, epb, tpe = _int(c.get("block_size")), _int(c.get("entries_per_block")), _int(c.get("tokens_per_entry"))
        if bs and epb and tpe and epb * tpe != bs:
            rep.err("facts/kv.json", f"cache {k}: entries_per_block {epb} x tokens_per_entry {tpe} != block_size "
                                     f"{bs} (slot // entries_per_block = block, ut_gates._kv_entry_problems)")
        ps, vf = c.get("page_shape"), str(c.get("value_format") or "")
        if isinstance(ps, list) and epb and vf in PLAIN_KV_FORMATS and epb not in ps:
            rep.err("facts/kv.json", f"cache {k}: plain value_format {vf} but entries_per_block {epb} is no dim of "
                                     f"page_shape {ps} (prepare_direct reads page_shape as the page tail)")
        if not vf.startswith("bytes") and vf not in PLAIN_KV_FORMATS and vf:
            rep.err("facts/kv.json", f"cache {k}: value_format {vf!r} is neither a plain format {PLAIN_KV_FORMATS} "
                                     "nor 'bytes:<layout>' (ut_gates.kv_format_problems)")
    keys = [c.get("key") for c in live]
    if len(set(keys)) != len(keys):
        rep.err("facts/kv.json", f"duplicate cache keys {keys}")
    paths = {c.get("path") for c in live} | set(keys)
    for c in (facts.get("capture_summary") or {}).get("kv_caches") or []:
        if isinstance(c, dict) and c.get("path") not in paths and c.get("key") not in paths:
            rep.err("facts/capture_summary.json", f"kv_caches path {c.get('path')!r} is not a facts/kv.json cache")
    # layer_iface pools <-> kv.json caches
    byp = {c.get("path"): c for c in live}
    for p in iface.get("pools") or []:
        if not isinstance(p, dict):
            continue
        c = byp.get(p.get("path"))
        if c is None:
            rep.err("run/layer_iface.json", f"pool {p.get('name')!r} path {p.get('path')!r} is not a facts/kv.json "
                                            "cache path")
            continue
        for a, b in (("fmt", "value_format"), ("page_size", "block_size"), ("entries_per_block", "entries_per_block")):
            if p.get(a) is not None and c.get(b) is not None and p.get(a) != c.get(b):
                rep.err("run/layer_iface.json", f"pool {p.get('name')}: {a} {p.get(a)!r} != facts/kv.json {b} "
                                                f"{c.get(b)!r}")
    if live and iface and not iface.get("pools"):
        rep.err("run/layer_iface.json", "no pools but facts/kv.json records live caches")
    # identity fields repeated across files
    fam = (meta.get("family") or {}).get("id")
    if iface and fam and iface.get("family") != fam:
        rep.err("run/layer_iface.json", f"family {iface.get('family')!r} != meta.family.id {fam!r}")
    fj, _ = _load_json(os.path.join(task, "run", "family.json"))
    if isinstance(fj, dict) and fam and fj.get("family") != fam:
        rep.err("run/family.json", f"family {fj.get('family')!r} != meta.family.id {fam!r}")
    fwn = (meta.get("framework") or {}).get("name")
    if iface and fwn and (iface.get("framework") or {}).get("name") not in (None, fwn):
        rep.err("run/layer_iface.json", f"framework.name {(iface.get('framework') or {}).get('name')!r} != "
                                        f"meta.framework.name {fwn!r}")
    tp = _int(meta.get("tp"))
    mtp = _int((cases.get("multi_rank") or {}).get("tp"))
    if tp and mtp and tp != mtp:
        rep.err("cases.json", f"multi_rank.tp {mtp} != meta.tp {tp}")
    itp = _int((iface.get("iface") or {}).get("tp"))
    if tp and itp and tp != itp:
        rep.err("run/layer_iface.json", f"iface.tp {itp} != meta.tp {tp}")
    ck = facts.get("checkpoint") or {}
    if ck and meta.get("representative_index") is not None and ck.get("layer") != meta.get("representative_index"):
        rep.err("facts/checkpoint.json", f"layer {ck.get('layer')} != meta.representative_index "
                                         f"{meta.get('representative_index')}")
    # steps / cases / workload
    sl = steps.get("steps") if isinstance(steps.get("steps"), list) else []
    if steps and steps.get("n_steps") is not None and steps.get("n_steps") != len(sl):
        rep.err("facts/steps.json", f"n_steps {steps.get('n_steps')} != len(steps) {len(sl)}")
    for i, s in enumerate(sl):
        if isinstance(s, dict) and s.get("index") is not None and s.get("index") != i:
            rep.err("facts/steps.json", f"steps[{i}].index {s.get('index')} != {i}")
            break
    lc = [c for c in cases.get("layer_cases") or [] if isinstance(c, dict)]
    sigs = [c.get("sig") for c in lc]
    if lc and sl:
        seed0 = [cases.get("seed", 0)]      # mt_cases.ref_index_problems: one run per (case, seed)
        want = sum((_int(c.get("steps")) or 0) * len(c.get("seeds") or seed0) for c in lc)
        if want != len(sl):
            rep.err("facts/steps.json", f"{len(sl)} steps != sum over cases.json layer_cases of steps x seeds {want}")
        st_sigs = {s.get("case") for s in sl if isinstance(s, dict)}
        miss = [g for g in sigs if g not in st_sigs]
        extra = sorted(str(g) for g in st_sigs - set(sigs))
        if miss:
            rep.err("facts/steps.json", f"case sig(s) {miss} of cases.json have no captured step")
        if extra:
            rep.err("facts/steps.json", f"steps name case(s) {extra} that cases.json does not declare")
    if lc and wl:
        ran = {r.get("sig") for r in wl.get("runs") or [] if isinstance(r, dict)}
        miss = [g for g in sigs if g not in ran]
        if miss:
            rep.err("facts/workload.json", f"no run of cases.json sig(s) {miss}")
        have = {_int(r.get("ctx")) for r in wl.get("runs") or [] if isinstance(r, dict)}
        gone = [b for b in meta.get("context_buckets") or [] if _int(b) not in have]
        if gone:
            rep.err("facts/workload.json", f"no run at meta.context_buckets {gone} (ut_gates.facts_check)")
    ph = set(_phases(meta))
    bad = sorted({str(s.get("phase")) for s in sl if isinstance(s, dict) and s.get("phase") not in ph | {None}})
    if bad:
        rep.err("facts/steps.json", f"step phase(s) {bad} not in the task's phases {sorted(ph)}")
    if meta.get("phases") and isinstance(meta.get("mt"), dict) and meta["mt"].get("phases") \
            and list(meta["phases"]) != list(meta["mt"]["phases"]):
        rep.err("meta.json", f"phases {meta['phases']} != mt.phases {meta['mt']['phases']}")
    # layer.json / act_stats.json
    if lay and len(lay.get("arg_roles") or []) != len(lay.get("args") or []):
        rep.err("facts/layer.json", "arg_roles does not cover every layer arg (ut_gates.facts_check)")
    by = {a.get("index"): a for a in act.get("args") or [] if isinstance(a, dict)}
    for j, r in enumerate(lay.get("arg_roles") or []):
        if r == "act" and act and not (by.get(j) or {}).get("profile"):
            rep.err("facts/act_stats.json", f"act arg {j} has no profile (ut_gates.facts_check)")
    isets = facts.get("index_sets") or {}
    if isets and (meta.get("index_sets") or {}) != (isets.get("declaration") or {}):
        rep.err("facts/index_sets.json", "declaration != meta.index_sets (ut_gates.facts_check)")
    tko = (meta.get("compare") or {}).get("topk_out")
    if isinstance(tko, dict) and tko and isinstance(facts.get("topk_out"), dict) \
            and facts["topk_out"].get("declaration") != tko:
        rep.err("facts/topk_out.json", "declaration != meta.compare.topk_out (ut_gates.topk_facts_problems)")
    v = facts.get("verify")
    if isinstance(v, dict):
        mv = ((meta.get("mt") or {}).get("verify")) or {}
        if v.get("framework") not in (None, _fw(meta)):
            rep.err("facts/verify.json", f"framework {v.get('framework')!r} != the task's {_fw(meta)!r}")
        if mv and v.get("q_per_req") != mv.get("q_per_req"):
            rep.err("facts/verify.json", f"q_per_req {v.get('q_per_req')} != meta.mt.verify.q_per_req "
                                         f"{mv.get('q_per_req')}")
        if mv and ((v.get("source") or {}).get("meta_mt_verify")) != mv:
            rep.err("facts/verify.json", "source.meta_mt_verify != meta.mt.verify")
    # prefix_rank<r> / live reference JSON
    n = len(sl) if sl else None
    for stem, doc in facts.items():
        if stem.startswith("prefix_rank") and isinstance(doc, dict) and n is not None \
                and doc.get("n_steps") is not None and doc.get("n_steps") != n:
            rep.err(f"facts/{stem}.json", f"n_steps {doc.get('n_steps')} != facts/steps.json {n}")
    for r, (p, doc) in sorted(records.items()):
        rel = os.path.relpath(p, task)
        if n is not None and doc.get("n_steps") is not None and doc.get("n_steps") != n:
            rep.err(rel, f"n_steps {doc.get('n_steps')} != facts/steps.json {n}")
        if tp and doc.get("tp") is not None and doc.get("tp") != tp:
            rep.err(rel, f"tp {doc.get('tp')} != meta.tp {tp}")
        man = hashlib.sha256(json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if cases and doc.get("manifest") not in (None, man):
            rep.err(rel, "manifest sha != sha of cases.json (the reference was built for another case list)")


# ---------------------------------------------------------------------------------------------------------------
# optional: the .pt record (torch)
# ---------------------------------------------------------------------------------------------------------------

def _project(x, depth=0):
    """JSON projection of a record value: tensors -> {"tensor": shape, "dtype"}; other leaves as is."""
    if hasattr(x, "shape") and hasattr(x, "dtype") and hasattr(x, "numel"):
        return {"tensor": [int(d) for d in x.shape], "dtype": str(x.dtype).replace("torch.", "")}
    if isinstance(x, dict):
        return {str(k): _project(v, depth + 1) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_project(v, depth + 1) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


def record_cache_ids(extra):
    """The cache ids a step's extra records (ut_gates.kv_entries:1379): kv_caches[].key, else the flat record's
    layer_name / attn_module."""
    if not isinstance(extra, dict):
        return []
    if isinstance(extra.get("kv_caches"), list):
        return [e.get("key") for e in extra["kv_caches"] if isinstance(e, dict)]
    if "kv_window" not in extra and "block_size" not in extra:
        return []
    return [extra.get("layer_name") or extra.get("attn_module")]


def check_record_pt(rep, task, meta, cases, facts, records):
    try:
        import torch
    except ImportError:
        rep.warn("cache/", "--records: torch not importable, the .pt side is not checked")
        return
    live = _live_caches(facts.get("kv"))
    known = {c.get("key") for c in live} | {c.get("path") for c in live}
    n = len((facts.get("steps") or {}).get("steps") or [])
    for r, (p, _doc) in sorted(records.items()):
        pt = p[:-5] + ".pt"
        rel = os.path.relpath(pt, task)
        if not os.path.isfile(pt):
            rep.err(rel, "missing (its .json side exists)")
            continue
        try:
            d = torch.load(pt, map_location="cpu", mmap=True, weights_only=False)
        except Exception as exc:   # noqa: BLE001
            rep.err(rel, f"cannot be loaded ({type(exc).__name__}: {exc})")
            continue
        steps = d.get("steps") if isinstance(d, dict) else None
        head = {k: v for k, v in d.items() if k != "steps"} if isinstance(d, dict) else d
        proj = _project(head)
        if isinstance(proj, dict):
            proj["steps"] = [_project(s) for s in (steps or [])]
        validate(rep, rel, proj, "record.schema.json")
        if not isinstance(steps, list):
            continue
        if n and len(steps) != n:
            rep.err(rel, f"{len(steps)} steps != facts/steps.json {n}")
        if meta.get("representative_index") is not None and d.get("layer_index") != meta["representative_index"]:
            rep.err(rel, f"layer_index {d.get('layer_index')} != meta.representative_index")
        first = None
        for i, s in enumerate(steps):
            ids = record_cache_ids((s or {}).get("extra"))
            unknown = [k for k in ids if k not in known]
            if unknown and live:
                rep.err(rel, f"step {i}: record cache id(s) {unknown} are not facts/kv.json cache keys / paths")
                break
            if first is None:
                first = ids
            elif ids != first and isinstance(((s or {}).get("extra") or {}).get("kv_caches"), list):
                rep.err(rel, f"step {i}: record caches {ids} != step 0's {first}")
                break
        multi = isinstance(((steps[0] or {}).get("extra") or {}).get("kv_caches"), list) if steps else False
        if live and first is not None and multi:
            keys = sorted(str(c.get("key")) for c in live)
            if sorted(str(k) for k in first) != keys:
                rep.err(rel, f"record caches {sorted(map(str, first))} != facts/kv.json cache keys {keys}")
        kv = facts.get("kv") or {}
        if steps and "multi_cache" in kv and bool(kv.get("multi_cache")) != multi:
            rep.err(rel, f"facts/kv.json multi_cache {kv.get('multi_cache')} but the record "
                         f"{'uses' if multi else 'does not use'} extra.kv_caches[]")
        for msg in _mk_cases_problems(d, cases, len(steps)):
            rep.err(rel, msg)
        sem = (facts.get("verify") or {}).get("seq_lens_semantics")
        for e in d.get("mk_cases") or []:
            if not isinstance(e, dict) or e.get("phase") != VERIFY:
                continue
            for i in range(int(e.get("first_step") or 0), int(e.get("first_step") or 0) + int(e.get("steps") or 0)):
                v = ((steps[i] if i < len(steps) else {}) or {}).get("extra", {}).get("verify")
                if not isinstance(v, dict):
                    rep.err(rel, f"step {i} ({e.get('sig')}): a target_verify step without extra.verify")
                    break
                if sem and v.get("seq_lens_semantics") not in (None, sem):
                    rep.err(rel, f"step {i}: extra.verify.seq_lens_semantics {v.get('seq_lens_semantics')!r} != "
                                 f"facts/verify.json {sem!r}")
                    break
        del d


def _mk_cases_problems(ref, cases, n):
    """mt_cases.ref_index_problems (MT records): the mk_cases index == the manifest's (case, seed) list, contiguous,
    covering every step."""
    idx = (ref or {}).get("mk_cases")
    if idx is None:
        return []
    if not isinstance(idx, list):
        return ["mk_cases is not a list"]
    seed0 = int((cases or {}).get("seed", 0))
    want = [(c.get("sig"), int(x)) for c in (cases or {}).get("layer_cases") or [] for x in (c.get("seeds") or [seed0])]
    got = [(e.get("sig"), int(e.get("seed", -1))) for e in idx if isinstance(e, dict)]
    if cases and got != want:
        return [f"mk_cases (sig, seed) {got[:4]}... != cases.json {want[:4]}..."]
    out, k = [], 0
    for e in idx:
        if int(e.get("first_step", -1)) != k:
            out.append(f"mk_cases {e.get('sig')}: first_step {e.get('first_step')} != {k}")
        k = int(e.get("first_step") or 0) + int(e.get("steps") or 0)
    if k != n:
        out.append(f"mk_cases covers {k} steps, the record has {n}")
    return out


# ---------------------------------------------------------------------------------------------------------------

def check_task(task, records=False, only=None):
    task = os.path.abspath(task)
    rep = Report(task)
    only = set(only or GROUPS)
    meta = check_meta(rep, task) if "meta" in only else (_load_json(os.path.join(task, "meta.json"))[0] or {})
    cases = check_cases(rep, task) if "cases" in only else (_load_json(os.path.join(task, "cases.json"))[0] or {})
    iface = check_iface(rep, task) if "iface" in only else {}
    facts = check_facts(rep, task, meta, cases) if "facts" in only else {}
    recs = check_record_json(rep, task, meta) if "record" in only else {}
    cross_checks(rep, task, meta, cases, {k: v for k, v in facts.items() if v is not None}, iface, recs)
    if records and "record" in only:
        check_record_pt(rep, task, meta, cases, {k: v for k, v in facts.items() if v is not None}, recs)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--json", action="store_true", help="print one JSON object")
    ap.add_argument("--records", action="store_true", help="also load the live reference .pt files (torch)")
    ap.add_argument("--only", default=None, help=f"comma list of {','.join(GROUPS)} (default: all)")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.task):
        print(f"no task dir {a.task}", file=sys.stderr)
        return 2
    only = [x.strip() for x in a.only.split(",")] if a.only else None
    if only and any(x not in GROUPS for x in only):
        print(f"--only: unknown group in {only} (known {GROUPS})", file=sys.stderr)
        return 2
    rep = check_task(a.task, records=a.records, only=only)
    ok = not rep.problems
    if a.json:
        print(json.dumps({"schema": "mk.check_interface/1", "task": rep.task, "ok": ok, "problems": rep.problems,
                          "warnings": rep.warnings, "checked": rep.checked}, indent=1))
    else:
        for p in rep.problems:
            print(f"PROBLEM {p['where']}: {p['msg']}")
        for w in rep.warnings:
            print(f"warning {w['where']}: {w['msg']}")
        print(f"{'OK' if ok else 'FAIL'}: {len(rep.problems)} problem(s), {len(rep.warnings)} warning(s), "
              f"{len(rep.checked)} artefact(s) validated ({rep.task})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
