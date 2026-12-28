"""WP-T / MKSLIM3-T1: the op templates' host launchers (``knowledge/op_templates/<op>/mk_stage.py``) read what is not
a port by ROLE, as the step's KV handle declares it, ``kv.mk_fields = {role: dotted path}`` (kernel-ut
``layer/interface/README.md`` §6). They name no framework field: an undeclared role the launch needs is refused. The
names tried before (c3832199's ``FALLBACK_FIELDS``) are the deprecated ``op_templates/legacy_fields.json``, used only
in a workspace prepared with --legacy-fields (``kernel_src/mk_fields.json`` ``legacy``); a handle class without the
attribute may be declared by class name (``mk_fields.json`` ``classes``, the proven hooks package).

CPU, real torch tensors, a fake stage module (the template's literal parameters + the case's) and a fake
``mk_runtime``. Per launcher and case: the old-named handle with the legacy opt-in, and a handle whose attributes are
all renamed but declared in ``mk_fields`` (or by class name), give the same stage arguments (same tensors; equal
contents for what the launcher allocates); without a declaration and without the opt-in, the old-named handle is
refused with the role named; with the opt-in, the renamed handle without ``mk_fields`` is refused (the legacy names
are the only other coupling). ``scratch/mkslim3/wpt1/equiv.py``: the opt-in arguments == c3832199's."""
import ast
import importlib.util
import json
import os
import sys
import types
from types import SimpleNamespace as NS
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES = os.path.join(LA, "knowledge", "op_templates")
with open(os.path.join(TEMPLATES, "legacy_fields.json")) as _fh:
    LEGACY = json.load(_fh)
OPT_IN = {"schema": "mk.fields/1", "legacy": LEGACY["ops"]}         # kernel_src/mk_fields.json of --legacy-fields
ROLE_LAUNCHERS = ("decode_attention", "delta_rule_decode", "mla_decode", "rope_kv", "sparse_indexer",
                  "sparse_latent_attn")
STUBS = {
    "decode_attention": {"SCRATCH_ELEMS": 16, "SPLITTING": False, "TASKS": 1, "ESIZE": 2},
    "delta_rule_decode": {"TASKS": 1, "ws_bytes": lambda w: 64},
    "mla_decode": {"AB_VEC": False, "IDX": False, "KV_ALIGN": 16, "TASKS": 1, "VEC_WUV": False, "WUV_VROW": False,
                   "ws_bytes": lambda w: 64},
    "rope_kv": {"TASKS": 1},
    "sparse_indexer": {"n_tasks": lambda w: 1, "scratch_elems": lambda w: (4, 4, 0)},
    "sparse_latent_attn": {"BT_ARGS": (), "CMAIN": 1, "CIDX": 1, "HAS_CMP": False, "HAS_IDX": False, "QKV_ROWS": 1,
                           "flags_bytes": lambda w: 64, "ws_bytes": lambda n: 64},
}


def _literals(path):
    out = {}
    for n in ast.parse(open(path).read()).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            try:
                out[n.targets[0].id] = ast.literal_eval(n.value)
            except ValueError:
                pass
    return out


def load(op, consts=None, path=None, stage_path=None, fields=None):
    """The launcher ``path`` (default: the template's) imported against a fake ``stage_<op>`` (literal parameters of
    ``stage_path``, default the template's device file, + STUBS + ``consts``) and a fake ``mk_runtime``; ``fields``:
    the workspace's ``kernel_src/mk_fields.json`` (None: no file)."""
    stage = types.ModuleType(f"stage_{op}")
    vals = _literals(stage_path or os.path.join(TEMPLATES, op, f"stage_{op}.py"))
    vals.update(STUBS[op])
    vals.update(consts or {})
    vals.setdefault(f"{op}_launcher", lambda *a, **k: (lambda *a2, **k2: None))
    vals.setdefault(f"stage_{op}", None)
    for k, v in vals.items():
        setattr(stage, k, v)
    rt = types.ModuleType("mk_runtime")
    rt.__path__ = []
    scratch = types.ModuleType("mk_runtime.scratch")
    scratch.CTL_BYTES = 64
    host = types.ModuleType("mk_runtime.host")
    host.PeerGroup = object
    sk = types.ModuleType("mk_runtime.selftest_kernels")
    sk.build_allreduce = lambda **kw: None
    rt.scratch, rt.host, rt.selftest_kernels = scratch, host, sk
    fakes = {f"stage_{op}": stage, "mk_runtime": rt, "mk_runtime.scratch": scratch, "mk_runtime.host": host,
             "mk_runtime.selftest_kernels": sk}
    saved = list(sys.path)
    try:
        with mock.patch.dict(sys.modules, fakes):
            spec = importlib.util.spec_from_file_location(f"_wpt_mk_stage_{op}",
                                                          path or os.path.join(TEMPLATES, op, "mk_stage.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    if hasattr(mod, "_FIELDS"):
        mod._FIELDS["doc"] = dict(fields or {})
    return mod


def sig(x, fixture_ptrs):
    """A comparable form of a stage argument: a fixture tensor by address, an allocated one by contents."""
    if isinstance(x, dict):
        return {k: sig(v, fixture_ptrs) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(sig(v, fixture_ptrs) for v in x)
    if torch.is_tensor(x):
        p = x.data_ptr()
        return (tuple(x.shape), str(x.dtype), ("fixture", fixture_ptrs[p]) if p in fixture_ptrs else x.tolist())
    return x


def ptrs(*objs):
    out, seen = {}, set()

    def walk(o, name):
        if id(o) in seen:
            return
        seen.add(id(o))
        if torch.is_tensor(o):
            out.setdefault(o.data_ptr(), name)
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{name}[{k}]")
        elif isinstance(o, (tuple, list)):
            for i, v in enumerate(o):
                walk(v, f"{name}[{i}]")
        elif isinstance(o, NS):
            for k, v in vars(o).items():
                walk(v, f"{name}.{k}")
    for i, o in enumerate(objs):
        walk(o, str(i))
    return out


def no_capture():
    return mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False)


I32, I64, F32, BF = torch.int32, torch.int64, torch.float32, torch.bfloat16


def t(shape, dtype, fill=None):
    if dtype.is_floating_point:
        return torch.zeros(shape, dtype=dtype) if fill is None else torch.full(shape, fill, dtype=dtype)
    return torch.arange(int(torch.tensor(shape).prod()), dtype=dtype).reshape(shape) if fill is None else \
        torch.full(shape, fill, dtype=dtype)


# -- cases: (op, consts, width, call(mod, layer, kv) -> args, fallback (layer, kv), renamed (layer, kv, mk_fields)) --

def _decode_paged_fold():
    cache, bt, seq, slots = t((4, 8192), BF), t((2, 4), I32), t((2,), I32, 5), t((2,), I64)
    ks, vs, sinks = t((), F32, 1.0), t((), F32, 2.0), t((8,), F32, 0.5)
    fb = (NS(self_attn=NS(attn=NS(_k_scale=ks, _v_scale=vs), sinks=sinks)),
          NS(cache=cache, md=NS(block_table=bt, seq_lens=seq), slots=slots))
    rn = (NS(blk=NS(kscale=ks, vscale=vs, sink_logits=sinks)),
          NS(kvbuf=cache, meta=NS(tbl=bt, lens=seq), slot_rows=slots),
          {"cache": "kvbuf", "metadata": "meta", "block_table": "meta.tbl", "seq_lens": "meta.lens",
           "slot_mapping": "slot_rows", "k_scale": "blk.kscale", "v_scale": "blk.vscale", "sinks": "blk.sink_logits"})
    return {"KV_WRITE": "fold", "KV_SCALE": "fp32", "SINKS": True, "SINK_FMT": "fp32", "K_PORT": "k",
            "V_PORT": "v"}, 2, fb, rn


def _decode_token_pool():
    k, v, r2t = t((32, 256), BF), t((32, 256), BF), t((4, 16), I32)
    rows, seq, slots = t((2,), I64), t((2,), I32, 3), t((2,), I64)
    fb = (NS(), NS(cache=None, md=None, k_cache=k, v_cache=v, req_to_token=r2t, req_pool_indices=rows,
                   seq_lens_i32=seq, slots=slots))
    rn = (NS(), NS(kb=k, vb=v, table=r2t, rows=rows, lens=seq, out_rows=slots),
          {"k_cache": "kb", "v_cache": "vb", "token_table": "table", "table_rows": "rows", "seq_lens_i32": "lens",
           "slot_mapping": "out_rows"})
    return {"BT_ROWS": "req_pool", "KV_SPLIT": True, "KV_WRITE": "fold", "KV_PAGE_STRIDE": 256,
            "KV_V_PAGE_STRIDE": 256, "BT_STRIDE": 16, "K_PORT": "k", "V_PORT": "v"}, 2, fb, rn


def _decode_verify():
    cache, bt, seq = t((4, 8192), BF), t((2, 4), I32), t((2,), I32, 6)
    fb = (NS(), NS(cache=cache, md=NS(block_tables=bt, context_lens=seq), q_per_req=2, verify_seq_lens=[8, 8]))
    rn = (NS(), NS(c=cache, m=NS(b=bt, s=seq), q=2, prefix_only=True),
          {"cache": "c", "block_table": "m.b", "seq_lens": "m.s", "q_per_req": "q", "verify_seq_lens": "prefix_only"})
    return {"BT_STRIDE": 4}, 4, fb, rn


def _delta_rule():
    a_log, dt, nw = t((4,), F32), t((4,), BF), t((128,), BF)
    state, idx = t((4, 16), F32), t((2,), I32)
    fb = (NS(linear_attn=NS(A_log=a_log, dt_bias=dt, norm=NS(weight=nw))),
          NS(ssm_state=state, md=NS(non_spec_state_indices_tensor=idx)))
    rn = (NS(mixer=NS(alog=a_log, dtb=dt, gnorm=NS(weight=nw))), NS(rec=state, meta=NS(rows=idx)),
          {"module": "mixer", "a_log": "alog", "dt_bias": "dtb", "norm": "gnorm", "state": "rec",
           "state_indices": "meta.rows"})
    return {}, 2, fb, rn


def _mla():
    wk = t((4, 64, 256), BF)
    cache, bt, seq, slots = t((4, 576), BF), t((2, 4), I32), t((2,), I32, 4), t((2,), I64)
    fb = (NS(attn=NS(W_UK_T=wk)), NS(cache=cache, md=NS(decode=NS(block_table=bt, seq_lens=seq), slot_mapping=slots)))
    rn = (NS(attn=NS(W_UK_T=wk)), NS(c=cache, m=NS(bt=bt, sl=seq, sm=slots)),
          {"cache": "c", "block_table": "m.bt", "seq_lens": "m.sl", "slot_mapping": "m.sm"})
    return {}, 2, fb, rn


def _rope():
    cs, ks, vs = t((16, 128), BF), t((), F32, 1.0), t((), F32, 2.0)
    cache, slots = t((4, 512), BF), t((2,), I64)
    fb = (NS(self_attn=NS(rotary_emb=NS(cos_sin_cache=cs), attn=NS(k_scale=ks, v_scale=vs))),
          NS(cache=cache, md=NS(slot_mapping=slots)))
    rn = (NS(rot=NS(tab=cs), scales=NS(k=ks, v=vs)), NS(c=cache, s=slots),
          {"cos_sin_cache": "rot.tab", "k_scale": "scales.k", "v_scale": "scales.v", "cache": "c",
           "slot_mapping": "s"})
    return {"KV_SCALE": "fp32"}, 2, fb, rn


def _indexer_single():
    cache, bt, seq, slots = t((4, 1024), BF), t((2, 4), I32), t((2,), I32, 9), t((2,), I64)
    fb = (NS(), NS(cache=cache, md=NS(block_table_tensor=bt, seq_lens_tensor=seq), slot_mapping=slots))
    rn = (NS(), NS(c=cache, m=NS(bt=bt, sl=seq), s=slots),
          {"cache": "c", "block_table": "m.bt", "seq_lens": "m.sl", "slot_mapping": "s"})
    return {"KV_WRITE": "fold", "BT_STRIDE": 4}, 2, fb, rn


def _indexer_multi():
    cache, bt, seq, slots = t((4, 1024), BF), t((2, 4), I32), t((2,), I32, 9), t((2,), I64)
    key = "model.layers.0.self_attn.indexer"
    fb = (NS(), NS(bufs={key: (None, cache)}, tables={key: bt}, slots={key: slots}, seq_lens=seq))
    rn = (NS(), NS(b={key: (None, cache)}, tb={key: bt}, sl={key: slots}, lens=seq),
          {"cache_bufs": "b", "cache_tables": "tb", "cache_slots": "sl", "cache_seq_lens": "lens"})
    return {"KV_WRITE": "fold", "BT_STRIDE": 4, "CACHE_KEY": "indexer"}, 2, fb, rn


def _indexer_verify():
    cache, bt, seq = t((4, 1024), BF), t((2, 4), I32), t((2,), I32, 9)
    fb = (NS(), NS(cache=cache, md=NS(block_table=bt, seq_lens=seq), q_per_req=2))
    rn = (NS(), NS(c=cache, m=NS(bt=bt, sl=seq), q=2),
          {"cache": "c", "block_table": "m.bt", "seq_lens": "m.sl", "q_per_req": "q"})
    return {"BT_STRIDE": 4}, 4, fb, rn


def _latent():
    buf, bt = torch.zeros((4, 64), dtype=torch.uint8), t((1, 4), I32)
    name = "model.layers.0.attn.swa_cache"
    fb = (NS(attn=NS(swa=NS(kv_cache=buf, prefix=name))), NS(tables={name: bt}, bufs={name: (None, buf)}, q_per_req=1))
    rn = (NS(attn=NS(swa=NS(bound=buf, regname=name))), NS(tb={name: bt}, bf={name: (None, buf)}, q=1),
          {"cache_tables": "tb", "cache_bufs": "bf", "module_cache": "bound", "module_name": "regname", "q_per_req": "q"})
    return {}, 1, fb, rn


def _slot_call(mod, layer, kv, width):
    return mod.slot_args(layer, width, kv=kv)


def _latent_call(mod, layer, kv, width):
    return {"cache": mod._cache(layer, kv, "attn.swa", torch.uint8), "q": mod._q_per_req(kv, width)}


CASES = {
    "decode_attention/paged_fold": ("decode_attention", _decode_paged_fold, _slot_call),
    "decode_attention/token_pool": ("decode_attention", _decode_token_pool, _slot_call),
    "decode_attention/verify": ("decode_attention", _decode_verify, _slot_call),
    "delta_rule_decode": ("delta_rule_decode", _delta_rule, _slot_call),
    "mla_decode": ("mla_decode", _mla, _slot_call),
    "rope_kv/paged_scaled": ("rope_kv", _rope, _slot_call),
    "sparse_indexer/single_fold": ("sparse_indexer", _indexer_single, _slot_call),
    "sparse_indexer/multi_fold": ("sparse_indexer", _indexer_multi, _slot_call),
    "sparse_indexer/verify": ("sparse_indexer", _indexer_verify, _slot_call),
    "sparse_latent_attn": ("sparse_latent_attn", _latent, _latent_call),
}


def run_case(name, path=None, opt_in=True):
    """``(old-named args, renamed + mk_fields args)`` of one case, each on a fresh copy of the launcher (no shared
    caches); the old-named handle with the legacy opt-in (``opt_in``), the renamed one without."""
    op, make, call = CASES[name]
    consts, width, (layer, kv), (layer2, kv2, fields) = make()
    known = ptrs(layer, kv)
    with no_capture():
        got = sig(call(load(op, consts, path, fields=OPT_IN if opt_in else None), layer, kv, width), known)
        kv2.mk_fields = fields
        known2 = {p: known.get(p, n) for p, n in ptrs(layer2, kv2).items()}
        got2 = sig(call(load(op, consts, path), layer2, kv2, width), known2)
    return got, got2


@pytest.mark.parametrize("name", sorted(CASES))
def test_mk_fields_gives_the_same_stage_arguments(name):
    got, got2 = run_case(name)
    assert got == got2


@pytest.mark.parametrize("name", sorted(CASES))
def test_class_declaration_gives_the_same_stage_arguments(name):
    """A handle class without the attribute, declared by class name in kernel_src/mk_fields.json ``classes``."""
    op, make, call = CASES[name]
    consts, width, (layer, kv), (layer2, kv2, fields) = make()
    known = ptrs(layer, kv)
    cls = type("RenamedKV", (), {})
    kv3 = cls()
    for k, v in vars(kv2).items():
        setattr(kv3, k, v)
    known2 = {p: known.get(p, n) for p, n in ptrs(layer2, kv2).items()}
    with no_capture():
        got = sig(call(load(op, consts, fields=OPT_IN), layer, kv, width), known)
        got3 = sig(call(load(op, consts, fields={"classes": {"RenamedKV": fields}}), layer2, kv3, width), known2)
        with pytest.raises(RuntimeError, match="does not declare role"):
            call(load(op, consts, fields={"classes": {"OtherKV": fields}}), layer2, kv3, width)
    assert got == got3


@pytest.mark.parametrize("name", sorted(CASES))
def test_undeclared_roles_are_refused_without_the_opt_in(name):
    """The old names alone are not read any more: no mk_fields, no opt-in -> refused, the role and the fix named."""
    op, make, call = CASES[name]
    consts, width, (layer, kv), _rn = make()
    with no_capture(), pytest.raises(RuntimeError) as ei:
        call(load(op, consts), layer, kv, width)
    msg = str(ei.value)
    assert "does not declare role" in msg and "mk_fields" in msg and "references/op_templates.md" in msg, msg


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_missing_required_role_is_named(name):
    """mk_fields without one role the case needs: refused, naming that role (no guess from the other names)."""
    op, make, call = CASES[name]
    consts, width, _fb, (layer2, kv2, fields) = make()
    optional = {"metadata", "q_per_req", "verify_seq_lens", "module_cache", "module_name", "cache_tables",
                "cache_bufs" if op == "sparse_indexer" else "", "module" if op == "delta_rule_decode" else ""}
    for role in sorted(set(fields) - optional):
        kv2.mk_fields = {k: v for k, v in fields.items() if k != role}
        with no_capture(), pytest.raises(RuntimeError) as ei:
            call(load(op, consts), layer2, kv2, width)
        assert f"does not declare role {role!r}" in str(ei.value), (role, str(ei.value))


@pytest.mark.parametrize("name", sorted(CASES))
def test_with_the_opt_in_renamed_attributes_are_refused(name):
    op, make, call = CASES[name]
    consts, width, _fb, (layer2, kv2, _fields) = make()
    with no_capture(), pytest.raises(RuntimeError):
        call(load(op, consts, fields=OPT_IN), layer2, kv2, width)


def test_a_declared_absent_role_is_absent():
    """``None`` declares that the handle has no such role: a verify handle declaring q_per_req None runs as decode
    (as a handle without the attribute did)."""
    op, make, call = CASES["decode_attention/paged_fold"]
    consts, width, _fb, (layer2, kv2, fields) = make()
    known = ptrs(layer2, kv2)
    kv2.mk_fields = fields
    with no_capture():
        a = sig(call(load(op, consts), layer2, kv2, width), known)
        kv2.mk_fields = dict(fields, q_per_req=None, verify_seq_lens=None)
        b = sig(call(load(op, consts), layer2, kv2, width), known)
    assert a == b


def test_the_workspace_file_is_read_from_kernel_src(tmp_path):
    """The launcher finds ``mk_fields.json`` next to it in kernel_src (its K2 locator dir)."""
    ks = tmp_path / "kernel_src"
    (ks / "mk_runtime").mkdir(parents=True)
    (ks / "mk_runtime" / "__init__.py").write_text("")
    src = os.path.join(TEMPLATES, "rope_kv", "mk_stage.py")
    (ks / "mk_stage_rope.py").write_text(open(src).read())
    op, make, call = CASES["rope_kv/paged_scaled"]
    consts, width, (layer, kv), _rn = make()
    known = ptrs(layer, kv)
    with no_capture():
        with pytest.raises(RuntimeError, match="does not declare role"):
            call(load(op, consts, str(ks / "mk_stage_rope.py"), fields=None), layer, kv, width)
        (ks / "mk_fields.json").write_text(json.dumps(OPT_IN))
        mod = load(op, consts, str(ks / "mk_stage_rope.py"))
        mod._FIELDS.clear()                    # read the file (load() preset it)
        got = sig(call(mod, layer, kv, width), known)
    assert got == run_case("rope_kv/paged_scaled")[0]


@pytest.mark.parametrize("op", ROLE_LAUNCHERS)
def test_legacy_table_is_the_launcher_roles(op):
    """legacy_fields.json: one entry per op, its roles = the launcher's ROLES, names non-empty paths."""
    roles = _roles(op)
    assert roles and LEGACY["ops"][op] and set(LEGACY["ops"][op]) == set(roles)
    assert all(isinstance(v, list) and v and all(isinstance(x, str) and x for x in v) for v in LEGACY["ops"][op].values())
    for name, (o, make, _call) in CASES.items():
        if o == op:
            assert set(make()[3][2]) <= set(roles), name
    assert set(LEGACY["ops"]) == set(ROLE_LAUNCHERS)


def _roles(op):
    tree = ast.parse(open(os.path.join(TEMPLATES, op, "mk_stage.py")).read())
    for n in tree.body:
        if isinstance(n, ast.Assign) and [x.id for x in n.targets if isinstance(x, ast.Name)] == ["ROLES"]:
            return ast.literal_eval(n.value)
    return None


def _probe_problems(path):
    """String-literal attribute probes: getattr / hasattr with a literal name on anything but the stage module /
    torch, and ``kv.<attr>`` reads, except the neutral ``mk_fields``; a FALLBACK_FIELDS table."""
    out = []
    for n in ast.walk(ast.parse(open(path).read())):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("getattr", "hasattr") \
                and len(n.args) >= 2 and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str):
            recv = n.args[0].id if isinstance(n.args[0], ast.Name) else None
            if recv not in ("torch", "_stage_module") and n.args[1].value != "mk_fields":
                out.append(f"{n.lineno}: {n.func.id}({recv}, {n.args[1].value!r})")
        elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in ("kv", "md") \
                and n.attr != "mk_fields":
            out.append(f"{n.lineno}: {n.value.id}.{n.attr}")
        elif isinstance(n, ast.Name) and n.id == "FALLBACK_FIELDS":
            out.append(f"{n.lineno}: FALLBACK_FIELDS")
    return out


@pytest.mark.parametrize("op", sorted(d for d in os.listdir(TEMPLATES)
                                      if os.path.isfile(os.path.join(TEMPLATES, d, "mk_stage.py"))))
def test_no_framework_attribute_probe_in_a_launcher(op):
    assert _probe_problems(os.path.join(TEMPLATES, op, "mk_stage.py")) == []
