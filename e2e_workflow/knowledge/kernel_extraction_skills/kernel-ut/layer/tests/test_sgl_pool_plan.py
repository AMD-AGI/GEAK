"""MKFIX7: the SGLang harness KV pool request (sgl_fix r1 GLM-I6 / GLM-I8, ``cases_sglang_r1.pool_plan``) covers what
the task's own plan (cases.json) runs -- every case's eager-judged steps (``eager_per_sig``), the sequence leg's runs,
the fresh / KV-write sequences, the probe leg, page rounding -- and refuses (FixError) a plan it cannot read.

The T07V numbers are mkrejudge4's real attempt ($S/runs/ctx/T07V, option-1 layout N-4Q, eager_per_sig 4): its refs
leg died with 'the KV pool has no 1088 free tokens' because the request was sized for eager_per_sig 2 (the r1
constant): request 449426 = 383890 (pool_need at eager 2) + POOL_MARGIN 65536, SGLang page floor 449408 (the
capture's facts/sglang_capture.json k_buffer_shape[0] 449472 = 449408 + its padding page).

``replay`` below is an allocation model of one harness process, written from the harness code (cases_sglang /
cases_sglang_mt / cases_sglang_topk, rank_exec._correct_body, probe_seq): it is the oracle the plan is checked
against, so it is kept literal (one allocation per row per call, paged rounding, nothing freed).
"""
import importlib.util
import json
import os

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOKS = os.path.join(LAYER, "examples", "sglang", "hooks")
REPO = os.path.abspath(os.path.join(LAYER, "..", "..", "..", "..", ".."))
LA_CONSTANTS = os.path.join(REPO, "kernel_workflow", "layer_author", "judge", "CONSTANTS.json")

PAGE = 64                 # SGLang's DSA allocator page and the index-K page (GLM-5.3 on ca4bedfffa)
PINNED_T07V = 447867      # cases_sglang_mt.LayerEnv._tokens_needed(T07V meta): the pinned request (floor)
OLD_REQUEST_T07V = 449426 # what the failing T07V run requested (eager_per_sig 2 plan + POOL_MARGIN)
FRESH_STEPS = 66          # cases_sglang.DecoderCases.FRESH_STEPS
GLM53_CFG = {"index_topk": 2048, "indexer_types": ["full", "full", "full", "shared"]}


def _r1():
    spec = importlib.util.spec_from_file_location("_mk_test_r1_pool", os.path.join(HOOKS, "cases_sglang_r1.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R = _r1()


def _case(sig, regime, R_, Q, ctx_list, steps, seed):
    c = {"sig": sig, "regime": regime, "width": R_ * Q, "steps": steps, "seeds": [seed],
         "roles": ["timing", "correctness"]}
    if regime != "decode" or len(set(ctx_list)) > 1:
        c.update(num_reqs=R_, q_per_req=Q, ctx_list=list(ctx_list))
    else:
        c["ctx"] = ctx_list[0]
    return c


def t07v_cases():
    """T07V layer_cases of mkrejudge4's N-4Q plan (runs/ctx/T07V/.../cases.json, 2026-12-24 22:09)."""
    d, v = "decode", "target_verify"
    return [_case("w1_ctx1024", d, 1, 1, [1024], 7, 0), _case("w1_ctx8188", d, 1, 1, [8188], 4, 1),
            _case("w4_ctx1024", d, 4, 1, [1024] * 4, 7, 2), _case("w4_ctx8188", d, 4, 1, [8188] * 4, 4, 3),
            _case("w4_ctx8185_mix", d, 4, 1, [1024, 2048, 4096, 8185], 7, 4),
            _case("tv_r1q6_ctx1024", v, 1, 6, [1024], 7, 5), _case("tv_r1q6_ctx8168", v, 1, 6, [8168], 4, 6),
            _case("tv_r4q6_ctx1024", v, 4, 6, [1024] * 4, 7, 7), _case("tv_r4q6_ctx8168", v, 4, 6, [8168] * 4, 4, 8),
            _case("tv_r4q6_ctx8150_mix", v, 4, 6, [1024, 2048, 4096, 8150], 7, 9)]


def t07m_cases():
    """T07M (decode-only target layer, same deployment) under the same N-4Q layout (CTX1_RUNBOOK §2 + mkrejudge4's
    N-4Q change): decode 1024 / 8188, mix [1024, 2048, 4096, 8185], eager_per_sig 4."""
    d = "decode"
    return [_case("w1_ctx1024", d, 1, 1, [1024], 7, 0), _case("w1_ctx8188", d, 1, 1, [8188], 4, 1),
            _case("w4_ctx1024", d, 4, 1, [1024] * 4, 7, 2), _case("w4_ctx8188", d, 4, 1, [8188] * 4, 4, 3),
            _case("w4_ctx8185_mix", d, 4, 1, [1024, 2048, 4096, 8185], 7, 4)]


def write_task(tmp_path, cases, *, eager=4, sequence=None, spec_eager=None):
    task = tmp_path / "task"
    task.mkdir()
    man = {"schema": "mk.ut_manifest/1", "layer_cases": cases}
    if eager is not None:
        man["eager_per_sig"] = eager
    man["sequence"] = {"steps": 5, "min_steps": 4, "from": cases[0]["sig"]} if sequence is None else sequence
    if man["sequence"] == "absent":
        del man["sequence"]
    (task / "cases.json").write_text(json.dumps(man))
    se = eager if spec_eager is None else spec_eager
    spec = {"target": "x:Y", "prefix": "model.layers.2", "contexts": [1024, 8188], "widths": [1, 4], "eager_per_sig": se}
    if se == "omit":                       # SPEC without the count: the harness runs the DecoderCases default
        del spec["eager_per_sig"]
    (task / "layer_hooks.py").write_text("SPEC = " + json.dumps(spec) + "\n")
    return str(task)


# ---------------------------------------------------------------------------------------------------------------
# the allocation model (oracle)
# ---------------------------------------------------------------------------------------------------------------

class Short(Exception):
    def __init__(self, want, used, where):
        super().__init__(f"the KV pool has no {want} free tokens (used {used}) at {where}")
        self.want, self.used, self.where = want, used, where


class Pool:
    def __init__(self, capacity, page=PAGE):
        self.cap, self.page, self.used = int(capacity), int(page), 0

    def alloc(self, n, where):
        want = -(-int(n) // self.page) * self.page
        if self.used + want > self.cap:
            raise Short(want, self.used, where)
        self.used += want


def _shape(c):
    q = int(c.get("q_per_req") or 1)
    cl = [int(x) for x in c["ctx_list"]] if c.get("ctx_list") else [int(c["ctx"])] * (int(c["width"]) // q)
    return str(c["regime"]), q, cl, int(c["steps"])


def replay(cases, pool, *, eager, seq_steps=5, min_steps=4, topk=2048, fresh=FRESH_STEPS, legs=("ut",),
           probe_steps=4):
    """Allocate what one harness process allocates (memoized step KV once per step, every sequence anew)."""
    sh = [(c["sig"],) + _shape(c) for c in cases]
    # eager_cases: idxs[:eager_per_sig] per case, manifest order; a step's rows at ctx_r + (t + 1) * Q
    for sig, ph, q, cl, n in sh:
        for t in range(min(eager, n)):
            for x in cl:
                pool.alloc(x + (t + 1) * q, f"eager {sig} step {t}")
    groups = [[s for s in sh if s[1] == ph] for ph in ("decode", "target_verify")]
    groups = [g for g in groups if g]
    if "ut" in legs:
        for g in groups:                                      # MTCasesMixin.sequence_cases: the main run per phase
            first = next(s for s in g if s[4] >= min_steps)
            k = min(seq_steps, first[4])
            for x in first[3]:
                pool.alloc(x + k * first[2], f"sequence {first[0]}")
        for g in groups:                                      # DSA: per T at its largest min-context above top-k
            above = [s for s in g if min(s[3]) > topk]
            for T in sorted({s[2] * len(s[3]) for s in above}):
                best = max((s for s in above if s[2] * len(s[3]) == T), key=lambda s: min(s[3]))
                k = min(seq_steps, best[4])
                for x in best[3]:
                    pool.alloc(x + k * best[2], f"dsa run {best[0]}")
        for _ in ("sequence", "kv_write"):                    # fresh_sequence twice (sequence leg + kv_write_cases)
            if sh[0][1] == "decode":
                for t in range(1, fresh + 1):
                    for _x in sh[0][3]:
                        pool.alloc(t, f"fresh decode {t}")
            ver = [s for s in sh if s[1] == "target_verify"]
            if ver:
                for t in range(1, fresh + 1):
                    for _x in ver[0][3]:
                        pool.alloc(t + ver[0][2], f"fresh verify {t}")
    if "probe" in legs:                                       # probe_seq: cached run + fresh run per phase (mix first)
        for g in groups:
            src = next((s for s in g if len(set(s[3])) > 1), g[0])
            for x in src[3]:
                pool.alloc(x + src[2] + (probe_steps - 1) * src[2], f"probe cached {src[0]}")
            for x in src[3]:
                pool.alloc(x + probe_steps * src[2], f"probe fresh {src[0]}")   # offset d <= ctx
    return pool.used


def floor_page(n, page=PAGE):
    return int(n) // page * page


def request(task, pinned):
    """fw_sglang_r1.harness_server_args: max(pinned, pool_plan(page=REQUEST_PAGE).need + POOL_MARGIN)."""
    plan = R.pool_plan(task, 2, GLM53_CFG, None, page=R.REQUEST_PAGE)
    return max(int(pinned), int(plan["need"]) + R.POOL_MARGIN), plan


# ---------------------------------------------------------------------------------------------------------------

def test_t07v_old_request_reproduces_the_1088_shortfall():
    """The failing run: the refs leg's eager cases exhaust a 449408-token pool at a 1088-token allocation
    (tv_r4q6_ctx8150_mix, its second step's first request: seq_len 1036 -> 17 pages)."""
    with pytest.raises(Short) as e:
        replay(t07v_cases(), Pool(floor_page(OLD_REQUEST_T07V)), eager=4)
    assert e.value.want == 1088, str(e.value)
    assert e.value.where == "eager tv_r4q6_ctx8150_mix step 1", str(e.value)


def test_t07v_plan_request_covers_every_leg(tmp_path):
    """The request derived from T07V's own plan (eager_per_sig 4) holds every allocation of the UT correctness /
    controls process and of the probe process, at the request's page floor, and the post-build check's need
    (page 64) is >= both."""
    task = write_task(tmp_path, t07v_cases(), eager=4)
    req, plan = request(task, PINNED_T07V)
    for legs in (("ut",), ("probe",)):
        used = replay(t07v_cases(), Pool(floor_page(req)), eager=4, legs=legs)
        assert plan["need"] >= used, (legs, plan["need"], used)
    need64 = R.pool_plan(task, 2, GLM53_CFG, None, page=PAGE)["need"]
    assert need64 >= replay(t07v_cases(), Pool(10 ** 9), eager=4) and need64 <= req


def test_t07m_plan_request_covers_every_leg(tmp_path):
    task = write_task(tmp_path, t07m_cases(), eager=4)
    req, plan = request(task, 0)
    for legs in (("ut",), ("probe",)):
        used = replay(t07m_cases(), Pool(floor_page(req)), eager=4, legs=legs)
        assert plan["need"] >= used, (legs, plan["need"], used)


@pytest.mark.parametrize("eager", [1, 2, 3, 4, 7])
def test_need_grows_with_the_judged_steps(tmp_path, eager):
    """Every eager_per_sig the plan can carry is covered (no smaller case, no fewer judged steps)."""
    task = write_task(tmp_path, t07v_cases(), eager=eager)
    _, plan = request(task, 0)
    assert plan["need"] >= replay(t07v_cases(), Pool(10 ** 9), eager=max(eager, R.EAGER_PER_SIG))
    assert plan["eager_per_sig"] == max(eager, R.EAGER_PER_SIG)      # never below the DecoderCases default


def test_spec_eager_per_sig_above_the_manifest_is_covered(tmp_path):
    """The harness runs layer_hooks SPEC's eager_per_sig: a manifest that says less never shrinks the pool."""
    task = write_task(tmp_path, t07v_cases(), eager=2, spec_eager=4)
    _, plan = request(task, 0)
    assert plan["eager_per_sig"] == 4
    assert plan["need"] >= replay(t07v_cases(), Pool(10 ** 9), eager=4)


def test_old_eager2_tasks_never_get_less(tmp_path):
    """A task frozen with eager_per_sig 2 (every row before option 1): the request is >= the pinned one and >= the
    r1 request it had (pool_need at the r1 defaults)."""
    cases = [_case("w1_ctx1024", "decode", 1, 1, [1024], 7, 0), _case("w1_ctx8192", "decode", 1, 1, [8192], 7, 1),
             _case("w4_ctx1024", "decode", 4, 1, [1024] * 4, 7, 2), _case("w4_ctx8192", "decode", 4, 1, [8192] * 4, 7, 3),
             _case("w4_ctx8192_mix", "decode", 4, 1, [1024, 2048, 4096, 8192], 7, 4)]
    task = write_task(tmp_path, cases, eager=2)
    req, plan = request(task, 123)
    owner, topk = R.index_k_owner(GLM53_CFG, 2)
    before = R._pool_need_r1(cases, page=R.REQUEST_PAGE + 64, owner=owner, topk=topk)   # r1's own (eager 2)
    assert plan["need"] >= before and req >= 123


@pytest.mark.parametrize("what", ["no_manifest", "no_eager", "bad_eager", "no_sequence", "bad_case", "no_cases"])
def test_plan_it_cannot_read_is_refused(tmp_path, what):
    """Fail closed: no silent default when the plan cannot be derived."""
    cases = t07v_cases()
    if what == "no_manifest":
        task = str(tmp_path)
    elif what == "no_eager":
        task = write_task(tmp_path, cases, eager=None)
    elif what == "bad_eager":
        task = write_task(tmp_path, cases, eager="4")
    elif what == "no_sequence":
        task = write_task(tmp_path, cases, sequence="absent")
    elif what == "bad_case":
        task = write_task(tmp_path, [dict(cases[0], steps=0)] + cases[1:])
    else:
        task = write_task(tmp_path, cases)
        man = json.loads(open(os.path.join(task, "cases.json")).read())
        man["layer_cases"] = []
        open(os.path.join(task, "cases.json"), "w").write(json.dumps(man))
    with pytest.raises(R.FixError):
        R.pool_plan(task, 2, GLM53_CFG, None, page=PAGE)


def test_unknown_layer_index_is_refused(tmp_path):
    task = write_task(tmp_path, t07v_cases())
    with pytest.raises(R.FixError):
        R.pool_plan(task, None, GLM53_CFG, None, page=PAGE)


def test_probe_steps_is_the_la_judges():
    """The probe leg's step count is the LA judge's PROBE_STEPS (kernel_workflow/layer_author/judge/CONSTANTS.json)."""
    if not os.path.isfile(LA_CONSTANTS):
        pytest.skip("layer_author CONSTANTS.json not in this tree")
    with open(LA_CONSTANTS) as fh:
        assert R.PROBE_STEPS == json.load(fh)["PROBE_STEPS"]


def test_multiline_spec_is_read(tmp_path):
    """A SPEC dict over several lines (T05's layer_hooks.py) is read from the module's AST; a non-literal count is
    refused."""
    task = write_task(tmp_path, t07v_cases(), eager=2)
    with open(os.path.join(task, "layer_hooks.py"), "w") as fh:
        fh.write('X = 1\nSPEC = {"target": "x:Y",\n        "contexts": [1024, 8188],\n        "eager_per_sig": 5}\n')
    assert R.pool_plan(task, 2, GLM53_CFG, None, page=PAGE)["eager_per_sig"] == 5
    with open(os.path.join(task, "layer_hooks.py"), "w") as fh:
        fh.write('N = 4\nSPEC = {"target": "x:Y", "eager_per_sig": N}\n')
    with pytest.raises(R.FixError):
        R.pool_plan(task, 2, GLM53_CFG, None, page=PAGE)


# ---------------------------------------------------------------------------------------------------------------
# MKFIX7 review m10: every count = max(cases.json, SPEC, the DecoderCases default the harness runs); SPEC strict
# ---------------------------------------------------------------------------------------------------------------

def _kw_defaults(path, cls, fn="__init__"):
    import ast
    tree = ast.parse(open(path).read())
    c = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    f = next((n for n in c.body if isinstance(n, ast.FunctionDef) and n.name == fn), None)
    out = {}
    if f is not None:
        a = f.args
        names = [x.arg for x in a.args][-len(a.defaults):] if a.defaults else []
        out = {n: ast.literal_eval(d) for n, d in zip(names, a.defaults)}
        out.update({x.arg: ast.literal_eval(d) for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None})
    attrs = {}
    for n in c.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            try:
                attrs[n.targets[0].id] = ast.literal_eval(n.value)
            except ValueError:
                pass
    return out, attrs


def test_harness_defaults_are_read_from_the_code():
    """r1's EAGER_PER_SIG / SEQ_STEPS / MIN_SEQ_STEPS = cases_vllm.DecoderCases.__init__'s defaults, FRESH_STEPS =
    cases_sglang.DecoderCases.FRESH_STEPS (what a SPEC that omits them runs); no SGLang harness class re-defines them."""
    import ast
    shared = os.path.join(LAYER, "examples", "shared", "hooks", "cases_vllm.py")
    kw, _ = _kw_defaults(shared, "DecoderCases")
    assert (R.EAGER_PER_SIG, R.SEQ_STEPS, R.MIN_SEQ_STEPS) == (kw["eager_per_sig"], kw["seq_steps"],
                                                                kw["min_seq_steps"])
    assert kw["fresh_steps"] is None                     # None -> the SGLang subclass's FRESH_STEPS
    _, attrs = _kw_defaults(os.path.join(HOOKS, "cases_sglang.py"), "DecoderCases", fn=None)
    assert R.FRESH_STEPS == attrs["FRESH_STEPS"] == FRESH_STEPS
    for f in sorted(os.listdir(HOOKS)):
        if not f.endswith(".py") or f == "cases_sglang_r1.py":
            continue
        for n in ast.walk(ast.parse(open(os.path.join(HOOKS, f)).read())):
            if isinstance(n, ast.ClassDef) and not (f == "cases_sglang.py" and n.name == "DecoderCases"):
                assert not any(isinstance(b, ast.Assign) and any(getattr(t, "id", "") == "FRESH_STEPS"
                                                                 for t in b.targets) for b in n.body), (f, n.name)
            if isinstance(n, ast.FunctionDef) and n.name == "__init__":
                assert not {"eager_per_sig", "seq_steps", "min_seq_steps", "fresh_steps"} & \
                    {x.arg for x in n.args.args + n.args.kwonlyargs}, (f, n.lineno)


@pytest.mark.parametrize("what", ["eager", "seq", "min"])
def test_counts_below_the_harness_defaults_are_raised(tmp_path, what):
    """cases.json below the DecoderCases defaults and a SPEC that omits the count (the harness runs the default):
    the plan uses the default, never the smaller number."""
    eager = 1 if what == "eager" else 2
    seq = {"steps": 3 if what == "seq" else 5, "min_steps": 2 if what == "min" else 4, "from": "w1_ctx1024"}
    task = write_task(tmp_path, t07v_cases(), eager=eager, sequence=seq, spec_eager="omit")
    plan = R.pool_plan(task, 2, GLM53_CFG, None, page=PAGE)
    assert (plan["eager_per_sig"], plan["seq_steps"], plan["min_seq_steps"], plan["fresh_steps"]) == \
        (R.EAGER_PER_SIG, R.SEQ_STEPS, R.MIN_SEQ_STEPS, R.FRESH_STEPS)
    assert plan["need"] >= replay(t07v_cases(), Pool(10 ** 9), eager=R.EAGER_PER_SIG, seq_steps=R.SEQ_STEPS,
                                  min_steps=R.MIN_SEQ_STEPS)


def test_every_count_is_the_max_of_its_three_sources(tmp_path):
    """SPEC above the manifest and the defaults wins for each count (seq_steps / min_seq_steps / fresh_steps too)."""
    task = write_task(tmp_path, t07v_cases(), eager=3)
    with open(os.path.join(task, "layer_hooks.py"), "w") as fh:
        fh.write('SPEC = {"target": "x:Y", "eager_per_sig": 2, "seq_steps": 7, "min_seq_steps": 6, '
                 '"fresh_steps": 80}\n')
    plan = R.pool_plan(task, 2, GLM53_CFG, None, page=PAGE)
    assert (plan["eager_per_sig"], plan["seq_steps"], plan["min_seq_steps"], plan["fresh_steps"]) == (3, 7, 6, 80)
    assert plan["need"] >= replay(t07v_cases(), Pool(10 ** 9), eager=3, seq_steps=7, min_steps=6, fresh=80)


BAD_SPECS = {
    "dict_call": 'SPEC = dict(target="x:Y", eager_per_sig=6)\n',
    "update": 'SPEC = {"target": "x:Y"}\nSPEC.update(eager_per_sig=6)\n',
    "setitem": 'SPEC = {"target": "x:Y"}\nSPEC["eager_per_sig"] = 6\n',
    "setitem_in_def": 'SPEC = {"target": "x:Y"}\ndef f():\n    SPEC["eager_per_sig"] = 6\nf()\n',
    "augassign_item": 'SPEC = {"target": "x:Y", "eager_per_sig": 2}\nSPEC["eager_per_sig"] += 4\n',
    "ior": 'SPEC = {"target": "x:Y"}\nSPEC |= {"eager_per_sig": 6}\n',
    "setdefault": 'SPEC = {"target": "x:Y"}\nSPEC.setdefault("eager_per_sig", 6)\n',
    "delitem": 'SPEC = {"target": "x:Y", "eager_per_sig": 6}\ndel SPEC["eager_per_sig"]\n',
    "reassigned": 'SPEC = {"target": "x:Y"}\nSPEC = {"target": "x:Y", "eager_per_sig": 6}\n',
    "global_rebind": 'SPEC = {"target": "x:Y"}\ndef f():\n    global SPEC\n    SPEC = {}\n',
    "alias": 'SPEC = {"target": "x:Y"}\nS = SPEC\nS["eager_per_sig"] = 6\n',
    "passed_out": 'SPEC = {"target": "x:Y"}\ntweak(SPEC)\n',
    "splat_key": 'B = {"eager_per_sig": 6}\nSPEC = {"target": "x:Y", **B}\n',
    "computed_key": 'K = "eager_per_sig"\nSPEC = {"target": "x:Y", K: 6}\n',
    "annassign_update": 'SPEC: dict = {"target": "x:Y"}\nSPEC.update(eager_per_sig=6)\n',
    "tuple_target": 'SPEC, X = {"target": "x:Y"}, 1\n',
    "str_count": 'SPEC = {"target": "x:Y", "eager_per_sig": "4"}\n',
    "zero_count": 'SPEC = {"target": "x:Y", "seq_steps": 0}\n',
    "bool_count": 'SPEC = {"target": "x:Y", "eager_per_sig": True}\n',
    "neg_fresh": 'SPEC = {"target": "x:Y", "fresh_steps": -1}\n',
    "name_count": 'N = 4\nSPEC = {"target": "x:Y", "min_seq_steps": N}\n',
}


@pytest.mark.parametrize("what", sorted(BAD_SPECS))
def test_spec_not_a_literal_dict_or_mutated_is_refused(tmp_path, what):
    """A SPEC the AST cannot pin (not one literal dict, mutated / rebound / escaping later, a bad count) is refused:
    the pool is never sized from a SPEC the harness may not run."""
    task = write_task(tmp_path, t07v_cases(), eager=4)
    with open(os.path.join(task, "layer_hooks.py"), "w") as fh:
        fh.write(BAD_SPECS[what])
    with pytest.raises(R.FixError):
        R.pool_plan(task, 2, GLM53_CFG, None, page=PAGE)


def test_spec_reads_the_harness_makes_are_accepted(tmp_path):
    """The uses the shims make (``DecoderCases(_D, **SPEC)``, ``SPEC["target"]``, ``SPEC.get``) and fresh_steps
    None / 0 (the harness default / no fresh run) are read, not refused."""
    task = write_task(tmp_path, t07v_cases(), eager=4)
    for fresh in ("None", "0"):
        with open(os.path.join(task, "layer_hooks.py"), "w") as fh:
            fh.write('import cv\nSPEC = {"target": "x:Y", "fresh_steps": %s}  # SPEC\n'
                     '_C = cv.DecoderCases(_D, **SPEC)\nT = SPEC["target"]\nP = SPEC.get("prefix")\n'
                     'def f():\n    return pl.native_class(SPEC["target"])\n' % fresh)
        assert R.pool_plan(task, 2, GLM53_CFG, None, page=PAGE)["fresh_steps"] == R.FRESH_STEPS


def test_in_tree_shims_spec_is_readable():
    """Every in-tree family shim's layer_hooks.py passes the SPEC check (what vendored tasks start from)."""
    ex = os.path.join(LAYER, "examples")
    seen = 0
    for fam in sorted(os.listdir(ex)):
        d = os.path.join(ex, fam)
        for sub in (sorted(os.listdir(d)) if os.path.isdir(d) else []):
            if os.path.isfile(os.path.join(d, sub, "layer_hooks.py")):
                R._spec_of(os.path.join(d, sub))
                seen += 1
    assert seen
