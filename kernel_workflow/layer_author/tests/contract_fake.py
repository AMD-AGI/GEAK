"""CPU fake frozen task + contract for the Module B contract-judge tests (dump-mode capture, tp 1, tiny tensors)."""
import json
import os
import textwrap

import torch

REF = '''
import torch
import ref_stage_lib as L          # the method library (layer-contract/tools), as an architect's references do

EPS = {eps!r}


def _ref(S, i):
    return S.step(0, i)["out"].double() * (1 + EPS)


def run(S, i):
    yield (0, "y", _ref(S, i), S.step(0, i)["out"])


CHECKS = {{"c1": {{"stages": ["s1"], "run": run}}}}


def LAYER(S, i):
{layer_body}


STAGE_IO = {{"s1": {{"inputs": lambda S, i, r: {{"x": S.step(r, i)["args"][0]}},
                    "ref": lambda S, i, X, r: (X[r]["x"].double() * 2,),
                    "native": lambda *a, **k: None}}}}
'''
LAYER_OK = '    yield (0, "out", _ref(S, i), S.step(0, i)["out"])'
LAYER_READS_BOUNDARY = ('    h = S.boundary(0, i, "mlp")["out"]\n'
                        '    yield (0, "out", (h.double() * 2) * (1 + EPS), S.step(0, i)["out"])')


def make_task(root, *, steps=4, controls=None, tol=0.02, compare=None, judge_options=None):
    task = os.path.join(root, "task")
    os.makedirs(os.path.join(task, "reference_io"))
    g = torch.Generator().manual_seed(0)
    st = []
    for i in range(steps):
        x = torch.randn(4, 8, generator=g)
        h = x.clone()
        st.append({"args": [x], "kwargs": {}, "out": x * 2, "extra": {},
                   "boundaries": {"mlp": [{"args": [x], "kwargs": {}, "out": h}]}})
    torch.save({"steps": st, "layer": "fake", "layer_index": 0}, os.path.join(task, "reference_io", "rank0.pt"))
    ctl = controls if controls is not None else {
        "ctl_a": {"checks": ["eager"], "bug": "scale", "min_failing_err": 0.3,
                  "case_errors": {"eager": {"c0": 0.5, "seq[1]:fresh1": 0.3}}}}
    for n in ctl:
        os.makedirs(os.path.join(task, "controls", n))
    meta = {"tp": 1, "ut_mode": "dump", "tol": tol, "widths": [1],
            "numerics": {"baseline_noise": {"max_rel_err": 0.0}, "negative_controls": ctl}}
    if compare:
        meta["compare"] = compare
    if judge_options:
        meta["judge_options"] = judge_options
    with open(os.path.join(task, "meta.json"), "w") as fh:
        json.dump(meta, fh)
    return task


def make_contract(root, *, eps=1e-4, layer_derived=0.01, stage_tol=0.01, layer=LAYER_OK, derivation=None,
                  stage_derivation=None):
    c = os.path.join(root, "contract")
    os.makedirs(c, exist_ok=True)
    with open(os.path.join(c, "ref_stages.py"), "w") as fh:
        fh.write(REF.format(eps=eps, layer_body=layer))
    num = {"layer_derived": layer_derived}
    if derivation is not None:
        num["layer_derivation"] = derivation
    sn = {"tol": stage_tol}
    if stage_derivation is not None:
        sn["derivation"] = stage_derivation
    doc = {"widths": [1], "stages": [{"id": "s1", "inputs": [{"name": "x"}], "outputs": [{"name": "y"}],
                                      "numerics": sn}], "numerics": num}
    with open(os.path.join(c, "stages.json"), "w") as fh:
        json.dump(doc, fh)
    with open(os.path.join(c, "refusals.json"), "w") as fh:
        json.dump({"schema": "mk_refusals/1", "refusals": []}, fh)
    with open(os.path.join(c, "native_sources.json"), "w") as fh:
        json.dump({"s1": [{"file": os.path.join(c, "ref_stages.py"), "symbol": "run", "what": "the fake stage"}]}, fh)
    return c


def make_fake_kut(root, report):
    """A KUT stand-in whose `layer/mkut.py margin` records the meta it was run on and writes ``report``."""
    kut = os.path.join(root, "kut")
    os.makedirs(os.path.join(kut, "layer"))
    with open(os.path.join(kut, "layer", "mkut.py"), "w") as fh:
        fh.write(textwrap.dedent(f'''
            import json, os, sys
            a = sys.argv[1:]
            task, out = a[a.index("--task") + 1], a[a.index("--out") + 1]
            rep = json.loads({json.dumps(json.dumps(report))})
            rep["seen_meta"] = json.load(open(os.path.join(task, "meta.json")))
            rep["seen_task"] = task
            open(os.path.join(task, "leg_scratch.txt"), "w").write("legs write into the copy")
            json.dump(rep, open(out, "w"))
            print("MKUT_MARGIN: " + json.dumps({{"ok": rep.get("ok")}}))
            sys.exit(3 if rep.get("no_verdict") else 0)
        '''))
    return kut


def tree_state(root):
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                out[os.path.relpath(p, root)] = fh.read()
    return out
