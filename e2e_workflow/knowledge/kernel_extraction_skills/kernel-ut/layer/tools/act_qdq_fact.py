#!/usr/bin/env python3
# new: MKUT8 OPEN item 6 (T03 / T19n recorded it by hand); no OLD counterpart (OLD had no act_qdq_inside_layer fact)
"""act_qdq_fact -- UNPINNED method helper: record ``facts/layer.json.act_qdq_inside_layer`` (layer-ut.md §9, U27)
with its evidence, derived from the rebuilt layer's tensor formats and the checkpoint's quantization config.

  python3 -B layer/tools/act_qdq_fact.py --task T [--print]
  python3 -B layer/tools/act_qdq_fact.py --task T --value true|false --evidence "..."     # your own reading

Rule (derive; CPU, no framework import): the rebuilt layer L's weights (``layer_weights/rank0.json``, else
``facts/loaded_formats.rank0.json``, the index the capture wrote) and the model config's ``quantization_config``:

* no weight is held in a quantised dtype (fp8 / fp4 / int8 / uint8-packed codes next to a ``*scale*`` tensor) ->
  ``false``: the layer's GEMMs run on float weights (unquantised, or dequantised once at load, e.g. MKUT8 T19n MXFP8
  emulation on gfx942);
* quantised weights AND the config quantises activations (``activation_scheme`` dynamic / static, or a Quark
  ``input_tensors`` block) -> ``true``: the native kernels quantise the activation inside the layer (fp8 block-scaled
  GEMMs, micro-scaled MoE: MKUT8 T03 DeepSeek-V4, T07 GLM-5.3);
* quantised weights and no activation scheme in the config (weight-only formats: AWQ / GPTQ / w4a16, or a config
  this rule does not know) -> refused: read the served kernels and record it with ``--value`` / ``--evidence``.

The judge does not read this fact; it is the record §9 asks for (controls / compare form sized for a discontinuous
activation quantiser). An existing value is replaced only with ``--force``. ``--print`` writes nothing.
"""
import argparse
import json
import os
import sys

sys.dont_write_bytecode = True
QDTYPES = ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz", "float4_e2m1fn_x2", "int8", "uint8",
           "int4", "uint4")
WEIGHT_ONLY = ("awq", "gptq", "awq_marlin", "gptq_marlin", "bitsandbytes", "hqq", "marlin")


def _json(p, d=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return d


def loaded_formats(task):
    for rel in (("layer_weights", "rank0.json"), ("facts", "loaded_formats.rank0.json")):
        p = os.path.join(task, *rel)
        d = _json(p)
        if isinstance(d, dict) and d.get("params") is not None:
            return d, os.path.join(*rel)
    return None, None


def quantised_weights(loaded):
    """[(name, dtype)] of the layer's parameters held in a quantised dtype with a scale beside them (a ``*scale*``
    tensor of the same module): the codes a GEMM consumes. Scales, int tables (router id tables) and float tensors
    are not weights here."""
    params = dict(loaded.get("params") or {})
    params.update({k: v for k, v in (loaded.get("deep") or {}).items() if "|" not in k})
    out = []
    for name, ent in sorted(params.items()):
        dt = str(ent[1]).replace("torch.", "") if isinstance(ent, (list, tuple)) and len(ent) > 1 else ""
        if dt not in QDTYPES or "scale" in name.rsplit(".", 1)[-1]:
            continue
        mod = name.rsplit(".", 1)[0]
        base = name.rsplit(".", 1)[-1].replace("_weight", "").replace("weight", "")
        if any(k != name and k.rsplit(".", 1)[0] == mod and "scale" in k.rsplit(".", 1)[-1]
               and (not base or base in k.rsplit(".", 1)[-1]) for k in params):
            out.append((name, dt))
    return out


def quant_config(model):
    cfg = _json(os.path.join(model, "config.json"), {}) or {}
    q = cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config")
    return q if isinstance(q, dict) else None


def activation_scheme(q):
    """The config's activation quantisation: ``"dynamic"`` / ``"static"`` / ``"none"`` (declared weight-only) /
    None (unknown)."""
    if not q:
        return None
    if str(q.get("quant_method") or "").lower() in WEIGHT_ONLY:
        return "none"
    a = q.get("activation_scheme")
    if a in ("dynamic", "static"):
        return a
    g = q.get("global_quant_config") if isinstance(q.get("global_quant_config"), dict) else q
    it = g.get("input_tensors") if isinstance(g, dict) else None
    if isinstance(it, dict):
        return "dynamic" if it.get("is_dynamic") else "static"
    if isinstance(g, dict) and "input_tensors" in g and it is None:
        return "none"
    return None


def derive(task):
    """``(record, None)`` or ``(None, why)``: the ``act_qdq_inside_layer`` record of the rule above."""
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    loaded, src = loaded_formats(task)
    if loaded is None:
        return None, "no layer_weights/rank0.json / facts/loaded_formats.rank0.json (run the capture first)"
    qw = quantised_weights(loaded)
    q = quant_config(meta.get("model_path") or "")
    scheme = activation_scheme(q)
    qd = {k: q.get(k) for k in ("quant_method", "activation_scheme", "fmt", "weight_block_size") if k in q} if q else None
    if not qw:
        return {"value": False, "evidence": f"no weight of the rebuilt layer is held in a quantised dtype ({src}): the "
                                            "layer's GEMMs run on float weights (unquantised or dequantised at load)",
                "quant_config": qd, "source": "layer/tools/act_qdq_fact.py (derived)"}, None
    names = [f"{n} {d}" for n, d in qw]
    if scheme in ("dynamic", "static"):
        return {"value": True, "evidence": f"{len(qw)} quantised weights in the rebuilt layer ({src}: "
                                           f"{', '.join(names[:6])}{' ...' if len(names) > 6 else ''}) and the config "
                                           f"quantises activations ({scheme}): the native kernels quantise the "
                                           "activation inside the layer",
                "quantised_weights": names, "quant_config": qd,
                "source": "layer/tools/act_qdq_fact.py (derived)"}, None
    return None, (f"{len(qw)} quantised weights ({', '.join(names[:4])}) but the config's activation scheme is "
                  f"{scheme!r} (weight-only or unknown): read the served kernels and pass --value / --evidence")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--value", choices=("true", "false"))
    ap.add_argument("--evidence")
    ap.add_argument("--force", action="store_true", help="replace an existing act_qdq_inside_layer")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    task = os.path.abspath(a.task)
    if a.value is not None:
        if not a.evidence:
            print("ACT_QDQ_FACT: REFUSED --value needs --evidence (what in the served kernels shows it)")
            return 2
        rec = {"value": a.value == "true", "evidence": a.evidence, "source": "agent (act_qdq_fact.py --value)"}
    else:
        rec, why = derive(task)
        if rec is None:
            print(f"ACT_QDQ_FACT: REFUSED {why}")
            return 2
    p = os.path.join(task, "facts", "layer.json")
    lay = _json(p)
    if not isinstance(lay, dict):
        print("ACT_QDQ_FACT: REFUSED facts/layer.json missing (the capture writes it)")
        return 2
    if "act_qdq_inside_layer" in lay and not a.force and lay["act_qdq_inside_layer"] != rec:
        print(f"ACT_QDQ_FACT: REFUSED facts/layer.json already records {json.dumps(lay['act_qdq_inside_layer'])[:300]}"
              " (--force to replace)")
        return 2
    if not a.print:
        lay["act_qdq_inside_layer"] = rec
        with open(p + ".tmp", "w") as fh:
            json.dump(lay, fh, indent=1)
        os.replace(p + ".tmp", p)
    print("ACT_QDQ_FACT: " + json.dumps(rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
