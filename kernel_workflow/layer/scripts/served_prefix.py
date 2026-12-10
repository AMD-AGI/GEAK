#!/usr/bin/env python3
"""The served module prefix of a decoder layer (``freeze_spec.prefix``), inferred from the checkpoint.

The layer task rebuilds layer ``L`` outside the model, so it has to give the layer the ``prefix`` the served model
gave it: vLLM's quantization config matches its ignore lists (``modules_to_not_convert`` / ``ignored_layers``,
renamed by the architecture's ``hf_to_vllm_mapper``) against the module's full name. Under another prefix a module
the server keeps in bf16 is built quantized and the capture fails with ``layer weights do not match: missing=[...
weight_scale_inv]`` (GLM-5.3-Flash: checkpoint ``model.language_model.layers.4``, served
``language_model.model.layers.4``).

``infer(model_dir, index, framework)``:

- the checkpoint's weight names (``model.safetensors.index.json``, else the safetensors headers), the decoder-layer
  names of layer ``index`` (``<...>layers.<index>.<...>``; MTP and encoder towers are skipped);
- vLLM: each of those names through the architecture class's ``hf_to_vllm_mapper`` (config.json
  ``architectures`` -> vLLM's model registry; the WeightsMapper rules: regex, substr, prefix, suffix), i.e. the
  module name vLLM loads the tensor into. ``packed_modules_mapping`` / stacked params only rename the leaf (``q_proj``
  -> ``qkv_proj``): the part up to ``layers.<index>`` is the prefix. An architecture without a mapper loads the
  checkpoint names as they are. Without an importable architecture class only the plain ``model.layers.<index>``
  is taken (no wrapper to rename);
- SGLang: no generic mapper; its models build their decoder layers under ``model.layers.<i>`` and rename the
  checkpoint names in ``load_weights``. The default ``model.layers.<index>`` is kept (``prefix_source:
  sglang_default``); a wrapped checkpoint name (``model.language_model.layers.<index>``) is named in the evidence
  as unverified.

Anything else (no layer names, several candidate prefixes, a mapper that drops / moves the layer) raises
``PrefixUnresolved``: its text starts with ``LAYER_PREFIX_UNRESOLVED:`` and says to pass ``--prefix``.
"""

from __future__ import annotations

import glob
import json
import os
import re
import struct

TOKEN = "LAYER_PREFIX_UNRESOLVED:"
INDEX = "model.safetensors.index.json"
HINT = ("pass the layer's served module prefix with --prefix (freeze_layer.py init / freeze_plan.py from-kf), "
        "e.g. --prefix language_model.model.layers.<index>")
HINTS = {"sglang": ("pass the layer's served module prefix with --prefix (freeze_layer.py init / freeze_plan.py "
                    "from-kf); SGLang models usually build model.layers.<index>")}
# The decoder-layer part of a weight name; MTP layers and encoder towers are not decoder layers of the kind.
_MTP_RE = re.compile(r"(?:^|\.)(?:mtp|mtp_layers)\.")
_TOWER_RE = re.compile(r"(?:^|\.)(?:visual|vision\w*|audio\w*|speech\w*|image\w*|encoder|mm_projector|"
                       r"multi_modal_projector|\w*_tower)\.")

# freeze_spec.prefix_source values
EXPLICIT, KF_PACK, CHECKPOINT, SGLANG_DEFAULT = "explicit", "kf_pack", "checkpoint", "sglang_default"


class PrefixUnresolved(ValueError):
    """The layer prefix cannot be inferred. ``no_names``: the checkpoint's weight names could not be read at all."""

    def __init__(self, why, no_names=False, framework="vllm"):
        super().__init__(f"{TOKEN} {why}; {HINTS.get(str(framework or '').lower(), HINT)}")
        self.why, self.no_names = why, no_names


def layer_re(index):
    """``<anything>layers.<index>`` followed by a dot or the end (``freeze_layer.layer_prefix``'s rule)."""
    return re.compile(rf"^(.*?\blayers\.{int(index)})(?:\.|$)")


def _header_names(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        if n <= 0 or n > 1 << 30:
            raise ValueError(f"bad safetensors header length {n}")
        hdr = json.loads(fh.read(n))
    return [k for k in hdr if k != "__metadata__"]


def checkpoint_names(model_dir):
    """Every tensor name of the checkpoint in ``model_dir`` (the index's ``weight_map``, else the safetensors file
    headers), or None when there is none to read."""
    if not model_dir or not os.path.isdir(model_dir):
        return None
    try:
        with open(os.path.join(model_dir, INDEX)) as fh:
            wm = json.load(fh).get("weight_map")
        if isinstance(wm, dict) and wm:
            return sorted(wm)
    except (OSError, ValueError):
        pass
    names = []
    for f in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        try:
            names += _header_names(f)
        except (OSError, ValueError, struct.error):
            continue
    return sorted(set(names)) or None


def layer_names(names, index):
    """{checkpoint prefix of layer ``index``: [its weight names]} (MTP / encoder-tower names skipped)."""
    pat = layer_re(index)
    out = {}
    for n in names or []:
        if _MTP_RE.search(n):
            continue
        m = pat.match(n)
        if m and not _TOWER_RE.search(m.group(1) + "."):
            out.setdefault(m.group(1), []).append(n)
    return out


def map_name(mapper, name):
    """``name`` through a vLLM ``WeightsMapper`` (its own ``map_name`` / ``_map_name`` when it has one, else the
    rules in vLLM's order: regex, substr, prefix, suffix); None = the weight is dropped."""
    if mapper is None:
        return name
    if hasattr(mapper, "get_rename_mapper"):
        try:
            mapper = mapper.get_rename_mapper()
        except Exception:  # noqa: BLE001  (an older mapper: its own rules below)
            pass
    for meth in ("map_name", "_map_name"):
        fn = getattr(mapper, meth, None)
        if callable(fn):
            r = fn(name)
            if isinstance(r, tuple):
                r = r[0]
            return r
    key = name
    for pat, new in (getattr(mapper, "orig_to_new_regex", None) or {}).items():
        pat = re.compile(pat) if isinstance(pat, str) else pat
        if pat.search(key):
            if new is None:
                return None
            key = pat.sub(new, key)
    for sub, new in (getattr(mapper, "orig_to_new_substr", None) or {}).items():
        if sub in key:
            if new is None:
                return None
            key = key.replace(sub, new, 1)
    for pre, new in (getattr(mapper, "orig_to_new_prefix", None) or {}).items():
        if key.startswith(pre):
            if new is None:
                return None
            key = key.replace(pre, new, 1)
    for suf, new in (getattr(mapper, "orig_to_new_suffix", None) or {}).items():
        if key.endswith(suf):
            if new is None:
                return None
            key = new.join(key.rsplit(suf, 1))
    return key


def architectures(model_dir):
    """config.json ``architectures`` of ``model_dir`` ([] when unreadable)."""
    try:
        with open(os.path.join(model_dir, "config.json")) as fh:
            return [str(a) for a in (json.load(fh).get("architectures") or [])]
    except (OSError, ValueError, AttributeError):
        return []


ARCH_TOKEN = "SERVED_PREFIX_ARCH: "
ARCH_TIMEOUT_ENV = "MK_PREFIX_ARCH_TIMEOUT"      # seconds for the isolated registry lookup (default 600)
_NO_GPU = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


def registry_class(model_dir):
    """``(class, why)`` in this process: the vLLM model class of the checkpoint's ``architectures`` (the registry
    entry's own ``load_model_cls()``: no platform check, and its import error is the ``why``), or ``(None, why
    not)``. Imports the model stack: run it in a child (``vllm_architecture_class``), never in a controller."""
    archs = architectures(model_dir)
    if not archs:
        return None, "config.json names no architectures"
    try:
        from vllm.model_executor.models.registry import ModelRegistry
    except Exception as exc:  # noqa: BLE001
        return None, f"vLLM's model registry is not importable here ({type(exc).__name__}: {exc})"
    models = getattr(ModelRegistry, "models", None) or {}
    errs = []
    for a in archs:
        entry = models.get(a)
        if entry is None:
            errs.append(f"{a}: not registered")
            continue
        try:
            return entry.load_model_cls(), f"vLLM architecture {a}"
        except Exception as exc:  # noqa: BLE001
            errs.append(f"{a}: {type(exc).__name__}: {exc}")
    return None, "no vLLM architecture class (" + "; ".join(errs)[:600] + ")"


class _TableMapper:
    """The child's mapping of the layer's names (``vllm_architecture_class``); a name not in it maps to itself."""

    def __init__(self, table):
        self.table = dict(table)

    def map_name(self, key):
        return self.table.get(key, key)


def arch_map(model_dir, index):
    """The child side of ``vllm_architecture_class``: ``{"class", "why", "has_mapper", "map"}`` (``map``: every
    decoder-layer name of layer ``index`` through the class's ``hf_to_vllm_mapper``)."""
    cls, why = registry_class(model_dir)
    if cls is None:
        return {"class": None, "why": why}
    mapper = getattr(cls, "hf_to_vllm_mapper", None)
    names = [n for ns in layer_names(checkpoint_names(model_dir), index).values() for n in ns]
    return {"class": getattr(cls, "__name__", str(cls)), "why": why, "has_mapper": mapper is not None,
            "map": {n: map_name(mapper, n) for n in names} if mapper is not None else {}}


def vllm_architecture_class(model_dir, index=0, runner=None):
    """``(class-like | None, why)`` of the checkpoint's vLLM architecture, looked up in a child process (``python3
    served_prefix.py --arch-map``) with no GPU visible and a timeout (``MK_PREFIX_ARCH_TIMEOUT``, default 600 s):
    the registry import pulls in torch / the model's kernels and the platform probe, which a controller (``init``,
    ``from-kf``, outside any GPU lock) must not do. The class-like object carries the child's ``__name__`` and, when
    the class has one, an ``hf_to_vllm_mapper`` holding the mapped names of layer ``index``. ``runner``: tests."""
    import subprocess
    import sys
    env = dict(os.environ, **{k: "" for k in _NO_GPU})
    try:
        timeout = float(os.environ.get(ARCH_TIMEOUT_ENV) or 600)
    except ValueError:
        timeout = 600.0
    cmd = [sys.executable, os.path.abspath(__file__), "--arch-map", "--model", str(model_dir), "--index",
           str(int(index))]
    try:
        p = (runner or subprocess.run)(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, (f"the vLLM registry lookup did not finish in {timeout:.0f} s (raise {ARCH_TIMEOUT_ENV})")
    except OSError as exc:
        return None, f"the vLLM registry lookup could not start ({exc})"
    line = next((ln for ln in reversed((p.stdout or "").splitlines()) if ln.startswith(ARCH_TOKEN)), None)
    if line is None:
        tail = " | ".join(((p.stderr or "") + (p.stdout or "")).strip().splitlines()[-4:])[-600:]
        return None, f"the vLLM registry lookup exited {p.returncode} without a result ({tail})"
    try:
        r = json.loads(line[len(ARCH_TOKEN):])
    except ValueError as exc:
        return None, f"the vLLM registry lookup printed bad JSON ({exc})"
    if not r.get("class"):
        return None, str(r.get("why") or "no vLLM architecture class")
    attrs = {"hf_to_vllm_mapper": _TableMapper(r.get("map") or {})} if r.get("has_mapper") else {}
    return type(str(r["class"]), (), attrs), str(r.get("why") or "")


def _served(mapper, by_prefix, index):
    """{served prefix: [checkpoint prefixes]} of the layer's names through ``mapper``."""
    pat = layer_re(index)
    out, lost = {}, []
    for ck, names in sorted(by_prefix.items()):
        got = set()
        for n in names:
            m = map_name(mapper, n)
            if m is None:
                continue
            mm = pat.match(m)
            got.add(mm.group(1) if mm else None)
        if None in got or not got:
            lost.append(ck)
        for g in got - {None}:
            out.setdefault(g, []).append(ck)
    return out, lost


def infer(model_dir, index, framework="vllm", load_arch=None):
    """``{"prefix", "source", "evidence"}`` of layer ``index`` of the checkpoint in ``model_dir`` (see the module
    doc). ``load_arch(model_dir, index) -> (class | None, why)`` defaults to vLLM's registry, looked up in a child
    process (``vllm_architecture_class``; tests pass a fake class).
    Raises ``PrefixUnresolved``."""
    idx = int(index)
    plain = f"model.layers.{idx}"
    names = checkpoint_names(model_dir)
    fw = str(framework or "vllm").lower()
    if fw == "sglang":
        if names is None:
            return {"prefix": plain, "source": SGLANG_DEFAULT,
                    "evidence": f"no checkpoint weight names in {model_dir}: SGLang's model.layers.<i>"}
        by = layer_names(names, idx)
        if set(by) <= {plain, f"layers.{idx}"}:
            return {"prefix": plain, "source": SGLANG_DEFAULT,
                    "evidence": f"checkpoint names {sorted(by) or ['(none)']}: SGLang builds model.layers.<i>"}
        # a wrapped (VL) checkpoint: SGLang's models rename these names in load_weights and still build the text
        # decoder's layers as model.layers.<i>; nothing here can read that off -- the default, flagged
        return {"prefix": plain, "source": SGLANG_DEFAULT,
                "evidence": f"checkpoint names {sorted(by)} (wrapped; SGLang renames them in load_weights): "
                            f"SGLang's default model.layers.<i>, unverified -- pass --prefix if the served model "
                            f"builds the layer elsewhere"}
    if names is None:
        raise PrefixUnresolved(f"no checkpoint weight names to read in {model_dir!r} ({INDEX} or *.safetensors)",
                               no_names=True)
    by = layer_names(names, idx)
    if not by:
        raise PrefixUnresolved(f"no weight of decoder layer {idx} (<...>layers.{idx}.<...>) in {model_dir}")
    cls, why = (load_arch or vllm_architecture_class)(model_dir, idx)
    if cls is None:
        if set(by) == {plain}:
            return {"prefix": plain, "source": CHECKPOINT,
                    "evidence": f"checkpoint names {plain}.* ({why}: a plain name, nothing to rename)"}
        raise PrefixUnresolved(f"layer {idx}'s checkpoint names sit under {sorted(by)} and the served name cannot "
                               f"be derived: {why}")
    mapper = getattr(cls, "hf_to_vllm_mapper", None)
    served, lost = _served(mapper, by, idx)
    cname = getattr(cls, "__name__", str(cls))
    if len(served) == 1:
        (prefix, cks), = served.items()
        how = f"{cname}.hf_to_vllm_mapper" if mapper is not None else f"{cname} (no hf_to_vllm_mapper: names as is)"
        return {"prefix": prefix, "source": CHECKPOINT,
                "evidence": f"checkpoint {sorted(cks)} -> {prefix} by {how}"}
    if not served:
        raise PrefixUnresolved(f"{cname}.hf_to_vllm_mapper drops or moves every name of layer {idx} "
                               f"(checkpoint prefixes {sorted(by)})")
    raise PrefixUnresolved(f"ambiguous: layer {idx}'s checkpoint names map to {sorted(served)} through "
                           f"{cname}'s mapper (checkpoint prefixes {sorted(by)}"
                           + (f"; unmapped {lost}" if lost else "") + ")")


# KF L4 pack fields that may carry the layer's served module path (meta.<key> or meta.live_call_path.<key>)
PACK_KEYS = ("layer_prefix", "module_prefix", "module_path", "prefix")


def from_pack(meta, index):
    """``(prefix, field)`` a KF pack's meta names for layer ``index`` (a field of ``PACK_KEYS`` at the top level or
    in ``live_call_path``, or ``live_call_path`` itself when it is a module path string), or ``(None, None)``.
    ``{index}`` is substituted; a path of another layer of the kind (``...layers.<j>``) is moved to ``index``."""
    idx = int(index)
    cands = [(f"meta.{k}", meta.get(k)) for k in PACK_KEYS]
    lcp = meta.get("live_call_path")
    if isinstance(lcp, dict):
        cands += [(f"meta.live_call_path.{k}", lcp.get(k)) for k in PACK_KEYS]
    elif isinstance(lcp, str):
        cands.append(("meta.live_call_path", lcp))
    for field, v in cands:
        if not isinstance(v, str) or not v.strip():
            continue
        v = v.strip().replace("{index}", str(idx)).replace("{i}", str(idx))
        m = re.fullmatch(r"([\w.]*?\blayers)\.(\d+)", v)
        if m:
            return f"{m.group(1)}.{idx}", field
    return None, None


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--framework", default="vllm")
    ap.add_argument("--arch-map", action="store_true",
                    help="(child of vllm_architecture_class) print the vLLM class and the layer's mapped names")
    a = ap.parse_args(argv)
    if a.arch_map:
        print(ARCH_TOKEN + json.dumps(arch_map(a.model, a.index)), flush=True)
        return 0
    try:
        print(json.dumps(infer(a.model, a.index, a.framework)))
    except PrefixUnresolved as exc:
        print(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
