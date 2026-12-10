"""Infer the served module prefix of a decoder layer (``language_model.model.layers.4`` for GLM-5.3-Flash).

Order:
1. the harness's own inference when it has one (GUIDE A2: a function of ``freeze_layer`` named in
   ``config.PREFIX_FNS``), called with a minimal spec;
2. the checkpoint: the weight names of ``model.safetensors.index.json`` (or the single ``model.safetensors``
   header) that contain ``layers.<index>.`` give the checkpoint prefix (exactly one, else ambiguous), mapped to the
   served name by the vLLM architecture class's ``hf_to_vllm_mapper`` (when vLLM is importable, i.e. in the image);
3. without vLLM, a built-in table of the mapper prefixes vLLM's multimodal wrappers use (marked ``builtin_map``).

``infer`` never raises: it returns ``{"prefix": str|None, "method", "checkpoint_prefix", "candidates", "error"}``.
Run it where the harness runs (``python3 -m freeze_docker infer-prefix``), so the mapper is the image's.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import struct
import sys

from .config import PREFIX_FNS

# orig_to_new_prefix entries of vLLM's hf_to_vllm_mapper for the common wrappers (used only without vLLM)
BUILTIN_PREFIX_MAP = (
    ("model.language_model.", "language_model.model."),
    ("language_model.model.", "language_model.model."),
    ("model.text_model.", "language_model.model."),
)


def checkpoint_names(model):
    """Every weight name of the checkpoint (index json, else the safetensors headers of the dir)."""
    idx = os.path.join(model, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx) as fh:
            return list((json.load(fh).get("weight_map") or {}).keys())
    names = []
    for f in sorted(os.listdir(model)):
        if f.endswith(".safetensors"):
            with open(os.path.join(model, f), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            names += [k for k in hdr if k != "__metadata__"]
    return names


def checkpoint_prefixes(names, index):
    pat = re.compile(rf"^(.*?\blayers\.{int(index)})\.")
    found = {}
    for n in names:
        m = pat.match(n)
        if m:
            found[m.group(1)] = found.get(m.group(1), 0) + 1
    return found


def apply_mapper(mapper, name):
    """``mapper``'s rename of ``name`` (None = dropped). Uses ``_map_name`` when the mapper has it, else its
    ``orig_to_new_substr`` / ``_prefix`` / ``_suffix`` dicts in vLLM's order."""
    fn = getattr(mapper, "_map_name", None)
    if callable(fn):
        return fn(name)
    for attr, kind in (("orig_to_new_regex", "regex"), ("orig_to_new_substr", "substr"),
                       ("orig_to_new_prefix", "prefix"), ("orig_to_new_suffix", "suffix")):
        for old, new in (getattr(mapper, attr, None) or {}).items():
            if kind == "regex":
                if re.search(old, name):
                    if new is None:
                        return None
                    name = re.sub(old, new, name)
            elif kind == "substr" and old in name:
                if new is None:
                    return None
                name = name.replace(old, new, 1)
            elif kind == "prefix" and name.startswith(old):
                if new is None:
                    return None
                name = new + name[len(old):]
            elif kind == "suffix" and name.endswith(old):
                if new is None:
                    return None
                name = name[:-len(old)] + new
    return name


def vllm_mapper(arch):
    """The ``hf_to_vllm_mapper`` of vLLM's class for architecture ``arch`` (None when vLLM is absent or the class
    has none); raises on an unknown architecture."""
    try:
        from vllm.model_executor.models import ModelRegistry   # noqa: PLC0415  (only in the image)
    except Exception:  # noqa: BLE001
        return None, "vllm not importable"
    cls = None
    for how in ("_try_load_model_cls", "load_model_cls"):
        fn = getattr(ModelRegistry, how, None)
        if callable(fn):
            try:
                cls = fn(arch)
            except Exception:  # noqa: BLE001
                cls = None
            if cls is not None:
                break
    if cls is None:
        models = getattr(ModelRegistry, "models", {}) or {}
        if arch in models and hasattr(models[arch], "load_model_cls"):
            cls = models[arch].load_model_cls()
    if cls is None:
        raise LookupError(f"vLLM has no model class for architecture {arch!r}")
    return getattr(cls, "hf_to_vllm_mapper", None), f"{cls.__module__}.{cls.__name__}.hf_to_vllm_mapper"


def builtin_map(name):
    for old, new in BUILTIN_PREFIX_MAP:
        if name.startswith(old):
            return new + name[len(old):]
    return name


def harness_prefix(scripts_dir, model, index, target=""):
    """The harness's inference (A2), or ``(None, why)``."""
    path = os.path.join(scripts_dir or "", "freeze_layer.py")
    if not scripts_dir or not os.path.exists(path):
        return None, "no harness scripts"
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    try:
        spec = importlib.util.spec_from_file_location("_fd_freeze_layer", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as exc:  # noqa: BLE001
        return None, f"freeze_layer import failed: {type(exc).__name__}: {exc}"
    for name in PREFIX_FNS:
        fn = getattr(mod, name, None)
        if not callable(fn):
            continue
        last = None
        for call in (lambda: fn({"model": model, "index": index, "target": target, "prefix": ""}),
                     lambda: fn(model, index)):
            try:
                got = call()
            except TypeError as exc:
                last = exc
                continue
            except Exception as exc:  # noqa: BLE001  (an unresolved prefix is an answer: no prefix)
                return None, f"freeze_layer.{name}: {type(exc).__name__}: {exc}"
            if isinstance(got, dict):
                got = got.get("prefix")
            if isinstance(got, str) and got:
                return got, f"freeze_layer.{name}"
            return None, f"freeze_layer.{name} returned {got!r}"
        return None, f"freeze_layer.{name}: {last}"
    return None, "the harness has no prefix inference"


def infer(model, index, scripts_dir=None, use_vllm=True, target=""):
    if os.environ.get("FREEZE_DOCKER_NO_VLLM") == "1":    # CPU tests: never import the framework
        use_vllm = False
    out = {"prefix": None, "method": None, "checkpoint_prefix": None, "candidates": {}, "error": None, "notes": []}
    got, why = harness_prefix(scripts_dir, model, index, target) if scripts_dir else (None, "not asked")
    out["notes"].append(f"harness: {why}")
    if got:
        out.update(prefix=got, method=why)
        return out
    try:
        names = checkpoint_names(model)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"checkpoint names unreadable: {type(exc).__name__}: {exc}"
        return out
    cands = checkpoint_prefixes(names, index)
    out["candidates"] = cands
    if len(cands) != 1:
        out["error"] = (f"layer {index}: {'no' if not cands else 'ambiguous'} checkpoint prefix "
                        f"({sorted(cands)}): pass --prefix")
        return out
    ckpt = next(iter(cands))
    out["checkpoint_prefix"] = ckpt
    probe = ckpt + ".input_layernorm.weight"
    arch = ""
    try:
        with open(os.path.join(model, "config.json")) as fh:
            arch = (json.load(fh).get("architectures") or [""])[0]
    except (OSError, ValueError):
        pass
    mapped, method = None, None
    if use_vllm and arch:
        try:
            mapper, how = vllm_mapper(arch)
            if mapper is not None:
                mapped, method = apply_mapper(mapper, probe), how
            elif how != "vllm not importable":
                mapped, method = probe, f"{how}: no hf_to_vllm_mapper (identity)"
            else:
                out["notes"].append(how)
        except Exception as exc:  # noqa: BLE001
            out["notes"].append(f"vllm mapper: {type(exc).__name__}: {exc}")
    if method is None:
        mapped, method = builtin_map(probe), "builtin_map"
    if not mapped or not mapped.endswith(".input_layernorm.weight"):
        out["error"] = f"the mapper drops or renames the layer's weights ({probe!r} -> {mapped!r}): pass --prefix"
        return out
    out.update(prefix=mapped[: -len(".input_layernorm.weight")], method=method)
    return out
