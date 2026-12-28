"""Generic negative-control template (run-time half of the controls; vendored byte for byte into ``<task>/mk_ut/``).

``render(name, orig_file, impl_attr, tol, decoder=False, own=None)`` returns the source of a control overlay module:
a subclass of the task's native pass-through impl class (``candidate_bind.impl_attr`` in ``candidate_bind.file``)
whose ``forward`` runs the native forward with one generic bug (``controls.CONTROLS``):

* ``noop`` / ``within_tol`` (must pass): nothing / the output x (1 + tol * WITHIN_TOL_FACTOR_OF_TOL); for a decoder
  form (``decoder_residual``) the branch only, for form ``carried`` only the ``own`` outputs;
* ``scale_out``: every float output x (1 + SCALE_OUT_FACTOR_OF_TOL * tol); ``rank_skew``: the same on the last rank;
* ``stale_output``: the first output of each input-shape key is returned for every later call with that key;
* ``skip_kv_write`` / ``skip_kv_write@<pool>``: exactly the rows this forward writes (every pool / that pool) are
  snapshot before the forward and restored after it (never while a CUDA graph is being captured).

The framework-specific parts are the task's hook module ``$MK_TASK_DIR/layer_hooks.py`` (loaded by path inside the
rendered module): ``kv_rows(layer, args, kwargs) -> {pool: (storage, dim, LongTensor index)}`` (required for
``skip_kv_write``), optional ``split_out(out, args, kwargs) -> (branch, residual_or_None)`` and
``join_out(out, args, kwargs, branch, residual) -> out`` for a forward that does not return the plain tuple / tensor
(default: the tuple handling below), optional ``control_applies(layer) -> bool`` (default: every instance).
A hook that names wrong rows / outputs makes the control NO_EFFECT or uncaught: FAIL (fail closed).
"""

import json
import os

C = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "CONSTANTS.json")))
WITHIN_TOL_FACTOR_OF_TOL = C["WITHIN_TOL_FACTOR_OF_TOL"]
SCALE_OUT_FACTOR_OF_TOL = C["SCALE_OUT_FACTOR_OF_TOL"]

# new: D-2
GENERIC_BASES = ("noop", "within_tol", "scale_out", "rank_skew", "stale_output", "skip_kv_write")
HOOK_FILE = "layer_hooks.py"

# (CONTROL_TEMPLATE / _MULTI / _own_variant / CONTROL_TEMPLATE_SGLANG / _SGL_DSV4 / _c0_variant / _sgl_state_variant
# folded into one template: the vLLM _kv_slots / _kv_caches / SGLang _kv_rows / DSv4 _kv_caches / GDN _state_rows
# lookups -> hook kv_rows; SGLang _get_out / _set_out -> hook split_out / join_out; DSv4 _target -> hook
# control_applies; c0 ring controls cut. Factors 1 + tol/10 and 1 + 4 tol, the decoder / own rules, the last-rank
# rule, the per-shape stale state and the no-capture rule are OLD's.)
# from: kernel_workflow/layer/scripts/verify_freeze.py:CONTROL_TEMPLATE:4017 @044c6464 cut: framework variants -> hook kv_rows/split_out/join_out (D-2)
CONTROL_TEMPLATE = '''"""mk_ut negative control {name!r} around {orig} (controls_rt template)."""
import importlib.util as _ilu
import os as _os
import sys as _sys

_spec = _ilu.spec_from_file_location("_mk_verify_orig", {orig!r})
_orig = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_orig)
_Impl = getattr(_orig, {attr!r})
CONTROL, TOL, DECODER, OWN = {name!r}, {tol!r}, {decoder!r}, {own!r}
WITHIN_DIV, SCALE_K = {within_div!r}, {scale_k!r}
_state = {{}}
_hooks_box = []


def _map(out, f):
    import torch
    if torch.is_tensor(out):
        return f(out) if out.is_floating_point() else out
    if isinstance(out, (list, tuple)):
        return type(out)(_map(o, f) for o in out)
    if isinstance(out, dict):
        return {{k: _map(v, f) for k, v in out.items()}}
    return out


def _capturing():
    import torch
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _hooks():
    """The task's layer_hooks.py: the module already loaded from that file (the rank runtime's), else loaded here."""
    if _hooks_box:
        return _hooks_box[0]
    task = _os.environ["MK_TASK_DIR"]
    path = _os.path.join(task, "layer_hooks.py")
    real = _os.path.realpath(path)
    for m in list(_sys.modules.values()):
        f = getattr(m, "__file__", None)
        if isinstance(f, str) and _os.path.realpath(f) == real:
            _hooks_box.append(m)
            return m
    spec = _ilu.spec_from_file_location("_mk_ctl_layer_hooks", path)
    m = _ilu.module_from_spec(spec)
    _sys.modules["_mk_ctl_layer_hooks"] = m
    added = task not in _sys.path
    if added:
        _sys.path.insert(0, task)
    try:
        spec.loader.exec_module(m)
    except BaseException:
        _sys.modules.pop("_mk_ctl_layer_hooks", None)
        raise
    finally:
        if added and task in _sys.path:
            _sys.path.remove(task)
    _hooks_box.append(m)
    return m


def _kv_rows(H, layer, args, kwargs):
    """[(storage, dim, index)] of the rows this forward writes (every pool, or CONTROL's @pool); [] = no write."""
    import torch
    fn = getattr(H, "kv_rows", None)
    if not callable(fn):
        raise RuntimeError(f"{{CONTROL}}: the task's layer_hooks.py has no kv_rows(layer, args, kwargs)")
    rows = fn(layer, args, kwargs) or {{}}
    if not rows:
        return []
    only = CONTROL.partition("@")[2]
    if only:
        if only not in rows:
            raise RuntimeError(f"{{CONTROL}}: the layer has no KV pool {{only!r}} (it has {{sorted(rows)}})")
        rows = {{only: rows[only]}}
    out = []
    for pool in sorted(rows):
        t, dim, idx = rows[pool]
        if not torch.is_tensor(t) or not torch.is_tensor(idx):
            raise RuntimeError(f"{{CONTROL}}: kv_rows[{{pool!r}}] is not (tensor, dim, index tensor)")
        dim = int(dim) % t.dim()
        idx = idx.to(device=t.device, dtype=torch.long).reshape(-1)
        if t.is_floating_point() and t.element_size() == 1:
            t = t.view(torch.uint8)     # bytes: index_copy_ / index_select have no fp8 kernels
        if idx.numel() and (int(idx.max()) >= t.shape[dim] or int(idx.min()) < 0):
            # An out-of-range index_select aborts the process from the device; say why instead.
            raise RuntimeError(f"{{CONTROL}}: kv_rows[{{pool!r}}] index out of range for {{tuple(t.shape)}} "
                               f"(dim {{dim}})")
        out.append((t, dim, idx))
    return out


def _shape_key(args, kwargs):
    import torch
    return tuple(tuple(t.shape) for t in list(args) + list(kwargs.values()) if torch.is_tensor(t))


def _last_rank():
    return _os.environ.get("RANK") == str(int(_os.environ.get("WORLD_SIZE", "1")) - 1)


def _perturb_split(H, out, key, args, kwargs):
    """The output perturbations on the hook's (branch, residual) view of the output (OLD SGLang rule)."""
    join = getattr(H, "join_out", None)
    if not callable(join):
        raise RuntimeError(f"{{CONTROL}}: layer_hooks.py has split_out but no join_out")
    base = CONTROL.partition("@")[0]
    branch, residual = H.split_out(out, args, kwargs)
    if base == "within_tol":
        # decoder_residual judges the residual on its small increment: probe the stated tol on the branch only
        f = lambda t: t * (1.0 + TOL / WITHIN_DIV)
        return join(out, args, kwargs, _map(branch, f),
                    residual if DECODER or residual is None else _map(residual, f))
    if base == "scale_out" or (base == "rank_skew" and _last_rank()):
        f = lambda t: t * (1.0 + SCALE_K * TOL)
        return join(out, args, kwargs, _map(branch, f), _map(residual, f) if residual is not None else None)
    if base == "stale_output":
        if key not in _state and not _capturing():
            _state[key] = (_map(branch, lambda t: t.detach().clone()),
                           _map(residual, lambda t: t.detach().clone()) if residual is not None else None)
        b, r = _state.get(key, (branch, residual))
        return join(out, args, kwargs, _map(b, lambda t: t.clone()),
                    _map(r, lambda t: t.clone()) if r is not None else None)
    return out


def _perturb(layer, run, key, args, kwargs):
    base = CONTROL.partition("@")[0]
    if base == "noop":
        return run()
    H = _hooks()
    applies = getattr(H, "control_applies", None)
    if callable(applies) and not applies(layer):
        return run()
    if base == "skip_kv_write" and not _capturing():
        rows = _kv_rows(H, layer, args, kwargs)
        saved = [(t, d, i, t.index_select(d, i).clone()) for t, d, i in rows]
        out = run()
        for t, d, i, s in saved:
            t.index_copy_(d, i, s)
        return out
    out = run()
    if callable(getattr(H, "split_out", None)):
        return _perturb_split(H, out, key, args, kwargs)
    if base == "within_tol":
        f = lambda t: t * (1.0 + TOL / WITHIN_DIV)
        if DECODER and isinstance(out, (list, tuple)) and len(out) >= 1:
            # decoder_residual: the metric judges the branch on its own size but the residual on the
            # small increment this layer adds to the stream, so a uniform (1 + tol/10) on the whole
            # output exceeds the residual's increment bound (its acceptance is capped at ~1 ulp). Probe
            # the stated tol on the branch only; the residual stays within its floor. Form carried: only
            # the outputs judged on their own size (OWN) are scaled.
            return type(out)([_map(o, f) if i in OWN else o for i, o in enumerate(out)]) if OWN is not None \\
                else type(out)([_map(out[0], f)] + list(out[1:]))
        return _map(out, f)
    if base == "scale_out":
        return _map(out, lambda t: t * (1.0 + SCALE_K * TOL))
    if base == "rank_skew":
        return _map(out, lambda t: t * (1.0 + SCALE_K * TOL)) if _last_rank() else out
    if base == "stale_output":
        if key not in _state and not _capturing():
            _state[key] = _map(out, lambda t: t.detach().clone())
        return _map(_state.get(key, out), lambda t: t.clone())
    return out


class {attr}(_Impl):
    def forward(self, *args, **kwargs):
        return _perturb(self, lambda: super({attr}, self).forward(*args, **kwargs),
                        _shape_key(args, kwargs), args, kwargs)
'''


# new: D-2
def render(name, orig_file, impl_attr, tol, decoder=False, own=None):
    """The control overlay module's source for generic control ``name`` (``CONTROLS`` key, or
    ``skip_kv_write@<pool>``). ``decoder``: meta.compare form decoder_residual (within_tol on the branch only);
    ``own``: the ``own`` output indices of form ``carried`` (within_tol scales only those). ValueError for a name
    that is not a generic control."""
    base, at, pool = name.partition("@")
    if base not in GENERIC_BASES:
        raise ValueError(f"control {name!r}: not a generic control {GENERIC_BASES}")
    if at and (base != "skip_kv_write" or not pool):
        raise ValueError(f"control {name!r}: only skip_kv_write@<pool> takes a pool")
    if not str(impl_attr).isidentifier():
        raise ValueError(f"control {name!r}: impl_attr {impl_attr!r} is not a class name")
    src = CONTROL_TEMPLATE.format(
        name=name, orig=str(orig_file), attr=impl_attr, tol=float(tol), decoder=bool(decoder or own is not None),
        own=None if own is None else [int(k) for k in own],
        within_div=1.0 / float(WITHIN_TOL_FACTOR_OF_TOL), scale_k=float(SCALE_OUT_FACTOR_OF_TOL))
    compile(src, f"<control {name}>", "exec")
    return src
