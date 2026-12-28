# ported from: kernel_workflow/layer/scripts/prefix_live_sglang_r1.py @044c6464; changes: the DSv4 generator module is looked up in <task>/hooks/. Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""SGLang harness fix generation "r1": the prefix generator / checkpoint-cut repairs (see ``cases_sglang_r1``).

* ``patch_prefix(pls, st, R)`` (``cases_sglang_r1.install``): in place on the task's loaded ``prefix_live_sglang``:
  ``keep_layers`` raised to the speculative deployment's target-layer minimum (DS-I9); ``Generator`` (and so every
  generator class built over it later: ``GeneratorMT``, ``GeneratorDsv4``) binds / clears / commits / frees the mamba
  state slot of every request row on a hybrid model (QW-I4) and stamps the reference it generates.
* ``pruned_model(meta, build=..., engine=None)``: the checkpoint cut of an r1 task for the tree tools (freeze_layer's
  capture, verify_freeze's static check: ``notes/cross_sgl.md``), the same K the rank computes.
* CLI ``prefix_live_sglang_r1.py fetch-weights --task T`` / ``gen --task T --out O`` / ``checkpoint --task T``: the
  pinned generator's tools with the repairs installed in every rank process (Contract's ``Session.weights`` of an r1
  task routes here; ``gen``: a live reference outside the pipeline, GPU_REVERIFY G3).
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = "prefix_live_sglang_r1.py"


def _r1():
    from importlib import util
    key, path = "_csr1_cases_sglang_r1", os.path.join(HERE, "cases_sglang_r1.py")
    m = sys.modules.get(key)
    if m is not None and os.path.realpath(getattr(m, "__file__", "")) == os.path.realpath(path):
        return m
    spec = util.spec_from_file_location(key, path)
    m = util.module_from_spec(spec)
    sys.modules[key] = m
    spec.loader.exec_module(m)
    return m


def _fw():
    return _r1()._sibling("fw_sglang_r1", HERE)


def stamp(R, binder=None, mrope=False, vehicle_layers=None, worker=None, index_k=None):
    """The reference's ``mk_sgl_fix`` stamp: the generation, the files' shas, what the repairs did, what the worker
    was served / built (``fw_sglang_r1.worker_identity``, dev_gv F-4) and the layer's index-K page layout (the
    recorded pages are native bytes: a replay seeds them only into the same layout; F-9 / GLM-I7)."""
    s = dict(R.identity(HERE), state_slots=binder is not None, mrope=bool(mrope), vehicle_layers=vehicle_layers,
             index_k=index_k)
    s.update(worker or {})
    if binder is not None:
        s["verify_commits"] = int(binder.commits)
    return s


def index_k_kind(env, F):
    """The index-K layout kind (``fw_sglang_r1.index_k_layout_of``) of the generator's layer on its pool: the layer's
    own index-K cache as the (patched) recorder reads it (the env's ``index_k`` is set only after the generation).
    Not for a DSv4 task (its index K is a cache of its own there, compared by the DSv4 harness: stamped None)."""
    layer, pool = getattr(env, "layer", None), getattr(env, "pool", None)
    lcs = getattr(env, "lcs", None)
    if layer is None or pool is None or lcs is None:
        return None
    return F.index_k_layout_of(lcs.index_k_buffer(layer, pool), pool)["kind"]


# ---------------------------------------------------------------------------------------------------------------
# in-process patches (the rank)
# ---------------------------------------------------------------------------------------------------------------

def patch_prefix(pls, st, R):
    if getattr(pls, R.MARK, None) == R.GEN:
        return
    F = _fw()
    orig_keep = pls.keep_layers

    def keep_layers(cfg, index):
        return R.vehicle_keep(orig_keep(cfg, index), cfg, index, st.engine)

    keep_layers.__wrapped__ = orig_keep
    pls.keep_layers = keep_layers

    G = pls.Generator
    orig_extend, orig_run, orig_generate = G.extend_batch, G.run, G.generate

    def _binder(gen, verify=False):
        mr = gen.mr
        if not hasattr(mr, F.BINDER_ATTR):
            ForwardBatch = importlib.import_module(F.FBI_MODULE).ForwardBatch
            setattr(mr, F.BINDER_ATTR, F.StateBinder.detect(mr, gen.torch, verify=verify, fb_cls=ForwardBatch))
        return getattr(mr, F.BINDER_ATTR)

    def extend_batch(self, rows, ids, toks, start, q):
        b = _binder(self)
        if b is not None:
            b.bind_new(rows, start)
        fb = orig_extend(self, rows, ids, toks, start, q)
        if b is not None:
            ci = b.clear_indices(rows, self.env.device)
            if ci is not None:
                fb.mamba_clear_indices = ci
        return fb

    def run(self, fb):
        b = _binder(self)
        if b is not None:
            b.check_bound(fb)
        orig_run(self, fb)
        mode = getattr(fb, "forward_mode", None)
        if b is not None and mode is not None and mode.is_target_verify():
            q = int(getattr(getattr(fb, "spec_info", None), "draft_token_num", 0) or 0)
            R_ = int(fb.batch_size)
            if q < 2 or int(fb.out_cache_loc.shape[0]) != R_ * q:
                raise F.StateError(f"{SCRIPT}: target_verify batch of {R_} requests: draft_token_num {q} does not "
                                   f"match its {int(fb.out_cache_loc.shape[0])} token rows")
            b.commit_verify(self.env.worker, fb, q)

    def generate(self, meta, man, **kw):
        verify = any(str((c or {}).get("regime") or "") == "target_verify" for c, _ in pls._pl().manifest_cases(man))
        b = _binder(self, verify=verify)          # detected here, before any batch (refusals fail closed up front)
        if b is not None:
            for name, o in (("extend_batch", orig_extend), ("run", orig_run)):
                if getattr(getattr(type(self), name), "__wrapped__", None) is not o:
                    raise F.StateError(f"{SCRIPT}: {type(self).__name__} overrides {name}: the request rows' state "
                                       "slots would not be bound / committed (hybrid models run through Generator / "
                                       "GeneratorMT)")
        n_verify = sum(int(c.get("steps") or 0) for c, _ in pls._pl().manifest_cases(man)
                       if str((c or {}).get("regime") or "") == "target_verify")
        commits0 = b.commits if b is not None else 0
        ref = orig_generate(self, meta, man, **kw)
        if b is not None and b.held():
            raise F.StateError(f"{SCRIPT}: mamba state slots still bound after the cases: {b.held()}")
        if b is not None and b.commits - commits0 != n_verify:
            raise F.StateError(f"{SCRIPT}: {b.commits - commits0} verify state commits for {n_verify} target_verify "
                               "steps")
        layers = getattr(getattr(getattr(self.mr, "model", None), "model", None), "layers", None)
        ref[R.STAMP_KEY] = stamp(R, b, getattr(self.mr, F.MROPE_MARK, False),
                                 len(layers) if layers is not None else None, worker=F.worker_identity(self.mr),
                                 index_k=None if st.dsv4 else index_k_kind(self.env, F))
        return ref

    for name, fn, o in (("extend_batch", extend_batch, orig_extend), ("run", run, orig_run),
                        ("generate", generate, orig_generate)):
        fn.__wrapped__ = o
        setattr(G, name, fn)
    orig_gen_for = getattr(pls, "generate_for", None)

    def generate_for(env, task, meta, rank, **kw):
        """DS-I6: the capture (``MK_PREFIX_FACTS=1``) of a task that opted into layer-only pools also records the sha256
        of layer L's loaded tensors (the full-prefix build) -- what every layer-only pool must reproduce exactly."""
        ref, info = orig_gen_for(env, task, meta, rank, **kw)
        if os.environ.get(pls.FACTS_ENV) == "1" and st.dsv4 and R.layer_only_requested(st.meta):
            rec = getattr(st, "capture_layer", None)
            if not isinstance(rec, dict) or rec.get("layer") != int(env.index) or rec.get("rank") != int(rank):
                raise R.FixError(f"{SCRIPT}: the capture of a layer-only task has no record of layer {env.index} "
                                 f"taken at its worker build (rank {rank})")
            facts = os.path.join(os.path.abspath(task), "facts")
            os.makedirs(facts, exist_ok=True)
            path = os.path.join(facts, R.DIGEST_FACTS.format(r=int(rank)))
            with open(path + ".tmp", "w") as fh:
                json.dump(rec, fh, indent=1, sort_keys=True)
            os.replace(path + ".tmp", path)
            if int(rank) == 0:                       # a re-capture at a smaller TP leaves no stale rank record
                world = int(rec.get("world") or 1)
                for f in os.listdir(facts):
                    m = re.fullmatch(R.DIGEST_FACTS.replace(".", r"\.").replace("{r}", r"(\d+)"), f)
                    if m and int(m.group(1)) >= world:
                        os.remove(os.path.join(facts, f))
        return ref, info

    if orig_gen_for is not None:
        generate_for.__wrapped__ = orig_gen_for
        pls.generate_for = generate_for
    setattr(G, R.MARK, R.GEN)
    setattr(pls, R.MARK, R.GEN)


# ---------------------------------------------------------------------------------------------------------------
# tree tools: the checkpoint cut of an r1 task
# ---------------------------------------------------------------------------------------------------------------

def _pls(task_dir=None):
    d = task_dir if task_dir and os.path.isfile(os.path.join(task_dir, "prefix_live_sglang.py")) else HERE
    path = os.path.join(d, "prefix_live_sglang.py")
    key = "_csr1_prefix_live_sglang"
    m = sys.modules.get(key)
    if m is not None and os.path.realpath(getattr(m, "__file__", "")) == os.path.realpath(path):
        return m
    spec = importlib.util.spec_from_file_location(key, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[key] = m
    spec.loader.exec_module(m)
    return m


@contextlib.contextmanager
def _keep_routed(pls, engine):
    R = _r1()
    orig = pls.keep_layers
    if getattr(orig, "__wrapped__", None) is not None:      # already patched (an installed rank): as it is
        yield
        return

    def keep_layers(cfg, index):
        return R.vehicle_keep(orig(cfg, index), cfg, index, engine)

    pls.keep_layers = keep_layers
    try:
        yield
    finally:
        pls.keep_layers = orig


def keep_layers(cfg, index, engine=None, task_dir=None):
    """K of an r1 vehicle (``prefix_live_sglang.keep_layers`` + the speculative minimum)."""
    pls = _pls(task_dir)
    with _keep_routed(pls, engine or {}):
        return int(pls.keep_layers(cfg, index))


def pruned_model(meta, *, build=True, engine=None, task_dir=None):
    """``prefix_live_sglang.pruned_model`` of an r1 task: (pruned dir, K) with K = ``keep_layers`` above.
    ``engine``: the deployed engine kwargs (default ``meta.regime.engine``; pass the parsed serve flags when the meta
    has none yet, e.g. at freeze_layer's capture before the regime is written)."""
    pls = _pls(task_dir)
    eng = engine if engine is not None else dict(((meta or {}).get("regime") or {}).get("engine") or {})
    with _keep_routed(pls, eng):
        return pls.pruned_model(meta, build=build)


# ---------------------------------------------------------------------------------------------------------------
# CLI: the pinned generator's tools with the repairs in every rank
# ---------------------------------------------------------------------------------------------------------------

def _installed_cases_sglang(task):
    """A fresh ``cases_sglang`` module of the task (the pinned tools' ``_cases_sglang``) with the r1 repairs."""
    pls = _pls(task)
    cs = pls._cases_sglang.__wrapped__() if hasattr(pls._cases_sglang, "__wrapped__") else pls._cases_sglang()
    _r1().install(task, cs)
    return cs


@contextlib.contextmanager
def routed_tools(task):
    """The task's pinned ``prefix_live_sglang`` module whose rank processes run THIS file (``__file__``: its spawn
    command) and whose ``_cases_sglang`` returns an installed harness; restored after."""
    pls = _pls(task)
    old_file, old_cs = pls.__file__, pls._cases_sglang

    def _cases_sglang():
        return _installed_cases_sglang(task)

    _cases_sglang.__wrapped__ = old_cs
    pls.__file__, pls._cases_sglang = os.path.abspath(__file__), _cases_sglang
    try:
        yield pls
    finally:
        pls.__file__, pls._cases_sglang = old_file, old_cs


# -- SGLang DeepSeek-V4 tasks: their own generator module (prefix_live_sglang_dsv4) spawns its rank processes from its
# own file (fetch-weights; the env pin probe's resolve-env); routed here they run this file, which installs the
# repairs (DS-I9's vehicle K, the vehicle override) before the DSv4 harness resolves its ServerArgs.

DSV4_MODULE = "prefix_live_sglang_dsv4"


def task_is_dsv4(task):
    """Whether the task declares the SGLang DSv4 harness (its vendored ``prefix_live_sglang_dsv4.task_declares_dsv4``;
    no such file: the meta's ``layer_harness`` / ``sgl_dsv4`` block)."""
    path = os.path.join(task, "hooks", f"{DSV4_MODULE}.py")     # PORT: hooks/ (was the task root)
    if os.path.isfile(path):
        return bool(_dsv4(task).task_declares_dsv4(task))
    try:
        with open(os.path.join(task, "meta.json")) as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        return False
    return isinstance(meta, dict) and (meta.get("layer_harness") == "cases_sglang_dsv4_mt" or "sgl_dsv4" in meta)


def _dsv4(task):
    path = os.path.join(task, "hooks", f"{DSV4_MODULE}.py")     # PORT: hooks/ (was the task root)
    if not os.path.isfile(path):
        raise RuntimeError(f"{SCRIPT}: {task}: a DSv4 task without a vendored {DSV4_MODULE}.py")
    key = f"_csr1_{DSV4_MODULE}"
    m = sys.modules.get(key)
    if m is not None and os.path.realpath(getattr(m, "_mk_r1_path", "")) == os.path.realpath(path):
        return m
    spec = importlib.util.spec_from_file_location(key, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[key] = m
    spec.loader.exec_module(m)
    m._mk_r1_path = path
    return m


@contextlib.contextmanager
def routed_dsv4(task):
    """The task's ``prefix_live_sglang_dsv4`` whose rank processes run THIS file (its spawn commands use
    ``__file__``); restored after."""
    m = _dsv4(task)
    old = m.__file__
    m.__file__ = os.path.abspath(__file__)
    try:
        yield m
    finally:
        m.__file__ = old


def install_dsv4(task, m=None):
    """The repairs installed on the task's DSv4 harness module (``cases_sglang_dsv4_mt``, its ``cs``)."""
    m = m or _dsv4(task)
    return _r1().install(task, m.cases_dsv4())


def fetch_weights(task, timeout=3600):
    """``prefix_live_sglang.fetch_weights`` (or, for a DSv4 task, ``prefix_live_sglang_dsv4.fetch_weights``) of an r1
    task (same signature / return); every rank installs the repairs."""
    task = os.path.abspath(task)
    if task_is_dsv4(task):
        with routed_dsv4(task) as m:
            return m.fetch_weights(task, timeout=timeout)
    with routed_tools(task) as pls:
        return pls.fetch_weights(task, timeout=timeout)


def probe_env_pin(task, timeout=1800):
    """``prefix_live_sglang_dsv4.probe_env_pin`` of an r1 DSv4 task (its rank-0 worker installs the repairs first)."""
    task = os.path.abspath(task)
    with routed_dsv4(task) as m:
        return m.probe_env_pin(task, timeout=timeout)


def main(argv=None):
    """``fetch-weights --task T [--rank-worker]``, ``resolve-env --task T [--rank-worker --out F]`` (DSv4 tasks),
    ``gen --task T --out O`` (not DSv4: the pinned ``prefix_live_sglang gen``, a live reference ``ref.rank{r}.pt`` +
    ``gen.rank{r}.json`` into O; GPU_REVERIFY G3's acceptance, dev_gv F-5) and ``checkpoint --task T``: the pinned
    generators' commands (same arguments / output) with the r1 repairs installed in every rank process."""
    argv = list(sys.argv[1:] if argv is None else argv)
    task = None
    if "--task" in argv and argv.index("--task") + 1 < len(argv):
        task = os.path.abspath(argv[argv.index("--task") + 1])
    if not task or not argv:
        print(f"usage: {SCRIPT} {{fetch-weights,resolve-env,gen,checkpoint}} --task T [--out O]", file=sys.stderr)
        return 2
    meta = {}
    try:
        with open(os.path.join(task, "meta.json")) as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        pass
    cmd = argv[0]
    if cmd == "checkpoint":
        pls = _pls(task)
        model_dir, k = pruned_model(meta, build=True, task_dir=task)
        print(json.dumps(pls._pl().checkpoint_facts(meta, model_dir, k, sha="--sha" in argv), indent=1))
        return 0
    if cmd in ("fetch-weights", "resolve-env") and task_is_dsv4(task):
        with routed_dsv4(task) as m:
            if "--rank-worker" in argv:
                install_dsv4(task, m)
            return m.main(argv)
    if cmd == "gen" and task_is_dsv4(task):
        print(f"{SCRIPT}: gen is not supported for an SGLang DSv4 task ({task}): its generator is "
              f"{DSV4_MODULE}", file=sys.stderr)
        return 2
    if cmd in ("fetch-weights", "gen"):
        with routed_tools(task) as pls:
            return pls.main(argv)
    print(f"{SCRIPT}: unsupported command {argv[:1]} for {task} (fetch-weights, resolve-env (DSv4), gen (not DSv4), "
          "checkpoint)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    # run as a script from a task dir: that dir holds the harness's unittest.py shim, so it must not come first on
    # sys.path (as prefix_live_sglang_dsv4's own __main__); it stays on it, last, for the task's plain imports
    sys.path[:] = [x for x in sys.path if os.path.abspath(x or ".") != HERE] + [HERE]
    sys.exit(main())
