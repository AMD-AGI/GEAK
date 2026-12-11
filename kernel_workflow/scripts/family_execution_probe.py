# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPython startup hook installed only for a family_tools run-bound child process."""
import atexit
import hashlib
import importlib.machinery
import importlib.util
import inspect
import json
import os
import sys
import types
from pathlib import Path


def observe_functions(frame, names, seen, in_scope):
    """On older CPython, restore the original function in its first (warmup) call.

    The original function object is retained so even a 'from module import fn'
    alias executes the original code directly on every following invocation.
    """
    def attach(fn, name):
        original = fn.__code__
        unobserved = types.FunctionType(original, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)
        unobserved.__kwdefaults__ = fn.__kwdefaults__
        helper = f"__geak_call_witness_{id(fn):x}"
        # f.__code__ assignment retains f.__globals__ and all defaults. A
        # private global connects the closure containing the verified code.
        added_signature = not hasattr(fn, "__signature__")
        if added_signature:
            fn.__signature__ = inspect.signature(fn, follow_wrapped=False)

        def first_call(*args, **kwargs):
            if not in_scope(sys._getframe(1), name):
                return unobserved(*args, **kwargs)
            fn.__code__ = original
            if added_signature:
                del fn.__signature__
            seen.add(name)
            return fn(*args, **kwargs)

        scope = {}
        exec(f"def witness(*args, **kwargs): return {helper}(*args, **kwargs)", scope)
        fn.__globals__[helper] = first_call
        fn.__code__ = scope["witness"].__code__.replace(co_filename=original.co_filename,
                                                        co_firstlineno=original.co_firstlineno)

    for name in names:
        fn = frame.f_globals.get(name)
        if (isinstance(fn, types.FunctionType) and not fn.__code__.co_freevars
                and fn.__code__ in frame.f_code.co_consts):
            attach(fn, name)


def install():
    config = json.loads(os.environ["GEAK_FAMILY_PROBE"])
    target = Path(config["file"]).resolve()
    data = target.read_bytes()
    if hashlib.sha256(data).hexdigest() != config["digest"]:
        return
    entrypoint = config["entrypoint"]
    branches = set(config["observe"])
    names = branches | {entrypoint}
    module = compile(data, str(target), "exec", dont_inherit=True)
    seen = set()
    conflicting_module = False
    monitor = getattr(sys, "monitoring", None)
    tool_id = None
    scope = config.get("scope")
    entry_codes = {}

    def in_scope(frame, name):
        inside_public = name == entrypoint
        inside_harness = scope is None
        if inside_public and inside_harness:
            return True
        while frame:
            code = frame.f_code
            if id(code) in entry_codes:
                inside_public = True
            if (not inside_harness and (scope["line"] is None or frame.f_lineno == scope["line"])
                    and scope["function"] in (code.co_name, getattr(code, "co_qualname", code.co_name))
                    and not code.co_filename.startswith("<") and Path(code.co_filename).resolve() == Path(scope["file"])):
                inside_harness = True
            if inside_public and inside_harness:
                return True
            frame = frame.f_back
        return False

    def module_exec(event, args):
        nonlocal conflicting_module, tool_id
        if event != "exec":
            return
        code = args[0]
        if (not isinstance(code, types.CodeType) or code.co_name != "<module>"
                or code.co_filename.startswith("<") or Path(code.co_filename).resolve() != target):
            return
        # A stale private kernel can leave the public wrapper bytecode unchanged.
        if code != module:
            conflicting_module = True
            return
        entry_codes.update((id(c), c) for c in code.co_consts if isinstance(c, types.CodeType) and c.co_name == entrypoint)

        if monitor is not None:
            if tool_id is None:
                tool_id = next((i for i in range(6) if monitor.get_tool(i) is None), None)
                if tool_id is not None:
                    monitor.use_tool_id(tool_id, "GEAK source receipt")
                    def on_call(executed, offset):
                        if in_scope(sys._getframe(1), executed.co_name):
                            seen.add(executed.co_name)
                            return monitor.DISABLE
                    monitor.register_callback(tool_id, monitor.events.PY_START, on_call)
            if tool_id is not None:
                for fn_code in code.co_consts:
                    if isinstance(fn_code, types.CodeType) and fn_code.co_flags & 1 and fn_code.co_name in names:
                        monitor.set_local_events(tool_id, fn_code, monitor.events.PY_START)
                return

        # Profiling is active only during import of this validated module.
        # Neither the stock nor candidate benchmark loops run under a profiler.
        previous = sys.getprofile()
        def end_import(frame, event, arg):
            if previous:
                previous(frame, event, arg)
            if event == "return" and frame.f_code is code:
                sys.setprofile(previous)
                observe_functions(frame, names, seen, in_scope)
        sys.setprofile(end_import)

    def flush():
        if entrypoint in seen and not conflicting_module:
            receipt = Path(config["output"]) / f"process-{os.getpid()}.json"
            receipt.write_text(json.dumps({"observed": sorted(seen & branches)}), encoding="utf-8")

    atexit.register(flush)
    sys.addaudithook(module_exec)


if __name__ == "<run_path>":
    # Preserve an installed sitecustomize module displaced by the private hook.
    hook_dir = Path(sys.modules["sitecustomize"].__file__).resolve().parent
    paths = [p for p in sys.path if Path(p).resolve() != hook_dir]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", paths)
    if spec and spec.loader:
        previous = importlib.util.module_from_spec(spec)
        sys.modules["sitecustomize"] = previous
        spec.loader.exec_module(previous)
    install()
