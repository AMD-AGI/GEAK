"""pytest glue for the layer tests in GPU-free CI (upstream L0 installs neither torch nor a framework).

A test module, or a single test, that fails ONLY because an optional heavy dependency is absent (torch,
numpy, vllm, sglang, flydsl, triton, aiter, safetensors, transformers) is reported as skipped with that
reason; every other error still fails. GPU tests (``*_gpu.py``) skip themselves when no GPU is visible.
With the dependencies installed (the GEAK containers) nothing is skipped by this file.

Every test module also gets ``os.environ`` back as it found it (a test that leaks e.g.
``HIP_VISIBLE_DEVICES=""`` would otherwise hide every GPU from GPU tests spawned later in the process).
"""
import os

import pytest

HEAVY = {"torch", "numpy", "vllm", "sglang", "flydsl", "triton", "aiter", "safetensors", "transformers"}


def _missing_heavy(exc):
    while exc is not None:
        if isinstance(exc, ModuleNotFoundError) and (exc.name or "").split(".")[0] in HEAVY:
            return exc.name
        exc = exc.__cause__ or exc.__context__
    return None


class _OptionalDepsModule(pytest.Module):
    def _getobj(self):      # pytest >= 8: the module is imported here (CollectError chained to the ImportError)
        try:
            return super()._getobj()
        except self.CollectError as e:
            name = _missing_heavy(e.__cause__)
            if name:
                pytest.skip(f"optional dependency {name} is not installed", allow_module_level=True)
            raise


def pytest_pycollect_makemodule(module_path, parent):
    if module_path.name.startswith("test_") and module_path.suffix == ".py":
        return _OptionalDepsModule.from_parent(parent, path=module_path)
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.failed and call.excinfo is not None:
        name = _missing_heavy(call.excinfo.value)
        if name:
            rep.outcome = "skipped"
            rep.longrepr = (str(item.path), item.location[1] or 0,
                            f"Skipped: optional dependency {name} is not installed")


def _restore(snapshot):
    for key in set(os.environ) - set(snapshot):
        del os.environ[key]
    for key, value in snapshot.items():
        if os.environ.get(key) != value:
            os.environ[key] = value


@pytest.fixture(scope="module", autouse=True)
def _module_environ_restored():
    """Snapshot ``os.environ`` before a module's tests (and setUpClass) and restore it after them."""
    snapshot = dict(os.environ)
    yield
    _restore(snapshot)
