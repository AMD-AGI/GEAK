"""pytest glue for the runtime tests: every test module gets ``os.environ`` back as it found it.

A leaked variable (e.g. ``HIP_VISIBLE_DEVICES=""``) would otherwise reach the ranks that later GPU tests
spawn in the same process. Same fixture as ``layer/tests/conftest.py``.
"""
import os

import pytest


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
