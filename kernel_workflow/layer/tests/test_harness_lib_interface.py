"""Locks the shared harness_lib interface mp_harness relies on (design §5.4, §12 item 6).

A layer task vendors e2e_workflow/scripts/harness_lib.py unchanged; mp_harness calls into it, private
helpers included. This CPU test imports that file (it must import without torch) and fails when a name
mp_harness uses disappears or its parameter names change. The checks harness_lib does NOT provide
(per-case tol sequence check, KV-write check) live in mp_harness itself.
"""

import ast
import importlib.util
import inspect
import os
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_HARNESS_LIB = os.path.normpath(os.path.join(_HERE, "..", "..", "..", "e2e_workflow", "scripts", "harness_lib.py"))
_MP_HARNESS = os.path.join(os.path.dirname(_HERE), "scripts", "mp_harness.py")

# name -> parameter names, for every harness_lib function mp_harness calls (``h.<name>(...)``).
FUNCTIONS = {
    "_torch": [],
    "time_op": ["call", "warmup", "repeats", "inner", "graph", "detail"],
    "cache_policy": [],
    "_flush_buffer": ["torch", "size"],
    "flush_cache": ["torch", "mb"],
    "_host_dispatch_ms": ["torch", "call"],
    "_timing_result": ["dev_ms", "wall_ms", "timer", "detail", "host_ms", "primed", "policy", "stages"],
    "deployment_graph_mode": ["regime"],
    "run_correctness": ["regime", "eager_cases", "current_call", "random_shapes", "tol", "baseline_call",
                        "baseline_outputs", "replay", "draws"],
    "check_correct_multi": ["call", "cases", "tol"],
    "check_graph_replay": ["fill", "run", "read_out", "cases", "tol", "capture_idx", "warmup"],
    "correct": ["out", "ref", "tol"],
    "flatten_outputs": ["out"],
    "assert_independent_outputs": ["call", "args_a", "args_b"],
    "assert_legs_differ": ["task_dir", "base", "cand", "meta", "timeout"],
    "build_candidate_overlay": ["task_dir", "meta"],
    "serving_weighted_speedup": ["per_case", "meta", "identity_eps", "geomean"],
}
# Non-function names mp_harness reads.
OTHER = ("HarnessIncompleteError", "UT_HARNESS_INCOMPLETE_SENTINEL")
# Owned by mp_harness (layer-only; the shared harness_lib is not extended for them).
OWN = ("check_correct_sequence", "correct_kv_cache", "check_kv_write")


def _load_harness_lib():
    spec = importlib.util.spec_from_file_location("_t_iface_harness_lib", _HARNESS_LIB)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _h_names_used_by_mp_harness():
    """Every ``h.<name>`` / ``self.h.<name>`` attribute mp_harness reads or assigns."""
    with open(_MP_HARNESS) as fh:
        tree = ast.parse(fh.read())
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        v = node.value
        if (isinstance(v, ast.Name) and v.id == "h") or (isinstance(v, ast.Attribute) and v.attr == "h"):
            names.add(node.attr)
    return names


class HarnessLibInterfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(_HARNESS_LIB):
            raise unittest.SkipTest(f"harness_lib.py not found at {_HARNESS_LIB}")
        cls.h = _load_harness_lib()

    def test_imports_without_torch(self):
        with open(_HARNESS_LIB) as fh:
            tree = ast.parse(fh.read())
        top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        mods = {a.name.split(".")[0] for n in top for a in n.names} | \
               {(n.module or "").split(".")[0] for n in top if isinstance(n, ast.ImportFrom)}
        self.assertNotIn("torch", mods)

    def test_signatures(self):
        for name, params in FUNCTIONS.items():
            with self.subTest(name=name):
                fn = getattr(self.h, name, None)
                self.assertTrue(callable(fn), f"harness_lib.{name} missing")
                self.assertEqual(list(inspect.signature(fn).parameters), params)

    def test_other_names(self):
        self.assertTrue(issubclass(self.h.HarnessIncompleteError, Exception))
        self.assertIsInstance(self.h.UT_HARNESS_INCOMPLETE_SENTINEL, str)

    def test_every_name_mp_harness_uses_is_locked(self):
        used = _h_names_used_by_mp_harness()
        unlocked = used - set(FUNCTIONS) - set(OTHER)
        self.assertEqual(unlocked, set(), "mp_harness uses harness_lib names this test does not lock")
        self.assertFalse(used & set(OWN), "mp_harness must use its own " + ", ".join(sorted(used & set(OWN))))

    def test_mp_harness_owns_the_layer_checks(self):
        with open(_MP_HARNESS) as fh:
            tree = ast.parse(fh.read())
        defs = {n.name: [a.arg for a in n.args.args] for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertEqual(defs.get("check_correct_sequence"), ["h", "call", "ordered_cases", "tol"])
        self.assertEqual(defs.get("correct_kv_cache"), ["out", "ref", "fmt"])
        self.assertEqual(defs.get("check_kv_write"), ["call", "cases", "written", "fmt"])


if __name__ == "__main__":
    unittest.main()
