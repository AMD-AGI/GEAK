#!/usr/bin/env python3
"""recipe-discovery: finds env switches and launch options and marks what the recipe sets.

Run:  python3 -I workload/stages/recipe/tests/test_discover.py   (stdlib only, CPU only)
"""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

SLOT = Path(__file__).resolve().parents[1] / "recipe-discovery"
spec = importlib.util.spec_from_file_location("discover", SLOT / "discover.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)

ENVIRON = '''class Envs:
    FW_USE_FASTLIB = EnvBool(False)
    FW_FUSED_NORM: EnvBool = EnvBool(True)  # on by default
'''
LAYER = '''import os
if os.environ.get("FW_FASTLIB_PREFILL", "0") == "1":
    pass
if get_bool_env_var("FW_GPU95_SPLIT"):
    pass
x = os.environ["FW_ROOT_DIR"]
'''
ARGS = '''parser.add_argument("--kv-cache-dtype", type=str, default="auto",
                    help="Data type for kv cache storage.")
parser.add_argument(
    "--graph-batch-sizes",
    nargs="+",
    help="Batch sizes "
    "to capture.",
)
'''
HELP_TEXT = """usage: launch_server [-h] [--mamba-track-interval N]

options:
  -h, --help            show this help message and exit
  --mamba-track-interval MAMBA_TRACK_INTERVAL
                        Token interval between tracked
                        Mamba states.
  --kv-cache-dtype {auto,fp8_e4m3}
                        Data type for kv cache storage.
"""
RECIPE = {"roles": {"agg": {"args": {"kv-cache-dtype": "auto"}, "env": {"FW_USE_FASTLIB": "0", "FW_UNKNOWN": "1"}}}}


class DiscoverTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        src = self.root / "src"
        src.mkdir()
        (src / "environ.py").write_text(ENVIRON)
        (src / "layer_gpu95.py").write_text(LAYER)
        (src / "server_args.py").write_text(ARGS)
        (src / "notes.txt").write_text('os.environ.get("FW_NOT_SCANNED")')
        (src / "tests").mkdir()
        (src / "tests" / "test_x.py").write_text('parser.add_argument("--only-in-tests")')
        (self.root / "recipe.json").write_text(json.dumps(RECIPE))
        (self.root / "server.help").write_text(HELP_TEXT)

    def run_discover(self, *extra):
        out = self.root / "out"
        with contextlib.redirect_stdout(io.StringIO()):
            D.main(["--source", str(self.root / "src"), "--recipe", str(self.root / "recipe.json"),
                    "-o", str(out), *extra])
        return {r["name"]: r for r in json.loads((out / "candidates.json").read_text())["candidates"]}, out

    def test_finds_switches_and_options(self):
        rows, _ = self.run_discover()
        for name in ("FW_USE_FASTLIB", "FW_FUSED_NORM", "FW_FASTLIB_PREFILL", "FW_GPU95_SPLIT", "FW_ROOT_DIR",
                     "--kv-cache-dtype", "--graph-batch-sizes"):
            self.assertIn(name, rows)
        self.assertNotIn("FW_NOT_SCANNED", rows)
        self.assertNotIn("--only-in-tests", rows)
        self.assertTrue(rows["--graph-batch-sizes"]["defined"][0].endswith("server_args.py:3"))
        self.assertEqual(rows["FW_USE_FASTLIB"]["default"], "False")
        self.assertIn("kv cache", rows["--kv-cache-dtype"]["help"])

    def test_marks_recipe_values_and_unread(self):
        rows, out = self.run_discover()
        self.assertEqual(rows["FW_USE_FASTLIB"]["recipe_value"], "0")
        self.assertEqual(rows["--kv-cache-dtype"]["recipe_value"], "auto")
        self.assertIsNone(rows["FW_FASTLIB_PREFILL"]["recipe_value"])
        doc = json.loads((out / "candidates.json").read_text())
        self.assertEqual(doc["recipe_env_not_found_in_sources"], ["FW_UNKNOWN"])

    def test_generated_options_from_help(self):
        rows, _ = self.run_discover("--help-text", str(self.root / "server.help"))
        self.assertEqual(rows["--mamba-track-interval"]["help"],
                         "MAMBA_TRACK_INTERVAL Token interval between tracked Mamba states.")
        self.assertIsNone(rows["--mamba-track-interval"]["recipe_value"])
        self.assertEqual(rows["--kv-cache-dtype"]["recipe_value"], "auto")
        self.assertEqual(len(rows["--kv-cache-dtype"]["defined"]), 2)  # source and --help both
        self.assertNotIn("--help", rows)

    def test_hints_rank_unset_first(self):
        rows, out = self.run_discover("--hint", "gpu95", "--hint", "fastlib")
        order = [r["name"] for r in json.loads((out / "candidates.json").read_text())["candidates"]]
        self.assertEqual(set(rows["FW_GPU95_SPLIT"]["hints"]), {"gpu95"})
        self.assertLess(order.index("FW_FASTLIB_PREFILL"), order.index("FW_ROOT_DIR"))
        self.assertLess(order.index("FW_ROOT_DIR"), order.index("FW_USE_FASTLIB"))  # set in recipe goes last


if __name__ == "__main__":
    unittest.main()
