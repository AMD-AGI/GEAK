"""CPU tests for the opt-in HGM search (optimizer=evo, evo_search=hgm).

Run: python3 -B -m unittest discover -s evo/tests -p test_hgm.py -v
The core tests execute the pure scheduler extracted from kernel_lane.js. The lane tests run the
workflow JavaScript with the synthetic agents of dispatch_harness.cjs; nothing touches a GPU.
"""

from __future__ import annotations

import json
import re
import subprocess
import unittest

from test_dispatch import BASE_ARGS, HARNESS, JAVASCRIPT, NODE, ROOT, SAFE_ENV

LANE = ROOT / JAVASCRIPT[1]
HGM = {"optimizer": "evo", "evo_search": "hgm", "evolution_source_paths": ["kernel.py"]}


def core_source() -> str:
    source = LANE.read_text()
    start = source.index("// ---- HGM core:")
    end = source.index("// ---- end HGM core ----")
    return source[start:end]


def run_core(script: str):
    """Run `script` with createHgmSearch in scope; it must assign its answer to `out`."""
    program = core_source() + "\nlet out;\n" + script + "\nprocess.stdout.write(JSON.stringify(out));\n"
    result = subprocess.run([NODE, "-e", program], text=True, capture_output=True, env=SAFE_ENV,
                            timeout=60, check=True)
    return json.loads(result.stdout)


CONFIG = ("const cfg = { alpha: 0.6, workers: 3, seed: 7, maxMeasurements: 1, nPseudo: 10000, "
          "coolDown: false, beta: 1 };\n")


class CoreTests(unittest.TestCase):
    def test_seeded_sampling_is_reproducible_and_seed_dependent(self):
        out = run_core(CONFIG + """
const draw = (seed) => { const s = createHgmSearch({ ...cfg, seed });
  return Array.from({ length: 5 }, () => s.betaSample(2, 3)); };
out = { a: draw(1), b: draw(1), c: draw(2) };""")
        self.assertEqual(out["a"], out["b"])
        self.assertNotEqual(out["a"], out["c"])
        for value in out["a"]:
            self.assertGreater(value, 0)
            self.assertLess(value, 1)

    def test_beta_sampler_mean(self):
        out = run_core(CONFIG + """
const s = createHgmSearch(cfg); let total = 0; const n = 20000;
for (let i = 0; i < n; i++) total += s.betaSample(3, 7);
let small = 0; for (let i = 0; i < n; i++) small += s.betaSample(0.5, 0.5);
out = { mean: total / n, smallMean: small / n };""")
        self.assertAlmostEqual(out["mean"], 0.3, delta=0.01)
        self.assertAlmostEqual(out["smallMean"], 0.5, delta=0.02)

    def test_clade_evidence_aggregates_descendants_without_mutation(self):
        out = run_core(CONFIG + """
const s = createHgmSearch(cfg);
const root = s.addNode({ parent: null, key: 'FOUNDER', expandable: true });
s.recordMeasurement(root, { correct: true, speedup: 1, rewards: [1, 0] });
const child = s.addNode({ parent: root.id, key: 'h1', expandable: true });
s.recordMeasurement(child, { correct: true, speedup: 1.2, rewards: [1] });
const grandchild = s.addNode({ parent: child.id, key: 'h2', expandable: true });
s.recordMeasurement(grandchild, { correct: true, speedup: 1.3, rewards: [1, 1, 0] });
const first = s.cladeEvidence(root); const second = s.cladeEvidence(root);
out = { first, second, rootRewards: root.rewards, child: s.cladeEvidence(child) };""")
        self.assertEqual(out["first"], {"successes": 4, "trials": 6})
        self.assertEqual(out["second"], out["first"])           # upstream tree.py would grow here
        self.assertEqual(out["rootRewards"], [1, 0])
        self.assertEqual(out["child"], {"successes": 3, "trials": 4})

    def test_pseudo_cap_replaces_own_evidence_with_its_mean(self):
        out = run_core("""
const s = createHgmSearch({ alpha: 0.6, workers: 1, seed: 1, maxMeasurements: 1, nPseudo: 2, coolDown: false, beta: 1 });
const root = s.addNode({ parent: null, key: 'FOUNDER', expandable: true });
s.recordMeasurement(root, { correct: true, speedup: 1, rewards: [1, 1, 0, 0] });
out = s.cladeEvidence(root);""")
        self.assertEqual(out, {"successes": 1, "trials": 2})

    def test_expansion_prefers_productive_clades_and_skips_zero_utility_nodes(self):
        out = run_core(CONFIG + """
const s = createHgmSearch(cfg);
const root = s.addNode({ parent: null, key: 'FOUNDER', expandable: true });
s.recordMeasurement(root, { correct: true, speedup: 1, rewards: [0, 0, 0, 0] });
const good = s.addNode({ parent: root.id, key: 'good', expandable: true });
s.recordMeasurement(good, { correct: true, speedup: 1.3, rewards: new Array(20).fill(1) });
const dead = s.addNode({ parent: root.id, key: 'dead', expandable: true });
s.recordMeasurement(dead, { correct: true, speedup: 1.0, rewards: new Array(20).fill(0) });
const counts = {};
for (let i = 0; i < 400; i++) { const a = s.chooseAction({ canExpand: true });
  const k = a.kind === 'expand' ? a.parent.key : 'measure'; counts[k] = (counts[k] || 0) + 1; }
out = counts;""")
        self.assertNotIn("dead", out)            # mean utility 0: never a parent (HGM's filter)
        self.assertGreater(out.get("good", 0), out.get("FOUNDER", 0))

    def test_expand_or_measure_rule(self):
        out = run_core("""
const make = (maxMeasurements) => {
  const s = createHgmSearch({ alpha: 0.6, workers: 1, seed: 3, maxMeasurements, nPseudo: 10000, coolDown: false, beta: 1 });
  const root = s.addNode({ parent: null, key: 'FOUNDER', expandable: true });
  s.recordMeasurement(root, { correct: true, speedup: 1, rewards: [0] });
  return s; };
const fresh = make(1).chooseAction({ canExpand: true });
// Three children with one measurement each: 3^0.6 = 1.93 < 3 nodes, so HGM measures.
const s = make(2);
for (const key of ['h1', 'h2', 'h3']) { const n = s.addNode({ parent: 0, key, expandable: true, measurable: true, patch: '/p/' + key });
  s.recordMeasurement(n, { correct: true, speedup: 1.1, rewards: [1] }); n.measurements = 1; }
const measure = s.chooseAction({ canExpand: true });
const pending = s.chooseAction({ canExpand: true, pendingMeasures: new Set([1, 2, 3]) });
const exhausted = make(1);
for (const key of ['h1', 'h2', 'h3']) { const n = exhausted.addNode({ parent: 0, key, expandable: true, measurable: true, patch: '/p/' + key });
  exhausted.recordMeasurement(n, { correct: true, speedup: 1.1, rewards: [1] }); n.measurements = 1; }
const forced = exhausted.chooseAction({ canExpand: true });
const none = exhausted.chooseAction({ canExpand: false });
out = { fresh: fresh.kind, measure: measure.kind, pending: [pending.kind, pending.forced],
        forced: [forced.kind, forced.forced], none };""")
        self.assertEqual(out["fresh"], "expand")
        self.assertEqual(out["measure"], "measure")
        self.assertEqual(out["pending"], ["expand", True])
        self.assertEqual(out["forced"], ["expand", True])
        self.assertIsNone(out["none"])

    def test_cool_down_sharpens_selection(self):
        out = run_core("""
const counts = (coolDown) => {
  const s = createHgmSearch({ alpha: 0.6, workers: 1, seed: 5, maxMeasurements: 1, nPseudo: 10000, coolDown, beta: 1 });
  const root = s.addNode({ parent: null, key: 'FOUNDER', expandable: true });
  s.recordMeasurement(root, { correct: true, speedup: 1, rewards: [0, 1] });
  const a = s.addNode({ parent: 0, key: 'a', expandable: true });
  s.recordMeasurement(a, { correct: true, speedup: 1.2, rewards: [1, 1, 0] });
  const b = s.addNode({ parent: 0, key: 'b', expandable: true });
  s.recordMeasurement(b, { correct: true, speedup: 1.1, rewards: [1, 0, 0] });
  let picked = 0;
  for (let i = 0; i < 300; i++) { const x = s.chooseAction({ canExpand: true, progress: { used: 99, total: 100 } });
    if (x.kind === 'expand' && x.parent.key === 'a') picked++; }
  return picked; };
out = { plain: counts(false), cooled: counts(true) };""")
        self.assertGreater(out["cooled"], out["plain"])

    def test_select_uses_mean_verified_speedup_of_always_correct_nodes(self):
        out = run_core(CONFIG + """
const s = createHgmSearch(cfg);
s.addNode({ parent: null, key: 'FOUNDER', expandable: true });
const fast = s.addNode({ parent: 0, key: 'fast', patch: '/p/fast' });
s.recordMeasurement(fast, { correct: true, speedup: 1.6, rewards: [1] });
s.recordMeasurement(fast, { correct: false, speedup: 0, rewards: [0] });
const steady = s.addNode({ parent: 0, key: 'steady', patch: '/p/steady' });
s.recordMeasurement(steady, { correct: true, speedup: 1.3, rewards: [1] });
s.recordMeasurement(steady, { correct: true, speedup: 1.1, rewards: [1] });
const nopatch = s.addNode({ parent: 0, key: 'nopatch', patch: null });
s.recordMeasurement(nopatch, { correct: true, speedup: 2.0, rewards: [1] });
out = s.select().key;""")
        self.assertEqual(out, "steady")


class LaneTests(unittest.TestCase):
    def run_lane(self, args=None, **options):
        request = {"root": str(ROOT), "sources": {name: (ROOT / name).read_text() for name in JAVASCRIPT},
                   "entry": JAVASCRIPT[1], "args": {**BASE_ARGS, **(args or {})}, **options}
        result = subprocess.run([NODE, str(HARNESS)], input=json.dumps(request), text=True,
                                capture_output=True, env=SAFE_ENV, timeout=30, check=True)
        outcome = json.loads(result.stdout)
        self.assertEqual(outcome["trace"]["mockErrors"], [], "Incomplete mock, not a product failure")
        return outcome

    @staticmethod
    def labels(outcome):
        return [call["options"]["label"] for call in outcome["trace"]["agents"]]

    @staticmethod
    def prepared_parents(outcome):
        parents = {}
        for call in outcome["trace"]["agents"]:
            if call["options"]["label"] == "evo:prepare":
                workspace = re.search(r"'--workspace' '([^']+)'", call["prompt"]).group(1)
                key = workspace.split("/hgm/", 1)[1].split("/", 1)[0]
                parents[key] = re.search(r"'--parent' '([^']+)'", call["prompt"]).group(1)
        return parents

    def test_invalid_search_arguments_reject_before_agents(self):
        for args, message in (
            ({"evo_search": "hgm"}, "requires optimizer=evo"),
            ({"optimizer": "greedy", "evo_search": "hgm"}, "requires optimizer=evo"),
            ({**HGM, "evo_search": "mcts"}, "evo_search must be agent or hgm"),
            ({**HGM, "evo_search": ["hgm"]}, "evo_search must be agent or hgm"),
            ({**HGM, "hgm_alpha": 0}, "hgm_alpha"),
            ({**HGM, "hgm_alpha": "abc"}, "hgm_alpha"),
            ({**HGM, "hgm_workers": 1.5}, "hgm_workers"),
            ({**HGM, "hgm_seed": -1}, "hgm_seed"),
            ({**HGM, "hgm_max_measurements": 0}, "hgm_max_measurements"),
            ({**HGM, "hgm_reward": "best"}, "hgm_reward"),
            ({**HGM, "hgm_target": 1}, "hgm_target"),
            ({**HGM, "hgm_cool_down": "yes"}, "hgm_cool_down"),
        ):
            with self.subTest(args=args):
                outcome = self.run_lane(args)
                self.assertIsNotNone(outcome["error"])
                self.assertIn(message, outcome["error"]["message"])
                self.assertEqual(outcome["trace"]["agents"], [])

    def test_agent_search_is_the_unchanged_default(self):
        plain = self.run_lane({"optimizer": "evo", "evolution_source_paths": ["kernel.py"]})
        explicit = self.run_lane({"optimizer": "evo", "evo_search": " Agent ", "evolution_source_paths": ["kernel.py"]})
        self.assertIsNone(plain["error"])
        self.assertEqual(self.labels(plain), self.labels(explicit))
        self.assertEqual([call["prompt"] for call in plain["trace"]["agents"]],
                         [call["prompt"] for call in explicit["trace"]["agents"]])
        self.assertNotIn("hgm", plain["result"]["evolution"])

    def test_hgm_search_replaces_rounds_and_builds_an_archived_tree(self):
        outcome = self.run_lane({**HGM, "budget": 5, "hgm_workers": 2})
        self.assertIsNone(outcome["error"], outcome["error"])
        result = outcome["result"]
        labels = self.labels(outcome)
        self.assertEqual(labels.count("evo:init"), 1)
        self.assertEqual(labels.count("evo:prepare"), 5)
        self.assertEqual(labels.count("evo:record-batch"), 5)
        self.assertEqual([l for l in labels if l.startswith("tech_lead:plan ")],
                         ["tech_lead:plan h1", "tech_lead:plan h2", "tech_lead:plan h3",
                          "tech_lead:plan h4", "tech_lead:plan h5"])
        self.assertFalse(any(l.startswith(("integrate ", "commit r", "tech_lead:plan r")) for l in labels))
        self.assertIn("commit hgm", labels)
        self.assertIn("reprofile hgm", labels)
        self.assertEqual(labels.count("director:validate"), 1)
        planner = next(c for c in outcome["trace"]["agents"] if c["options"]["label"] == "tech_lead:plan h1")
        lineage = planner["options"]["schema"]["properties"]["directions"]["items"]["properties"]
        self.assertNotIn("parent_id", lineage)
        self.assertNotIn("donor_ids", lineage)
        self.assertIn("evo/roles/hgm_planner.md", planner["prompt"])
        self.assertNotIn("evo/roles/planner.md", planner["prompt"])

        hgm = result["evolution"]["hgm"]
        self.assertEqual(result["evolution"]["search"], "hgm")
        self.assertEqual(result["evolution"]["errors"], [])
        self.assertEqual(hgm["expansions"], 5)
        self.assertEqual(len(hgm["nodes"]), 6)
        self.assertTrue(hgm["committed"])
        self.assertEqual(result["budget_used"], 5)
        self.assertEqual(result["stopped_by"], "budget")
        parents = self.prepared_parents(outcome)
        self.assertEqual(parents["h1"], "FOUNDER")
        self.assertEqual(parents["h2"], "FOUNDER")
        tree = {node["node"]: node for node in hgm["nodes"]}
        for key, parent in parents.items():
            expected = "FOUNDER" if tree[key]["parent"] == "FOUNDER" else f"{tree[key]['parent']}-best"
            self.assertEqual(parent, expected)
            self.assertEqual(tree[key]["archive_entry"], f"{key}-best")
        record = next(c for c in outcome["trace"]["agents"] if c["options"]["label"] == "evo:record-batch")
        self.assertIn('"id":"h', record["prompt"])

    def test_hgm_is_deterministic_for_a_seed(self):
        args = {**HGM, "budget": 6, "hgm_workers": 3, "hgm_seed": 11}
        first, second = self.run_lane(args), self.run_lane(args)
        self.assertEqual(self.labels(first), self.labels(second))
        self.assertEqual(self.prepared_parents(first), self.prepared_parents(second))
        self.assertEqual(first["result"]["evolution"]["hgm"], second["result"]["evolution"]["hgm"])

    def test_rejected_or_unretained_children_are_never_parents(self):
        rejected = {"status": "verified", "correctness": "fail", "verified_geomean": 0.0}
        outcome = self.run_lane({**HGM, "budget": 4, "hgm_workers": 1},
                                replies={"verify h1": rejected, "verify h2": rejected,
                                         "verify h3": rejected, "verify h4": rejected})
        self.assertIsNone(outcome["error"], outcome["error"])
        self.assertEqual(set(self.prepared_parents(outcome).values()), {"FOUNDER"})
        hgm = outcome["result"]["evolution"]["hgm"]
        self.assertIsNone(hgm["selected"])
        self.assertFalse(hgm["committed"])
        self.assertNotIn("commit hgm", self.labels(outcome))
        self.assertEqual({node["status"] for node in hgm["nodes"][1:]}, {"rejected"})

        unretained = {"exit_code": 0, "stdout": json.dumps({"ok": True, "command": "record-batch",
                      "archive": "/fixture/eval/evolution_archive", "has_failures": True, "results": []}),
                      "stderr": ""}
        outcome = self.run_lane({**HGM, "budget": 4, "hgm_workers": 1}, replies={"evo:record-batch": unretained})
        self.assertIsNone(outcome["error"], outcome["error"])
        self.assertEqual(set(self.prepared_parents(outcome).values()), {"FOUNDER"})
        self.assertEqual({n["status"] for n in outcome["result"]["evolution"]["hgm"]["nodes"][1:]},
                         {"verified_not_retained"})

    def test_remeasurement_is_used_when_allowed(self):
        outcome = self.run_lane({**HGM, "budget": 4, "hgm_workers": 3, "hgm_max_measurements": 3})
        self.assertIsNone(outcome["error"], outcome["error"])
        labels = self.labels(outcome)
        remeasures = [l for l in labels if re.fullmatch(r"verify h\d+ m\d+", l)]
        self.assertTrue(remeasures, labels)
        self.assertEqual(outcome["result"]["evolution"]["hgm"]["remeasures"], len(remeasures))

    def test_evo_start_failure_falls_back_to_ordinary_rounds(self):
        outcome = self.run_lane({**HGM, "evolution_source_paths": ["../escape.py"]})
        self.assertIsNone(outcome["error"], outcome["error"])
        labels = self.labels(outcome)
        self.assertIn("tech_lead:plan r1", labels)
        self.assertFalse(any(re.fullmatch(r"tech_lead:plan h\d+", l) for l in labels))
        self.assertNotIn("hgm", outcome["result"]["evolution"])

    def test_dispatcher_forwards_hgm_to_the_lane(self):
        request = {"root": str(ROOT), "sources": {name: (ROOT / name).read_text() for name in JAVASCRIPT},
                   "entry": JAVASCRIPT[0], "args": {**BASE_ARGS, **HGM, "budget": 2}}
        result = subprocess.run([NODE, str(HARNESS)], input=json.dumps(request), text=True,
                                capture_output=True, env=SAFE_ENV, timeout=30, check=True)
        outcome = json.loads(result.stdout)
        self.assertIsNone(outcome["error"], outcome["error"])
        self.assertEqual(outcome["trace"]["workflows"][0]["args"]["evo_search"], "hgm")
        self.assertIn("tech_lead:plan h1", [c["options"]["label"] for c in outcome["trace"]["agents"]])

    def test_founder_is_baseline_and_threshold_controls_parent_eligibility(self):
        outcome = self.run_lane({**HGM, "budget": 3, "hgm_workers": 1})
        hgm = outcome["result"]["evolution"]["hgm"]
        self.assertEqual(hgm["config"]["threshold"], 1.02)
        self.assertEqual(hgm["nodes"][0]["utility"], "0/1")          # 1.0x baseline is not a success
        self.assertEqual(hgm["nodes"][1]["utility"], "1/1")          # fixture case speedup 1.25x

        strict = self.run_lane({**HGM, "budget": 3, "hgm_workers": 1, "hgm_threshold": "1.3"})
        self.assertIsNone(strict["error"], strict["error"])
        nodes = strict["result"]["evolution"]["hgm"]["nodes"]
        self.assertTrue(all(node["utility"] == "0/1" for node in nodes))
        self.assertEqual(set(self.prepared_parents(strict).values()), {"FOUNDER"})
        # Utility gates parents, not delivery: the fastest correct node is still committed.
        self.assertTrue(strict["result"]["evolution"]["hgm"]["committed"])

    def test_ratio_reward_uses_each_verified_case_and_clamps_at_the_target(self):
        case_speeds = [0.7, 1.3, 1.65]
        verification = {
            "status": "verified", "correctness": "pass", "verified_geomean": 1.1,
            "per_case": [{"name": f"case{i}", "speedup": s} for i, s in enumerate(case_speeds)],
        }
        outcome = self.run_lane({**HGM, "budget": 1, "hgm_reward": "ratio", "hgm_target": 1.6},
                                replies={"verify h1": verification})
        self.assertIsNone(outcome["error"], outcome["error"])
        nodes = outcome["result"]["evolution"]["hgm"]["nodes"]
        self.assertEqual(nodes[1]["utility"], "1.5/3")  # 0 + 0.5 + 1

    def test_e2e_entry_points_refuse_hgm(self):
        request = {"root": str(ROOT), "sources": {name: (ROOT / name).read_text() for name in JAVASCRIPT},
                   "entry": JAVASCRIPT[2], "args": {**BASE_ARGS, **HGM,
                                                    "workflow_dir": str(ROOT / "e2e_workflow")}}
        result = subprocess.run([NODE, str(HARNESS)], input=json.dumps(request), text=True,
                                capture_output=True, env=SAFE_ENV, timeout=30, check=True)
        outcome = json.loads(result.stdout)
        self.assertIn("not e2e_workflow", outcome["error"]["message"])
        self.assertEqual(outcome["trace"]["agents"], [])
        self.assertIn('raise ValueError("evo_search=hgm is supported by kernel_workflow.js/kernel_lane.js only, not E2E")',
                      (ROOT / "interface/run_e2e.py").read_text())


if __name__ == "__main__":
    unittest.main()
