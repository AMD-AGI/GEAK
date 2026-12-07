# HGM search over EVO lineages (`evo_search: "hgm"`)

Opt-in port of the [Huxley-Gödel Machine](https://github.com/metauto-ai/HGM)
scheduler (Wang et al., 2025) to one kernel lane. Plain `optimizer: "evo"` keeps
the agent-selected archive search; nothing changes unless `evo_search` is `hgm`.

To run the six-candidate threshold experiment, add these settings to the
kernel's workflow arguments. With warm start off and the default `min_improve`,
each correct case earns 1 at or above 1.02× its original baseline and 0 below.

```json
{
  "optimizer": "evo", "evo_search": "hgm", "warm_start": "off",
  "hgm_seed": 0, "hgm_workers": 3, "hgm_reward": "threshold", "budget": 6
}
```

The 24-candidate experiment used the same settings with `"hgm_reward": "ratio"`,
`"hgm_target": 1.6`, and `"budget": 24`. A correct case at 1.3× earns 0.5,
and one at 1.6× or faster earns 1. For a reward-only comparison, use the same
candidate budget in both runs.

Supported entry points: `kernel_workflow/kernel_workflow.js` (optimize/author
modes, forwarded unchanged) and `kernel_workflow/kernel_lane.js`. The E2E workflow
and `interface/run_e2e.py` reject `evo_search: "hgm"`; they do not forward it yet.

## What it does

The ordinary round loop (plan, parallel engineers, verify, integrate, promote) is
replaced by an HGM tree search. Setup, Analyze, Benchmark, Profile, Research,
WarmStart, Report, Director validation and KB write-back are unchanged.

| HGM (SWE-bench) | This implementation |
|---|---|
| node = coding-agent commit | node = EVO archive entry `hN-best`; root = `FOUNDER` |
| utility measurement = one task resolved or not | one verified case: reward(per-case speedup vs the frozen baseline) |
| expand = diagnose a failure + self-modify | TechLead plans ONE direction for the fixed parent (`roles/hgm_planner.md`); one engineer develops it from `EVO.prepare(parent)`; ordinary custody check and independent verifier |
| evaluate = run one more task | re-run the independent verifier on the node's frozen patch (`hgm_max_measurements` > 1) |
| parent ~ Thompson sampling on clade evidence | same: Beta(1+s, 1+f) over own (pseudo-capped) + all descendants' rewards, among the root and nodes with positive mean utility |
| expand iff `n^alpha >= nodes-1+pending` | same; `n` counts non-root utility measurements |
| `max_task_evals` | `budget` counts expansions (deep_explore costs `deep_cost`); re-measurements are capped per node |
| final agent | best mean verified primary speedup among always-correct nodes, committed once under `min_improve` |

CANONICAL stays the post-preparation FOUNDER for the whole search. Every node's
patch is a full diff from it, so any node can be reconstructed, re-measured or
committed. Donors and integration are disabled: the lineage is a tree. Children
whose source was not retained, or which failed correctness, are never parents.
A child without a verified candidate (honest below-floor result, rejected patch)
stays in the tree with zero utility so that it counts against its parent's
clade. Infrastructure failures (prepare/custody/no return) add no node and are
listed in `evolution.hgm.failures`; their budget is still spent.

## Parameters

| Argument | Default | Meaning |
|---|---|---|
| `hgm_workers` | 3 | actions per batch (engineers share GPUs through `gpu_lock` as in ordinary rounds) |
| `hgm_alpha` | 0.6 | expansion exponent |
| `hgm_seed` | 0 | PRNG seed; the run is reproducible for a seed and the same agent results |
| `hgm_reward` | `threshold` | `threshold`: 1 iff case speedup >= `hgm_threshold`; `ratio`: linear 0 at 1.0x to 1 at `hgm_target` |
| `hgm_threshold` | `(1+min_improve) × FOUNDER speedup` | success bar for `threshold` (1.02 without a warm start) |
| `hgm_target` | 2.0 | full-credit speedup for `ratio` |
| `hgm_max_measurements` | 1 | verifier runs per node; above 1 enables HGM's evaluate action |
| `hgm_n_pseudo` | 10000 | pseudo-descendant cap of a node's own evidence |
| `hgm_cool_down` / `hgm_beta` | false / 1.0 | HGM's decreasing-temperature schedule, driven by budget use |

The result's `evolution.search` is `hgm` and `evolution.hgm` contains the
configuration, every node (parent, archive entry, status, measurements, utility,
mean speedup), failures, the selected node and whether it was committed.

## Deliberate differences from the reference implementation

- **Batched, deterministic scheduling.** HGM runs threads asynchronously. The
  workflow host forbids clocks and `Math.random` because resume replays the
  script against cached agent results. Each batch therefore fills `hgm_workers`
  slots from the state at its start (counting pending expansions as HGM does),
  runs them in parallel and applies results in slot order, with a seeded
  mulberry32 PRNG and Marsaglia-Tsang Beta sampling. The cost is idle slots while
  the slowest action of a batch finishes.
- **Non-mutating clade evidence.** The reference `tree.py`
  `get_decendant_evals` returns the node's own `utility_measures` list and then
  extends it in place, so each selection appends descendant results to the node's
  own evidence. This port aggregates without mutation.
- **No idle stall.** When the rule asks for a measurement but nothing is
  measurable, the scheduler expands instead of returning without work.
- **Utility units are cases of one kernel**, not independent tasks, and a node
  is measured on all cases at creation (a verifier run measures every case). With
  few cases, the evaluate action mostly re-measures noisy nodes; most of the
  search value comes from clade-based parent selection.
- **Final delivery** uses the lane objective (verified speedup), not mean utility.

## Cost and limits

Each expansion uses a planner call, an engineer run and independent verification.
With six expansions and three workers, the first batch explores three children
of the founder. Its verified case rewards inform parent selection in the next
batch. Each node keeps its workspace under `EVAL_DIR/hgm/`.

CPU tests: `python3 -B -m unittest discover -s evo/tests -p test_hgm.py -v`. They
establish the scheduler and lane contracts with synthetic agents only; GPU
behaviour, real archive receipts and any benefit over the agent-selected search
need real runs with matched budgets.
