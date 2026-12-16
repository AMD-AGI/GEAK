# Writing kernels stage by stage (the StageAuthor phase)

Contract hands over a set of stage task directories (generated and self-tested by `stage_scaffold.py`; see section 8 of `layer_contract.md`).
StageAuthor writes one FlyDSL kernel per stage: a device function that Fuse can inline, plus a thin launcher that lets the stage unittest
drive it on its own. The goal is correct (L0) and efficient: there is no separate stage performance pass afterwards; the kernel handed in is the one Fuse
inlines, and whole-layer performance is pursued by Optimize after fusion. The efficiency requirement is written into each stage task directory by `stage_scaffold` (section 3).

StageAuthor reuses the upstream `kernel_lane.js` as is (`mode=author`, `target_language=flydsl`), **does not modify existing files in
`kernel_workflow/`**, and passes no extra performance parameters. Everything this phase adds lives in `kernel_workflow/layer/`:
how the problem is handed to the author, and how what it writes is accepted.

Related files: `layer_author.js` (the stage section: one `kernel_lane` per stage, then the gate), `scripts/stage_scaffold.py`,
`scripts/stage_gate.py` (new), `knowledge/stage_author_addendum.md`, `runtime/mk_runtime/`; reused:
`kernel_workflow/kernel_lane.js`, `roles/director.md`, `roles/author_engineer.md`.

## 1. Problems found during design (all resolved as described in this document)

The orchestration at design time already had StageAuthor: each stage opens one `kernel_lane` (`budget=stage_budget`, default 0);
a failed stage goes to `layer_architect` with PHASE=split to be split once more, and if it still fails the whole layer returns `stage_author_failed`.
Comparing `kernel_lane`'s author mode with the directories scaffold generates revealed the following problems:

| # | Problem | Evidence | Consequence |
|---|---|---|---|
| 1 | The author cannot see the shape rules | `kernel_lane.js` gives `HARNESS_ADDENDUM` only to benchmark / tech_lead / engineer / verify (`KB_INPUTS`), not to `author_engineer`'s inputs; with `budget=0`, tech_lead and engineer never run at all | Nobody enforces the device function, grid-independence, `mk_runtime` etc. rules in `stage_author_addendum.md` |
| 2 | Entry points do not match | The addendum says `kernel_src/stage_<id>.py`; scaffold's `candidate_bind` binds `kernel_src/mk_stage.py:run` | If the author follows the addendum, the unittest cannot call it |
| 3 | `kernel_src/` is wiped | Director author mode does `rm -rf workspace/kernel_src` | The `mk_stage.py` and `mk_runtime/` placed by scaffold are gone, and the author does not know it must rebuild `run` |
| 4 | The author's self-test may test the wrong directory | `author_engineer.md` tells it to run `cd $WORKSPACE && … python3 $TASK_DIR/unittest.py`; `mp_harness` looks for `kernel_src` relative to the directory containing `unittest.py` | It tests the default candidate in TASK_DIR (i.e. native), which always PASSes |
| 5 | The default candidate is native | Scaffold's `mk_stage.py:run` calls `mk_stage_native` | Writing `run` back to "call native" also PASSes, with speedup ≈ 1 |
| 6 | The candidate can call framework ops directly | `run(layer, **inputs)` receives the whole native layer | `layer.self_attn.o_proj(x)` also PASSes |
| 7 | tp=1 stages get the wrong GPUs | JS: `tp > 1 ? LEADERS : ALL_GPUS`; but a stage's `meta.tp` is the layer's tp (every stage runs at the layer's TP), and `tp_group_lock.group_for` only accepts group leaders | Locking a non-leader gives `GPU_GROUP: FAIL` |
| 8 | The success criterion is too loose | JS: `authored !== false && eval_dir && !author_failed`; a `validation_status` of `flagged` (not re-verified) also counts as passing | No independent re-verification; a wrong kernel can get into Fuse |
| 9 | op_spec comes from an agent | JS passes `stage.op_spec`, written ad hoc by the Contract agent | May be inconsistent with stages.json / `STAGE_IO` |

Problems 1–3 determine whether the author can write it correctly, 4–6 and 8 determine whether a wrong result gets caught, and 7 and 9 are wiring issues.

## 2. Flow

```mermaid
flowchart TD
    A["Contract finish: stage directories built + smoke<br/>each stage has op_spec.json, AUTHORING.md"] --> B["authorStage: kernel_lane mode=author flydsl<br/>op_spec = the stage directory's op_spec.json<br/>gpu_ids = group leader (stages with tp>1: a whole group, job_gpu_ids)"]
    B --> C["director: copy the stage directory as workspace, wipe kernel_src/"]
    C --> D["author_engineer: read OP_SPEC → AUTHORING.md<br/>write kernel_src/stage_&lt;id&gt;.py + mk_stage.py:run<br/>run unittest in the workspace until PASS, commit"]
    D --> E["Benchmark / Profile / Report / Validate (kernel_lane as is)"]
    E --> F{"stage_gate.py check (started by JS, runs a single command)<br/>oracle untouched, static shape checks,<br/>native-forbidden rerun PASS, hollowed device function must FAIL"}
    F -- pass --> G["STAGES[] → Fuse"]
    F -- fail --> R["refine (stage_refines times, default 2)<br/>open another lane on the same stage; task carries the previous workspace and failure reason"]
    R -- still fails --> H["layer_architect PHASE=split (once)<br/>build/smoke --stages new stages → author + refine + gate for each piece"]
    R -- pass --> G
    H -- still fails --> X["recorded in failed_stages; other stages kept<br/>the layer returns stage_author_partial, does not enter Fuse"]
```

## 3. How the problem is handed to the author

With `kernel_lane` unchanged, only two things reliably reach `author_engineer`: `OP_SPEC` (inserted verbatim into its prompt) and the task directory itself
(it is told to read the unittest first). So both are used:

### 3.1 `op_spec.json` (generated by scaffold, returned by finish, passed directly by JS)

Example (shapes are illustrative):

```json
{
  "op_kind": "mk_stage",
  "stage": "o_proj_ar", "layer_kind": "full_attn_dense", "tp": 4, "layer_tp": 4,
  "authoring": "<stage directory>/AUTHORING.md",
  "entry": "kernel_src/mk_stage.py:run",
  "device_function": "kernel_src/stage_o_proj_ar.py:stage_o_proj_ar",
  "inputs":  [{"name": "attn", "shape": "[w, 1024]", "dtype": "bfloat16", "rank": "own"}],
  "outputs": [{"name": "out",  "shape": "[w, 4096]", "dtype": "bfloat16", "tol": 0.01563}],
  "weights": ["self_attn.o_proj.weight"],
  "widths": [1, 2, 4, 8],
  "dtype": "bf16", "regime": "decode", "cuda_graph_safe": true,
  "description": "One stage of a whole-layer (L4) decode monokernel. Write a correct AND efficient FlyDSL kernel ...",
  "rules": ["Read the authoring file first", "Run python3 unittest.py in WORKSPACE, not the one in TASK_DIR", "...",
            "Correct and efficient (...): no stage performance pass follows."]
}
```

- The content is taken from this stage's entry in `stages.json` (inputs/outputs, `tp`, weights, bounds) and from the layer's `meta` (widths, regime), without being relayed by an agent,
  which resolves problem 9. `rules` summarizes the most important points of AUTHORING.md, in case the author does not read the file.
- `description` is the L4 efficiency requirement (consistent with the "Efficiency" section of AUTHORING.md): a correct and efficient kernel is wanted, not the simplest
  correct implementation; no stage performance pass follows; read how the native kernel does it first, then port it; efficiency does not relax correctness or the shape rules. The upstream
  `author_engineer` cannot see `HARNESS_ADDENDUM`, only `OP_SPEC` and the task directory, so the requirement is written in those two places.
- `cuda_graph_safe: true` makes `kernel_lane` turn on its existing `REQUIRE_GRAPH_CAPTURE`.
- finish's `stages[]` gains an `op_spec` field; JS uses it to replace the `op_spec` returned by the agent.

### 3.2 `AUTHORING.md` (generated by scaffold, pinned, copied along with the workspace)

Applies the rules of `stage_author_addendum.md` to this stage's concrete names. The addendum itself is kept as the general description (it still reaches benchmark / verify via
`HARNESS_ADDENDUM`); the two have the same content, and AUTHORING.md is generated by scaffold from the same template. Key points:

1. **The two files to write** (section 4): `kernel_src/stage_<id>.py` (device function + launcher) and `kernel_src/mk_stage.py`
   (`run`; the signature, output order, and each output's dtype / shape are hard-coded in the file).
2. **How to run**: `cd $WORKSPACE && bash $GPU_LOCK <leader> python3 unittest.py`. Do not run `TASK_DIR/unittest.py`
   (problem 4): that tests TASK_DIR's own `kernel_src/`.
3. **How to read the results**: the `CORRECTNESS` error is err / tol, passing at ≤ 1; each output is judged separately, and outputs with `max_abs: 0` report the number of differing elements;
   `BASELINE_NOISE` is native's own err / tol (< 1 at smoke). The reference is float64, not native, so there is no need to match native's rounding.
4. **What is forbidden** (checked by the gate, section 5): importing `mk_stage_native` / `ref_stages` / vllm / sglang / aiter / triton;
   calling `layer`'s submodules or methods (only reading weight tensors and their `data_ptr/stride/shape/dtype` is allowed); using torch for computation
   (only allocations and views such as `empty` / `empty_like` / `zeros` are allowed); modifying `kernel_src/mk_runtime/`.
5. **TP stages** (`tp > 1`): cross-rank communication goes only through `mk_runtime` (`host.PeerGroup` + `device.mailbox_* / wait_until / rank_barrier`);
   build the `PeerGroup` on the first call (still inside the eager case, not during graph capture) and cache it by `data_ptr`; every wait has a deadline.
   The (absolute) source path of `mk_runtime` is written in the file; the author copies it into `kernel_src/mk_runtime/` itself.
6. **grid**: the launcher's workgroup count defaults to the CU count, but when the environment variable `MK_STAGE_BLOCKS` is non-empty it must be used (the gate reruns with 1 and 7).
7. **Efficiency (L4: correct and efficient)**: speed uses this stage's native op sequence as the denominator (`GEAK_GEOMEAN_SPEEDUP` = native time / your time);
   look at the unittest's `case ...` lines (graph replay of the launcher, cache flushed between samples), with decode widths as the primary focus; first read the native kernel's
   (the "How the framework computes it" section) data layout, work partitioning, vector width, and use of matrix cores, then port them to FlyDSL;
   efficiency does not relax correctness or the rules above.

### 3.3 The default candidate becomes a stub (resolves problems 4 and 5)

The `kernel_src/mk_stage.py:run` generated by scaffold now does `raise NotImplementedError("see AUTHORING.md")`. The native candidate used by smoke
is instead provided by a `_smoke/<id>_native/` copy (the same approach as the existing `_smoke/<id>_wrong/`). As a result:

- anyone running the unittest on TASK_DIR gets FAIL instead of a false PASS;
- if Fuse / Optimize in section 6 mistakenly use the stage directory itself, they will not get the native implementation either.

The smoke criteria are unchanged (native PASS and 0.9–1.1; wrong candidate FAIL); only both candidates now live in copies.

## 4. Artifact shape

```
workspace/kernel_src/
  stage_<id>.py        def stage_<id>(ctx, *, tid, bid, n_blocks, <i64 addresses of inputs/outputs/weights>, ...)  # device function
                       @flyc.kernel + @flyc.jit launcher: one func.__name__ per width
  mk_stage.py          def run(layer, **inputs) -> tuple: get weight addresses, allocate outputs, call the launcher
  mk_runtime/          (only when tp > 1) a verbatim copy of mk_runtime
```

- The device function is an ordinary Python function that emits IR inside `@flyc.kernel`; it is correct for any `n_blocks >= 1` and any subset of `bid`
  (grid-stride loop), because Fuse gives it only a portion of the CUs.
- `run` has no data-dependent host control flow (no `.item()`, no synchronization, no data-dependent allocation), so it can be captured by a CUDA graph.
- Weights are read in place; a one-off reordered copy may only be built on the first call, cached by `data_ptr`, with its byte count reported in notes.
- Outputs are allocated by `run` (`torch.empty`); stages with in-place outputs (such as post_norm's fused add) write back into the input tensor.

## 5. Acceptance: `stage_gate.py check`

kernel_lane's `validation_status` only says that its own Validate ran. StageAuthor's verdict comes from a script, which JS starts with
`runOnce` (the same single-command agent as `contract_finish`):

```
python3 stage_gate.py check --task <stage directory> --workspace <lane eval_dir>/workspace --out <exp_root>/gate.json
```

Checks run in order; if one fails, the subsequent GPU checks are not run:

| Check | How | Guards against |
|---|---|---|
| oracle untouched | The set of files in the workspace outside `kernel_src/`, and their bytes, match the stage directory; `meta.integrity` verification passes | Modifying unittest / meta / cases |
| File shape | `kernel_src/mk_stage.py` defines `run`; `kernel_src/stage_<id>.py` defines `stage_<id>` and has `@flyc.kernel`; `mk_runtime/`, if present, matches `runtime/mk_runtime` file by file by sha | Problems 2 and 3; private edits to the runtime |
| Static bans | AST check on `kernel_src/*.py` (excluding `mk_runtime/`): banned imports; `torch.*` only allows allocation / view / dtype / device calls; no `@` operator; tensor compute methods (`matmul` `sum` `softmax` `float` `to` `copy_` …) do not appear; calls rooted at `layer` may only fetch weight tensors | Direct forms of problems 5 and 6 |
| Native-forbidden rerun | In a copy of the workspace, with `MK_STAGE_FORBID_NATIVE=1` and a fresh `FLYDSL_RUNTIME_CACHE_DIR`, run the full `unittest.py` under the GPU lock: must give `CORRECTNESS: PASS`; record the speedup | Indirect forms of problem 5: the generated `mk_stage_native.py` raises on every `NATIVE` entry when on the candidate leg (the first `PYTHONPATH` entry is not `baseline_overlay`) and this variable is 1 |
| Hollowed device function | In the same copy, replace the body of `stage_<id>` with an empty one (AST rewrite), fresh cache directory, run `--correctness`: must FAIL | Outputs not computed by the device function (e.g. hidden outside the launcher, or using a torch form the static check missed) |
| Grid independence | Run `--correctness` once each with `MK_STAGE_BLOCKS=1` and `=7`: must PASS | Correct only with a full grid |

Output `gate.json`: `ok`, per-check results, speedup, log paths; stderr prints `STAGE_GATE: PASS|FAIL`.
Preflight (K3): a non-decode case in the stage directory or its layer task (`ut_manifest.json` regime, `freeze_spec.json`
`kf.cases[].step_type`) is a `decode_only:` problem before any leg; the layer task's `kf.excluded_step_types` is copied to
`excluded_step_types` when non-empty (informational).

- There is no speed threshold and no stage performance pass; speed is only recorded. A speedup < 0.05 is written into warnings for Fuse / Optimize to consult.
- The hollowing check is dynamic evidence that "the output really comes from the device function", and is more reliable than the static rules; the static rules only block obvious forms and give the author early feedback.
- The grid check relies on the launcher honoring `MK_STAGE_BLOCKS`; deliberate circumvention cannot be detected, but it will surface again when Fuse allocates CUs per `cu_plan`.
- Each gate runs the unittest about 4 times: about 2–4 minutes for one dense stage.

## 6. GPUs and concurrency

- All stages run at the layer's TP. The `tp` field only indicates whether the stage does a cross-rank reduction. Stages with `tp` ≤ 1: `gpu_ids` is the group leader
  (problem 7), and the unittest extends the lease to the rest of the group itself via `tp_group_lock`. Stages with `tp` > 1 (with an all-reduce): `gpu_ids` =
  `job_gpu_ids` = a whole group (assigned round-robin when there are several groups); each lane command leases the whole group at once with `group:<ids>`, and `tp_group_lock` lets it through as is
  (stage tasks do not declare `required_gpu_count`, so just giving the whole group as a card pool would lease a single non-leader card).
- `stage_parallel` (default 4) limits the number of lanes open at once. With only one TP group, every lane's unittest queues on the same GPU lock,
  and only the agents' thinking time runs in parallel; with several groups, `gpu_lock` spreads lanes across different leaders / groups.
- The gate uses `gpu_lock` / `gpu_pool` / `tp_groups` from the layer task's `freeze_spec.json`; the environment variables `GPU_LOCK` / `GPU_POOL` /
  `MK_TP_GROUPS` take precedence (the same `_lock_cmd` as smoke).
- The gate's GPU legs run back to back within **one** whole-group lease: `gpu_lock.sh <leader> tp_group_lock.py --task <layer task> --
  stage_gate.py legs ...` (`MK_STAGE_GATE_HELD=1`, so the inner legs do not take the lock again; when mp_harness sees that `HIP_VISIBLE_DEVICES`
  is already the whole group it does not extend the lease). Previously each leg queued separately: in task C (2026-11-12, 4 lanes sharing 0+1+2+3), the first 5 legs of `qkv_proj`'s gate
  finished in 9 minutes, but the remaining legs waited on GPU 0 for 4×1200 s and still did not get the lock. When the whole-group lease cannot be obtained (after retrying
  `LOCK_TRIES` times), it records `no_verdict: gate: GPU lock wait timed out for the TP group ...`, with the log in
  `gate_work/hold.log`. The cost is that lane benchmarks must wait while the gate runs (about 10 minutes).

## 7. JS changes

- `authorStage`: `op_spec` uses the stage `op_spec` returned by finish; `gpu_ids: LEADERS` (when `tp` > 1, a whole group plus
  `job_gpu_ids`; see section 6); the gate runs after the lane returns;
  `ok = gate.ok`. The return value includes `gate`.
- Each item of `STAGES[]` is `{id, task_dir, eval_dir, workspace, final_patch, validation_status, speedup, entry,
  device_function, gate_warnings, tries}`, for use by Fuse: `speedup` comes from stage_gate (from the lane when there is no gate),
  `gate_warnings` is the gate's warnings, and `tries` is the number of author attempts. There is no `gate` field; the gate report is at
  `<exp_root>/gate.json` (`exp_root` = `<EXP_ROOT>/stages/<kind>/<stage>[_split<i>][_refine<i>]`).
- New stages after a split go down the same path (author + gate).
- With `stop_after=stageauthor`, each stage in the return value carries the fields above (the gate's speedup and warnings); the gate's full verdict
  (ok / problems) is read from `<exp_root>/gate.json`.
- JS tests: author succeeds and the gate passes; author succeeds but the gate fails (→ refine → split); still failing after split (→ `stage_author_partial`,
  passing stages kept); refine carries the previous workspace and reason; `stage_refines=0`; `stage_ids`;
  `gpu_ids` (leader, or a whole group + `job_gpu_ids` when tp>1); `op_spec` taken from finish.

## 8. What is not changed

- All of `kernel_workflow/` (`kernel_lane.js`, director, author_engineer, `gpu_lock.sh`), and e2e's vendored files.
- `mp_harness.py`, `cases_vllm.py`, `layer_compare.py` (frozen layer tasks vendor them).
- The stage correctness criteria (section 8.3) and the smoke criteria.

## 9. Test plan (GPUs 4–7)

Using the dense contract copy left over from Contract testing (`_scaffold_test`, 3 stages with `STAGE_IO`), rebuild + smoke with the new scaffold in a new
STAGE_DIR_ROOT, with environment `GPU_POOL=4`, `MK_TP_GROUPS=4+5+6+7`. Do not touch the Contract that is currently running (GPUs 0–3).

1. **Unit tests (CPU)**: op_spec / AUTHORING generation, the stub candidate, the `_smoke/<id>_native` copy; the gate's oracle comparison, shape checks,
   static ban rules (several positive and negative examples each), and the AST hollowing rewrite.
2. **Gate negative controls (GPU)**: hand-prepare four candidates on input_norm, and the gate must catch each: calling `mk_stage_native` (caught by the native-forbidden rerun),
   calling `layer.input_layernorm` (caught statically), torch computation (caught statically), modifying `meta.json` (caught by the oracle check).
3. **input_norm** (tp=1, single output): run `kernel_lane mode=author flydsl budget=0` directly, then the gate. See whether the author can read
   AUTHORING.md, self-test in the workspace, and write a kernel that passes the hollowing and grid checks.
4. **post_norm** (in-place fused add, two outputs).
5. **o_proj_ar** (tp=4, in-kernel all-reduce): the first real use of `mk_runtime.PeerGroup` and mailboxes. This is the riskiest item of this phase;
   on failure, first confirm whether the runtime can build the group under the stage harness's multiprocess setup (`torch.distributed` is already initialized by `DecoderCases`).
6. JS mock tests (section 7).

## 10. Risks and open questions

- **Author capability**: whether a `budget=0` lane can write a FlyDSL device function for a GEMM-type stage from scratch (it cannot use aiter's
  `flydsl_hgemm`, because that cannot be inlined). Look at input_norm / post_norm first, then o_proj_ar; if GEMM-type stages generally cannot be written,
  consider providing FlyDSL GEMM / reduction building blocks (in device function form) alongside `mk_runtime`, rather than relaxing the rules.
- **kernel_lane overhead with budget=0**: Analyze / Benchmark / Profile / Report / Validate still run, so each lane has a fixed number of
  agent calls. Decide whether it is worth it after measurement.
- **False positives from the static rules**: the list of tensor methods may block legitimate view operations; adjust based on measurement. The principle is to document exemptions in notes rather than allow compute methods.
- **How the native-forbidden trap identifies the leg** depends on the first `PYTHONPATH` entry. During implementation, confirm on GPU the first entry of each leg; if that is unreliable, have the gate
  delete the `mk_stage_native` entry from the candidate overlay in the copy instead.

## 11. Status

| Item | Status |
|---|---|
| This design | Written (this document) |
| scaffold: `op_spec.json` (including the efficiency requirement `description`), `AUTHORING.md` (including the "Efficiency" section), stub candidate, `_smoke/<id>_native`, `mk_stage_native` trap; finish returns `op_spec` | Implemented (`tests/test_stage_scaffold.py`) |
| `stage_gate.py` and unit tests | Implemented (`tests/test_stage_gate.py`); template prefill (`stage_templates.py fill`) and a stage-level KV write check were added later |
| Align `stage_author_addendum.md` with the AUTHORING template | Done |
| JS: `authorStage` wired to the gate, leader, op_spec; refine / split / no_verdict (section 12); JS tests | Implemented |
| GPU testing | Used on full MiMo runs (vLLM, SGLang): SGLang full_moe passed stage_gate on 9/9 stages and entered Fuse. SGLang support is experimental (the reproduction gate for text input at Freeze is marginal; see kernel-ut's `references/layer-ut.md`); vLLM is authoritative |

## 12. refine, no-verdict handling, and pilots (`stage_refines`, `stage_ids`)

- **refine**: when a stage's lane fails to write a kernel or stage_gate fails, first open another lane on the same stage, up to `stage_refines`
  times (default 2). `kernel_lane` is unchanged; author_engineer can only see OP_SPEC (and the task directory), not the lane's `task`, so feedback goes in
  OP_SPEC: `op_spec.refine = {attempt, previous_workspace, gate_report, failure}` (the previous workspace
  `<eval_dir>/workspace`, the gate report `<exp_root>/gate.json`, and the reason the previous attempt failed: the lane's validation_status / notes, or the gate's
  problems), and a REFINE rule is added to `rules`: start from that code, and do not loosen the checks. A `REFINE i/N` section with the same content is also appended to the end of the lane's
  `task`, for the lane's other roles. Each refine has its own `exp_root` (`<stage>_refine<i>`) and gate label
  (`stage_gate:<kind>:<stage>:refine<i>`). Only when all refines fail is the stage split; each piece produced by a split likewise goes through author + refine.
- **No verdict is not a failure**: when a leg never gets the GPU lock (the leader in `gpu_lock.sh`, or the remaining members in `tp_group_lock`),
  or can never open a peer's IPC handle (`hipIpcOpenMemHandle: invalid device pointer`; `stage_scaffold._run` already retries
  `LOCK_TRIES` times), stage_gate stops at that leg and returns `no_verdict: true`, with problems containing only
  one entry `no_verdict: <leg>: ...`; the hollow leg is the same (otherwise a hollow leg that could not get the lock would be treated as "already failed" and let through). JS reruns the gate on the same
  workspace, up to `gate_lock_retries` times (default 2, label gets `:lock<k>`); if there is still no verdict, it does not refine or split, but
  records the stage in `failed_stages` (`no_verdict: true`), to be redone on resume. fuse_gate (including census and L0) and Optimize's walkback work the same way:
  this does not count against `fuse_gate_fixes`, and walkback stops when it hits a state with no verdict, rather than walking back to an older state. The pilot `mimo_tp4_sk_fuse_20261110_080946`'s
  `o_proj` is exactly such a case: four stage lanes ran in parallel sharing one TP group, the gate waited 4 × 1200 s, and it was treated as "not correct" and sent to refine.
  Among the failed gates in task C (`mimo_tp4_20261108_174500`), `mlp` and `o_proj_refine1` were due to foreign load on the GPU, and
  `post_norm_refine1`, `o_proj_refine2`, `o_proj_ar_split1` were IPC handle open failures; none were the candidate's fault.
  Note that mp_harness only reports the lowest-numbered failing rank, which is not necessarily the one that died first; mp_harness.py is pinned byte for byte in the frozen
  layer task, so changing it requires re-vendoring + re-pinning before verify_freeze passes for existing EVAL_DIRs.
- **No hard failure for the layer**: if some stages still fail after split, each is recorded in `failed_stages` (`id`, `tries`, `reason`, `split_into`,
  `split_authored`), and the other stages are still written and kept in `stages`. Fuse needs all stages, so the layer returns
  `stage_author_partial` and does not enter Fuse; the workspaces of passing stages all remain on disk. Stage results are ordered as in the contract,
  with split pieces placed at the original stage's position.
- **Pilots**: `stage_ids=a,b` writes only those stages (requires `stop_after=stageauthor`, otherwise an error; an id not in the contract makes the layer
  return `stage_author_failed`). Combined with `start_from=stageauthor`, this lets you test success rate and time on just a few representative stages.
