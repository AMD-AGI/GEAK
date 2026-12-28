# framework_views: version-labelled readers of framework internals (examples, not dependencies)

Fixed code (judges, `runtime/mk_runtime`, op_templates device code, prepare_direct) reads only framework-neutral
records. What a framework calls things lives here, one directory per framework version an example was written for
(`<framework>_v<version>/`). An agent copies the nearest one into the workspace and adapts it to the installed
version, following the skill reference named in the file; the unchanged judges verify the result.

| file | neutral record | consumer | skill reference |
|---|---|---|---|
| `sglang_v0_5_23/step_view.py`, `vllm_v0_32/step_view.py` | `mk.step_view/1` | `mk_runtime.step.step_of` (adapter, per call) | `skills/layer-direct/references/step_view.md` |

Rules: no framework import at module level; read metadata only; a missing field is a stated `problem`, never a guess.
CPU checks: `runtime/tests/test_step_view.py` (differential against the pre-MKSLIM runtime + drift cases).

## MKHAND1: context view and model-build recipes

- `step_view.py` also has `context_of(...) -> mk.context_view/1` (`{ctx, ctx_bound, problem, source}`,
  `runtime/mk_runtime/claims.py`): `ctx` = the step's largest post-step seq_len (MKCTX1: cached tokens + 1 decode /
  + Q verify), from CPU-resident values only (never a device tensor: no sync); `ctx_bound` = the deployment's largest
  one (a server never computes a step at its flag M: vLLM / SGLang decode M - 1; an SGLang verify step: the
  req_to_token row width). Harness and server run with M = max_context + 1. Copy it with `view_of` into
  `kernel_src/mk_step_view.py`.
- `<fw>_<label>/model_build.py` (+ `cpu_patches.py`; shared `model_build_lib.py`, `vllm_model_build.py`,
  `sglang_model_build.py`): the hand-back gate's model build -- the framework's real model class on the meta device
  on the CPU (GPUs hidden; the import-time device queries patched in the recipe's process only), after the hand-back's
  declared bind, plus the draft model; prints `MK_MODEL_BUILD {json}`. `matches(name, version)` selects it by the
  frozen framework version (exact versions only; another version = a new recipe, checked the way the mkhand1 probes
  did: $T/scratch/mkmtp/hand1/probe/*/REPORT.md). Pinned in the judge manifest.

## MKCA4: SGLang ca4bedfffa (`sglang_ca4bedfffa/`, rows T07V / T07M / the GLM-5.3 drafter)

- `step_view.py`: `view_of` byte for byte the 0.5.23 one (the names were re-read in ca4). `context_of`: same `ctx`
  (decode max(seq_lens_cpu), verify + Q); `ctx_bound` = the `req_to_token` row width (context length + the spec
  headroom, `allocation_sizing.get_req_to_token_extra_context_len`) for every verify batch AND every decode batch that
  does not positively run without speculative decoding (`spec_algorithm.is_none()`): with EAGLE / MTP a request's
  prefix can pass `--context-length` (verify reach, overlap lag). Without speculative decoding: context length - 1.
  ca4's `ForwardBatch` has no `req_to_token_pool`: the reader asks the published forward context
  (`forward_context.get_req_to_token_pool()`); none published -> no bound (a capture refuses). So a ca4 EAGLE
  deployment runs the kernel in graphs iff `--context-length` + headroom <= max_context (T07: page 64, Q 6 ->
  headroom 75 -> `--context-length N - 75`); the gate warns otherwise (`model_build_warnings`, `verify_row_width`).
- `model_build.py` (+ `cpu_patches.py`): ca4 moved the device helpers, so the build is in the recipe (not
  `sglang_model_build.build`); no `--device cpu` (ca4 picks the rope implementation by device); the NextN draft is
  built like the EAGLE worker builds it (`ModelConfig.from_server_args(..., is_draft_model=True)` inside
  `draft_model_build_scope`); reports `verify_row_width`. Evidence: $T/scratch/mkmtp/ca4/ (CA4_REPORT.md).
