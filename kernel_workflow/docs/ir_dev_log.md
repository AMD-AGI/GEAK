# IR lane (Phase 1: Triton TTGIR) — dev log

Design: `kernel_workflow/docs/ir_lane_design.md`. Branch `geak_ir_asm_binary`.
Environment: container `avo-kernel-001` (root), ROCm 7.2, MI300X gfx942, Triton 3.6.0
(editable `/sgl-workspace/triton-custom`), torch 2.9.1. Only GPUs 0-3 are used.
Source: `PerfSkills-avo` @ 755bd79 (read-only).

## M1 — minimal IR backend + scripts in `kernel_workflow/ir/` (DONE)

What was done
- Copied from `PerfSkills-avo/ir-workflow/backend`: `geak_ir_preprocess.py geak_ir_harness.py
  capture_provider.py ir_probe.py ir_static_feedback.py ir2co/{__init__,triton_lower,hip_lower}.py`.
  No asm code copied: every script puts `kernel_workflow/asm/backend` on `PYTHONPATH`
  (`co2s.toolchain`, `realcap.session`, `geak_asm_harness` formal infra, `gpu_lock`, `diffverify` import-only).
  Not taken (non-goals): `semantic_rewrite.py`, `run_avo_ir.sh`, `config/`, `examples/`,
  `ir_build.sh`, `ir_profile.sh`, `ir_formal_retest.sh`, `ir_screening_evaluate.sh`, `ir_finalize.sh`,
  `schema/`, `ir_oracle_selection.md`.
- `geak_ir_harness.py` — one addition (design §3 "kernarg ABI checked by G1 / harness"):
  `kernarg_abi()` / `abi_mismatch()`; after re-lowering, a candidate whose kernel symbol, kernarg
  segment size or arg layout differs from `ref.co` fails with `GEAK_RESULT_INFRA_STATUS=abi_mismatch`
  before any GPU work. The triton_source / diff code paths stay in the file (unreachable from the
  entry scripts).
- `scripts/ir_verify.sh` (mirrors `asm_verify.sh`): `--build-only <out.co>` (re-lower + ABI gate + static
  feedback, no GPU; `GEAK_RESULT_BUILD_ROUTE=relower-triton`), `--correctness`, `--benchmark`,
  `--full-benchmark`, `--formal` (= correctness + paired-ABBA, 5 paired + 3 A/A blocks, fresh session id).
  Fails closed (`FAIL`, rc 2): no complete capture in meta / `GEAK_CAPTURE_DIR`; `GEAK_PERF_BACKEND`
  other than generated-persistent; `--exploratory` (the triton_source / diff oracles), `--perf-backend`,
  `--benchmark-protocol`/`paired-abba` (use `--formal`), `--profile`, `--emit-realcap-cmd`.
  `TRITON_ALWAYS_COMPILE=1`, capture symlinked into the generated harness.
- `scripts/ir_prepare_capture.sh`: unchanged interface; kerncap from `tools/kerncap/.venv`.
- `scripts/ir_preprocess.sh` = Setup steps 0–4 (same deviation as the ASM lane: deterministic script,
  the role only calls it): kerncap gate → capture source decided before any work (`--capture`,
  `$GEAK_CAPTURE_DIR`, `<task>/capture`, else `<task>/workload.json` → kerncap mode into
  `--capture-dest` / `<work>/../capture`; neither → abort) → `warmup()` under a throw-away
  `TRITON_CACHE_DIR` → capture binding via `ir_prepare_capture.sh` → specialization alignment
  (semantic sha equal → `aligned`; else `align_triton_specialization` from `--triton-cache` /
  `<task>/triton_cache` → `realigned`; still different → `GEAK_RESULT_INFRA_STATUS=oracle_capture_mismatch`,
  abort) → `meta.specialization_status` → generated-persistent harness build. Prints `GEAK_IR_*` and
  `GEAK_IR_BASELINE_FROZEN=1|0`.
- Knowledge: `ir_diagnostics.md ir_optimization.md ir_foundations.md ir_static_feedback_playbook.md
  ir_anti_patterns.yaml`, `skills/ir/SKILL.md` → `ir_skill.md`, `skills/ir/docs/{layout_pipeline_scheduling,
  gfx942_gfx950_gates}.md`. Edited only path references and the oracle paragraphs (kerncap only).
- Tests ported to `ir/backend/tests`: `test_capture_provider.py` (asm backend path; the
  `run_avo_ir.sh` config tests dropped), `test_relower_options.py`, `test_ir_probe.py`,
  `test_build_route.py`, `test_warmup_capture.py` verbatim; new `test_scripts_smoke.py` (wrapper syntax,
  every fail-closed path of `ir_verify.sh` / `ir_preprocess.sh`, harness contract incl.
  `oracle_capture_mismatch` and `abi_mismatch`).

Deviation: `tools/kerncap/ensure_kerncap.sh`
- The private venv linked `/opt/venv` site-packages with a plain path `.pth`, which does not execute that
  directory's own `.pth` files, so the editable `triton` (and `aiter`) were not importable from the
  kerncap venv python (the IR lane needs triton + kerncap in one interpreter). The link is now
  `import site; site.addsitedir('/opt/venv/lib/python3.10/site-packages')` (still appended after the
  private site-packages, so the private kerncap wins; `/opt/venv` has no kerncap `.pth`). It is
  (re)written on every non-`--check-only` run; `--check-only` reports a stale link as `KERNCAP_READY=0`.

Commands / results (T1)
```
bash tools/kerncap/ensure_kerncap.sh --check-only   # stale .pth → READY=0 (expected, before fix-up)
bash tools/kerncap/ensure_kerncap.sh                # → KERNCAP_READY=1 (rewrites the .pth)
bash tools/kerncap/ensure_kerncap.sh --check-only   # → KERNCAP_READY=1
cd /tmp && tools/kerncap/.venv/bin/python3 -c 'import kerncap, triton'   # kerncap from .venv, triton OK
env PATH=/opt/venv/bin:/usr/bin:/bin ROCM_PATH=/nonexistent bash tools/kerncap/ensure_kerncap.sh  # READY=0
cd kernel_workflow/ir/backend && PYTHONPATH=$PWD:$PWD/../../asm/backend \
   ../../../tools/kerncap/.venv/bin/python3 -m pytest tests -q   # 61 passed (0 skipped)
cd kernel_workflow/asm/backend && ../../../tools/kerncap/.venv/bin/python3 -m pytest tests -q  # 8 passed
```
