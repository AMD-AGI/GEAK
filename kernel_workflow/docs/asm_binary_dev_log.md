# ASM / Binary lane — Phase 1 dev log

Design: `kernel_workflow/docs/asm_binary_lane_design.md`. Branch `geak_ir_asm_binary`.
Environment: container `avo-kernel-001` (root), ROCm 7.2, MI300X gfx942. Only GPUs 0-3 are used.

## M1 — kerncap in `tools/kerncap` (DONE)

What was done
- Copied `PerfSkills-avo/asm-workflow/tools/kerncap` → `tools/kerncap` (C++ src, vendor, Python
  package, `share/pair_harness`, templates, tests, docs, skill), excluding the prebuilt
  `kerncap/bin/kerncap-replay*` (built by CMake at install time).
- Copied `docs/AVO_CAPTURE_SPECIFIC_HSACO_PAIR_HARNESS_DESIGN.md` and
  `docs/AVO_ASM_CORRECTNESS_PERF_BACKEND_DESIGN.md` → `tools/kerncap/docs/`.
- `pyproject.toml`: removed `extend = "../ruff.toml"`. Install uses `SETUPTOOLS_SCM_PRETEND_VERSION=0.1.0`.
- New `tools/kerncap/ensure_kerncap.sh`: deps (hipcc, cmake, `hsa.h`, rocprofiler-sdk) → install if
  needed → self-test (`kerncap --version`, `import kerncap.pair_harness`, `libkerncap.so` +
  `kerncap-replay` exist, `kerncap generate-pair-harness --help`, install origin == this dir) →
  `KERNCAP_PYTHON=...` + `KERNCAP_READY=1|0` (exit 0/1). `--check-only` never installs.

Deviation: private venv
- The container's shared `/opt/venv` already holds a kerncap installed by another, concurrently
  running agent from a *different* checkout (`/home/liuji/multilevel-avo-dev/...`; its
  `pair_harness.py`/`replay.cpp` differ). My first `pip install` overwrote it; I immediately
  reinstalled theirs from their path (checked byte-identical afterwards).
- `ensure_kerncap.sh` therefore installs into a private venv `tools/kerncap/.venv`
  (`--system-site-packages` + a `.pth` pointing at the base venv's site-packages for numpy/jinja2/
  click/...; `pip install --ignore-installed --no-deps` so the shared copy is never uninstalled).
  Consumers put `$KERNCAP_VENV/bin` first on `PATH`. The self-test also asserts kerncap resolves
  inside that venv. `.venv/` is git-ignored by `tools/kerncap/.gitignore`.

Commands / results (T1)
```
bash tools/kerncap/ensure_kerncap.sh              # → installing ... KERNCAP_READY=1 (≈10 s build)
bash tools/kerncap/ensure_kerncap.sh --check-only # → KERNCAP_READY=1
cd tools/kerncap && .venv/bin/python3 -m pytest tests/unit -q   # 224 passed
env PATH=/opt/venv/bin:/usr/bin:/bin ROCM_PATH=/nonexistent bash tools/kerncap/ensure_kerncap.sh
                                                  # → KERNCAP_READY=0, rc=1
```
