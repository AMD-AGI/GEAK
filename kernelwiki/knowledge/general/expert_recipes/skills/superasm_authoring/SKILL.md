---
id: superasm_authoring
title: "Author superasm (ROCm Super Assembler) kernels on gfx942: build, launch, and gate every build with the superasm_check static checker"
kind: expert_skill
scope: kernel
match:
  operator: '*'
  arch_class: ['*']
  gens: [gfx942]
  dtypes: ['*']
  regimes: ['*']
  from_backend: [hip, triton, gluon, flydsl, asm, superasm]
  to_backend: superasm
expects:
  parity: required
validation:
  status: draft
  last_verified: ""
  gpu: ""
  model: ""
  measured: {isolated: "", e2e_pct: "", parity: ""}
  artifact: ""
role: advisory_prior
supersedes: []
---

## When to use
- The kernel is written, or will be written, in **superasm** (ROCm Super Assembler, import `superasm`): a Python
  builder that emits gfx942 instructions one by one. Typical entries: translating a HIP / Triton / Gluon / FlyDSL
  kernel or an AITER `.co` to superasm, or optimizing an existing superasm kernel.
- The last 10–50 % over a compiled kernel needs instruction-level control (waits, DPP, MFMA issue, register numbers),
  or a small bandwidth/latency-bound kernel is dominated by launch geometry and memory instructions.
- Not for gfx950 / CDNA4: the authoring pages apply, but this skill's checker and its hazard tables are gfx942 only
  and refuse other targets.

Background: [overview](../../../backend/superasm/overview.md), [authoring](../../../backend/superasm/authoring.md),
[pitfalls](../../../backend/superasm/pitfalls.md), [verification](../../../backend/superasm/verification.md).

## Procedure
1. **Set up.** Install superasm from a pinned SuperAssembler release into the interpreter that will build:
   `pip install "<SuperAssembler checkout>[rtc]"` (Python >= 3.12). Never vendor or path-hack it. Use the task's own
   build/launch scripts when it has them; they are authoritative.
2. **Pick the runtime mode.**
   - Task Python >= 3.12: build and launch **in process** with `superasm.rtc.build_utils.build_kernel_func(builder,
     arch="gfx942", **params)` → `(Module, Function)`; call the `Function` with grid, block, kernargs and
     `stream=` the framework's current stream.
   - Older task Python: build the `.co` in a **separate 3.12 interpreter** named by an env var (`SUPERASM_PYTHON`, or
     whatever the task's build script reads), write `<stem>.co`, `<stem>.s` and the kernarg layout, and load the
     `.co` with `hipModuleLoadData` / `hipModuleLaunchKernel` (ctypes) on the current stream.
3. **Author.** Start from the skeleton in [authoring](../../../backend/superasm/authoring.md): ABI registers first,
   kernargs through `ld_*`/`arg_*`, explicit `s_waitcnt`, explicit `s_nop`, LDS size covering every phase. Copy the
   source kernel's numeric recipe (float mode, contraction, division sequence) when the oracle wants bit-exactness.
4. **Build and write the assembly.** `kf = builder(**params)`; `str(kf)` → `build/<stem>.s` (the in-process path can
   write it too; it costs nothing). Never build with `python -O`: superasm's own checks are assertions.
5. **Run the checker before every measurement** (CPU, about 0.1 s per kernel):
   ```bash
   cd <this skill>/scripts
   python3 -m superasm_check check build/<stem>.s            # or the .co; exit 1 = errors
   ```
   - **`error` must be fixed** before the kernel is timed or committed. Each was verified by LLVM and/or reproduced on
     MI300X; on the GPU they are silently wrong lanes, lost MFMA sums or illegal memory accesses.
   - **Read every `warn`.** They are spec violations that did not reproduce on MI300X, invariants the analysis cannot
     prove, or a too-tight wait inside a loop. Fix it, or state in your notes why it is safe.
   - `info` lines (`--show-info`) are context: occupancy, redundant waits, conditional reads.
   - For hazards, `--fix out.s` writes the minimum `s_nop` before each consumer; put the same `s_nop` into the builder
     (the checker prints the Python line when the build wrote a `<stem>.srcmap.json`).
6. **Correctness, then timing**, through the task's oracle only: poisoned outputs, all cases, then the timer. A
   speedup is against the frozen source kernel, never against an earlier superasm seed.
7. **Optimize** one coherent direction per round (levers in [authoring](../../../backend/superasm/authoring.md)),
   rebuild, re-check (step 5), re-verify, re-time.

## Checker reference (`scripts/superasm_check/`)
- Standard library only (Python >= 3.10; no torch, no superasm import). Reads superasm `.s`, LLVM / `llvm-objdump`
  text and gfx942 code objects (`.co` needs `llvm-objdump` / `llvm-readelf`, found under `$ROCM_PATH/llvm/bin`, else
  `PATH`). `llvm-mc` (`$LLVM_MC`), when present, adds assembler diagnostics (`CS-ASM`).
- **Instruction table:** generated on first use from SuperAssembler's `isa/cdna3/*.md`, `inst_by_encoding.txt` and
  the CDNA3 manual in `doc/machine_readable_spec/cdna3/` (about 0.6 MB, 1898 instructions). The checkout is found
  through `$SUPERASM_SRC`, or without importing it through `importlib` when `superasm` is importable from a checkout.
  The table is cached in `$SUPERASM_CHECK_CACHE`, else `$XDG_CACHE_HOME/superasm_check`, else
  `~/.cache/superasm_check`, and rebuilt when the source files change. A pip-installed (non-editable) superasm does
  not ship `isa/`: point `SUPERASM_SRC` at the checkout once, or run `regen-isa --src <checkout>`.
- **Target:** gfx942 (also gfx940/941). A superasm `.s` names no target, so `--arch` (default `gfx942`) states it;
  an `.amdgcn_target`, a code object's ELF target or `"arch"` in `<stem>.meta.json` naming anything else (gfx950 /
  CDNA4 in particular) makes the checker refuse with exit 2 rather than apply CDNA3 rules.
- **Commands:**
  ```
  python3 -m superasm_check check <x.s|x.co> [...] [--rules hazards,constraints,waitcnt,resources]
                                  [--format text|json] [--fix out.s] [--launch meta.json] [--show-info] [--arch gfx942]
  python3 -m superasm_check rules [--format text|md|json]     # every rule with its source and evidence
  python3 -m superasm_check explain HZ-MFMA-SRCC
  python3 -m superasm_check resources <x.s|x.co>              # occupancy, limiting resource, pressure per loop
  python3 -m superasm_check regen-isa [--src <checkout>]
  ```
  Exit: 0 no error, 1 errors, 2 parse failure / unsupported target / no instruction table.
  `<stem>.meta.json` next to the input may give `{"launch": {"block": [x, y, z]}, "arch": "gfx942"}`.
- **Rules** (IDs are stable): hazards `HZ-*` (24 rules; required wait states equal LLVM's `GCNHazardRecognizer` on
  495/495 probe sequences), waitcnt `WC-*` (9), constraints `CS-*` (20), resources `RS-*` (5).
- **Regression tests** (CPU): `python3 -m superasm_check.tests.run_cases` or `python3 -m pytest superasm_check/tests`
  from `scripts/`. 37 minimal superasm reproductions of the caught pitfalls with their clean fixed twins
  (`tests/cases/`, generated by `tests/cases_superasm.py`; `run_cases --rebuild` regenerates them with superasm),
  and a no-false-positive check on four agent-written kernels (`tests/sample/`).

## Evidence
- **Equivalence with the GEAK tool it was ported from:** same `error`/`warn` findings (rule, line, message) on 1456
  unique kernels (722 superasm `.s`, 728 code objects, 6 LLVM/objdump texts): 140 errors, 85 warnings, 7752 infos on
  both sides, 0 differing files. The dropped register-renumbering hint is excluded.
- **Agent runs (MI300X):** in two translate runs the checker caught three real bug classes at build time with the
  Python line (VALU → `v_readfirstlane`, 2-pass MFMA accumulate, never-written registers after a refactor), each
  wrong or crashing on the GPU, with 0 false positives; build failures fell 6 → 2 and 9 → 5. On 95 shipped
  workflow kernels it reports 0 errors. Details: [pitfalls](../../../backend/superasm/pitfalls.md) #11, #51, #52.

## Do not
- Do not time or commit a build with checker errors, and do not lower an `error` by editing the `.s`: fix the builder.
- Do not run the checker on gfx950 code by forcing `--arch gfx942`.
- Do not edit the `.co`; do not copy instruction bytes from a source `.co`.
