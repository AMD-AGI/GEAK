# kerncap (GEAK-minimal)

Vendored, trimmed kerncap used by GEAK **IR** and **AsmEvo / binary-asm** lanes.

Upstream kerncap is a full extract→reproducer toolkit. This tree keeps only what
those lanes need:

1. **Capture** — `libkerncap.so` / Triton HSA capture (`kerncap extract`, `kerncap.capturer`)
2. **Replay** — `kerncap-replay` (`kerncap replay` / `kerncap validate`)
3. **Generated-persistent pair harness** — `kerncap.pair_harness` / `generate-pair-harness`

Standalone source-finder, Jinja reproducers, MCP server, and examples are not
shipped. `ensure_kerncap.sh` regenerates `kerncap/share/pair_harness` from
`src/` before install (share/ is gitignored). JSON parsing uses the system
**nlohmann-json3-dev** package (`/usr/include/nlohmann/json.hpp`), not a
vendored copy.

## Install

```bash
# System header (Ubuntu/Debian); not a ROCm package
# Ubuntu/Debian: nlohmann-json3-dev; RHEL/Fedora/EPEL: json-devel
sudo apt-get install -y nlohmann-json3-dev   # or: sudo dnf install -y json-devel

bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh          # private .venv
bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh --check-only
```

Requires ROCm 7.0+ (`hipcc`, cmake, HSA headers, rocprofiler-sdk).

## Lane usage

- IR: `kernel_workflow/ir/scripts/ir_preprocess.sh` → `ensure_kerncap` + capture + pair harness
- AsmEvo / asm-binary: same `perf_knowledge/expert_skills/kerncap` via `_geak_env.sh` / `asm_preprocess.sh`

Design notes for the AVO backends live in `docs/`.
