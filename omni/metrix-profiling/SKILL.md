---
name: metrix-profiling
description: Profile AMD GPU kernels via upstream IntelliKit Metrix CLI or MCP for lightweight hardware-counter bottleneck analysis without duplicating raw PMC logic inside GEAK.
---

# IntelliKit Metrix Profiling

Use [AMDResearch/IntelliKit (`metrix`)](https://github.com/AMDResearch/intellikit/tree/main/metrix)
when native timings or analytical TraceLens `tl-only` rooflines do not separate competing kernel
bottleneck hypotheses. Keep raw PMC counter definitions, pass-splitting, and derived formulas
upstream in IntelliKit rather than duplicating them inside GEAK.

## Preconditions

1. **Pin and isolate the GPU**: identify the target device by PCI BDF, ROCR UUID, and render node
   (`ROCR_VISIBLE_DEVICES`), and confirm no foreign KFD processes share the GPU during collection.
2. **Check `ROCPROFILER_METRICS_PATH`**: leave it unset (or explicitly verify the file and hash),
   because it replaces rather than merges with the installed `rocprofiler-sdk/config.yaml` and can
   silently hide newly added SDK counters.
3. **Probe available metrics first**: run `metrix list metrics` (or MCP
   `metrix-mcp:list_available_metrics`) and request only metrics exposed by the installed runtime.
   If `metrix` or required counters are unavailable, fall back to native per-case timings and
   disassembly and record the limitation explicitly.

## Invocation

```bash
# Discover supported metrics on the pinned GPU
metrix list metrics

# Collect structured per-kernel counter aggregates
metrix profile -k "<kernel_regex>" -n 3 --aggregate \
  -m <comma_separated_metrics> \
  -o "<out_dir>/metrix.json" -- "<benchmark_cmd>"
```

When the IntelliKit MCP server is mounted, invoke `metrix-mcp:list_available_metrics` followed by
`metrix-mcp:profile_metrics` with the same kernel filter and metric set.

## Verification

- Check command exit status and confirm the dispatch count in `metrix.json` matches the benchmark
  invocation.
- Record the installed ROCm / IntelliKit provenance and the exact metric tier collected alongside
  any bottleneck classification.
- Never substitute `0` for missing or unrequested counters, and never apply one architecture
  family's counter names across another.

## Architecture References

- **RDNA4 (`gfx1201`)**: see [references/gfx1201.md](references/gfx1201.md) for Tier 1 / Tier 2
  metric selection (`ROCm/rocm-systems#18351`) and silicon-verified counter guardrails.
