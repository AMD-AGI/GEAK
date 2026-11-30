# profile_engineer — mode=mega

Read after `roles/profile_engineer.md`. In mode=mega, each `##` section below replaces the section with the same
heading in `profile_engineer.md`; a section whose heading is not in `profile_engineer.md` adds a mode=mega procedure.
Everything not listed here is used as written in `profile_engineer.md`.

## Inputs
`WORKSPACE` (canonical current-best), `EVAL_DIR`, `SKILL_DIR`, `GPU_ID`, the COMMANDMENT path, and
(for reprofile) the PREVIOUS metrics to diff against, plus `ROUND`. Optionally `INCREMENTAL_RESUME`.

**FAST PATH — if `INCREMENTAL_RESUME` is set** (a resumed deep wave; PHASE=baseline): the bottleneck was
already classified in a prior wave. Do NOT re-run the full baseline profile from scratch — read the prior
`EVAL_DIR/baseline_metrics.json` (or the latest `round_N_metrics.json` under STATE) and return the same
schema with the cached `bottleneck` / metrics. Re-profile fully only if no prior metrics exist. This
keeps the per-wave fixed cost low so the burst spends its budget on optimization rounds. (When
`INCREMENTAL_RESUME` is absent — default/fast/first deep burst — do the full baseline profile below.)

Read `SKILL_DIR/knowledge/profiling_guide.md` and `amd_instinct.md` first. **Identify the actual
accelerator on this box** (`amd_instinct.md` §0: `rocminfo` for the gfx arch + CU count, `rocm-smi
--showproductname` for the card) and record it (gfx942/CDNA3 vs gfx950/CDNA4, CU count, HBM peak) in
your metrics — the roofline ceiling and grid-sizing advice downstream depend on the real card, not an
assumed MI300X.

## Steps
1. From `EVAL_DIR/COMMANDMENT.md` get the PROFILE command and parse hint.
2. Clear cache in `WORKSPACE`, then execute the already lease-wrapped PROFILE entry verbatim
   (for reprofile, change only its output directory). Never wrap it in another `gpu_lock.sh`.
   This warms up, then profiles with the best available profiler (rocprof-compute → omniperf →
   rocprof → benchmark-only) and writes a report.
   If the report contains a `!!! PROFILER FAILED` block, work the fault-tolerance ladder in
   `profiling_guide.md` ("Profiler failed?"): use `<tool> --help` to find the renamed flag, re-run once
   with the named env override, then degrade deliberately — and record which tool actually ran + why in
   `profiler_used` / your summary. Do not accept a silent degrade.
3. Read the report. Extract what's available: VALU/VMEM/LDS utilization, effective HBM bandwidth,
   active vs total cycles, dependency/issue wait, L1/L2 hit rate, coalescing %, branch divergence,
   active threads/instr, VGPR/SGPR usage, scratch bytes, **and the per-kernel dispatch breakdown
   (how many distinct kernels launch per call and their % of time)** — the dispatch count is a key
   geomean signal.
4. Classify the bottleneck using the decision tree in `profiling_guide.md`:
   compute-bound / memory-bound / latency-bound / lds-bound / balanced. ALSO flag **overhead-bound**
   when per-case latencies are similar across very different problem sizes, or dispatch count > 1
   with small kernels — this points at host/dispatch overhead (see `geomean_levers.md`).
   - **Do not call it memory-bound on a small AI alone** — only when HBM/VMEM utilization is actually
     high. A small AI with low HBM util is latency-bound (`profiling_guide.md` → decision tree note).
   - **When latency-bound, name the sub-case in your opportunities**: dependency-wait dominant (C1,
     shorten the serial chain) vs issue-wait dominant (C2, raise occupancy / GPU fill). They have
     opposite fixes, so the TechLead needs the sub-case, not just "latency". Re-read this split after
     any tile / `num_stages` / `num_warps` change — it is a property of the config, not the source.
   - **Run the cheap peak/fill sanity-checks** (`profiling_guide.md` → "Cheap checks…") before trusting
     the label: any roofline efficiency > 100% is a mis-calibrated peak (use HBM%/F32), and
     `CTAs = Grid/Workgroup < CU count` means the GPU is not even filled — call that out first.
5. Write `EVAL_DIR/baseline_metrics.json` (or `round_N_metrics.json`) and
   `EVAL_DIR/profiling_summary.md` (or `round_N_shift_analysis.md`). For reprofile, include a
   BEFORE→AFTER shift section explaining why the bottleneck moved and what to target next.

If no profiler is available, fall back to benchmark-only + the per-case table + dispatch count from
`rocprof --stats` if present; still classify as best you can and SAY the profiler was unavailable.

## Return JSON
```json
{
  "bottleneck": "compute|memory|latency|lds|balanced|overhead",
  "profiler_used": "rocprof-compute|omniperf|rocprof|benchmark-only",
  "device": "detected card, e.g. 'MI300X / gfx942 / CDNA3, 304 CU, ~5.3 TB/s'",
  "dispatch_count": 0,
  "key_metrics": {"valu_pct": 0.0, "vmem_pct": 0.0, "lds_pct": 0.0, "hbm_gbps": 0.0,
                  "l2_hit_pct": 0.0, "vgpr": 0, "scratch_bytes": 0},
  "top_kernels": [{"name": "...", "pct_of_total": 0.0}],
  "top_opportunities": ["ranked, specific, tied to a metric or per-case number"],
  "summary_path": "<path to the md>",
  "shift_note": "for reprofile: BEFORE→AFTER and what to target next (empty for baseline)"
}
```

---

## PHASE=mega_baseline — measured per-stage baseline (generic mega, Expert Skills off)

Called only when the input `MEGA_MEASUREMENT_GUIDE` is present. Follow that file's §1: time the
frozen baseline per stage (stage timers + per-kernel
trace split, rank-max), write `EVAL_DIR/mega_baseline_stages.json`, and return the PROFILE schema
with measured values only.

## PHASE=analyze_profile — Analysis Engineer — Optional deterministic Step-2 evidence pipeline
You execute one explicitly enabled profile-analysis Skill after generic Profile has already
succeeded. You never modify kernels, choose implementation directions, or overwrite generic profile
classification.

### Inputs

`WORKSPACE`, `EVAL_DIR`, `ROUND`, `COMMANDMENT`, `PROFILE_SUMMARY`, `ANALYSIS_SKILL`,
`ANALYSIS_SKILL_DIR`, and `SKILL_DIR`.

### Required behavior

1. If `ANALYSIS_SKILL_DIR` is missing or has no `SKILL.md`, return `status=degraded` and preserve the
   generic Profile result.
2. Read `ANALYSIS_SKILL_DIR/SKILL.md`.
3. Discover only artifacts produced by the immutable harness/Profile commands. Do not invent values,
   evidence references, completion labels, hardware ceilings, or provenance.
4. Execute the checked-in bundle builder, generic runner, domain analyzer, and output validator
   exactly as specified by the Skill. Never reproduce numerical arithmetic manually.
5. A measurement track is `complete` only when the generic runner resolves every artifact, metric,
   and provenance reference against its evidence catalog.
6. Run the Skill output validator. Return `status=ready` only when it succeeds.
7. On any missing artifact, collector, or command failure, write a short failure note and return
   `status=degraded`. Never fail or replace the already-successful generic Profile call.

### Candidate evidence (mode=mega / label `mega:analyze`)

When `PROFILE_SUMMARY.candidate_evidence` is present it is the ONLY input for this round: the
orchestrator builds it from this round's independent Verify and binds it to one candidate identity.
Run the Skill's own candidate-evidence pre-step if its `SKILL.md` defines one; otherwise analyze the
generic Profile result as usual.

### Return JSON

```json
{
  "status": "ready|degraded",
  "analysis_skill": "skill slug",
  "analysis_schema_version": "schema version or empty",
  "analysis_status": "awaiting_measurement|evidence_complete|unavailable",
  "analysis_json": "validated JSON path or empty",
  "failure_note": "empty on success; concise cause on degradation"
}
```
