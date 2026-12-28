# The probe build and how the probe judges (layer-direct §4)

Folded from OLD `docs/direct_layer.md` §5 and `roles/fusion_engineer.md` "The probe build"; runtime contract in
`runtime/mk_runtime/probe.py` and `sites.py`. Settings (steps, repeats, block counts, timeout, fresh stride,
accumulation factor) are judge constants (`judge/CONSTANTS.md`); no argument changes them.

## What your build must do (`MK_PROBE=1`, `mk_runtime.probe.enabled()`)

- A separate build: own kernel / launcher name, never the production launcher.
- After the call: synchronise, then `probe.put(stage, port, tensor)` for **every input and output port of every
  stage** in `stages.json` (raw byte buffers with `dtype=` / `shape=`).
- Run with `probe.requested_blocks()` workgroups when set and report `probe.note(blocks=n)`; a build that does not run
  with the requested count fails `probe_ports`.
- `probe.error(word, table)`: the control region's error word and the site table, one deadline site per hand-off port
  (`mk_runtime.sites.port_sites` / `table`). After a timeout also
  `probe.note(unpublished=sites.unpublished(ports, group._read_u64, group.launches()))`.
- Do nothing for the KV pools: the judge poisons the current slots (NaN for float pools, a byte pattern for byte
  pools) before each step and reads the pools after.

## Sequences

Built by the frozen task's hook `probe_sequences(env, kind, phase, steps)` for `kind ∈ {single, cached, fresh}` of
every declared phase (verify tasks: `tv_single`, `tv_cached`, `tv_fresh`, +Q per step). single = captured steps;
cached = consecutive steps on the captured cache; fresh = from an empty cache, each step reading what earlier steps
wrote (MT tasks: each request row at its own offset). The judge refuses (J-P6) a phase without sequences (`blocked`),
a sequence shorter than the configured steps, and a fresh sequence that does not read its own earlier writes
(poisoning step 0's writes must change step 1's native output).

## How it judges

- **Local reference decides**: per stage, a float64 reference (`STAGE_IO[sid].ref`) on the inputs the kernel actually
  fed that stage (its input ports); the first stage over its port tol is the faulty one; selections are recomputed
  from the kernel's own scores. A stage input no port carries → `contract`.
- **Chain reference is report-only**: the reference chain from the layer input (port-dtype rounding between stages)
  shows error accumulation; local within tol at every step while the chain grows → an `error_accumulation` finding
  (a warning; the verdict's category only when L1 fails).
- **State writes**: bytes outside the block holding the current token must not change; fresh sequences must write
  the current slot of every per-token cache; a `kv_write` port is decoded and compared with the reference row.
- **Block counts and repeats**: wrong at the same stage for every block count → `stage_numerics`; right with 1 block,
  wrong with more → `handoff_race`; repeats differing and wrong → race; repeats differing but within tol →
  `nondeterministic` finding (warning).
- **Hangs**: the error word + `unpublished` note name the most upstream unpublished port's producer; an outer
  wall-clock timeout kills only the process groups the judge started.
- The probe build's timing differs from production: a race may vanish under it. L1 and hollow of the production build
  remain the verdict; "L1 fails, probe passes" is reported as a suspected race.

Self-check: `bash $GPU_LOCK group:$GPU_IDS -- $CV dry direct --work $W --task $TASK --workspace $FUSE_WORKSPACE --gpu-ids $GPU_IDS --only probe`
(writes `W/direct/dry_direct_probe.json`).
