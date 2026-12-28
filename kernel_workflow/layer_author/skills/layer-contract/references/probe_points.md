# Probe points: J-P1..J-P6 (layer-contract §2, layer-direct §4)

A probe point is a stage boundary port. The Contract defines it; the frozen task's hook provides the sequences that
exercise it; the kernel's `MK_PROBE` build exports it; the direct gate's probe judges each stage locally on the inputs
the kernel actually gave it (a float64 reference from `STAGE_IO[sid].ref`), over single / cached / fresh multi-step
sequences (verify tasks also tv_*), several block counts and repeats (`judge/CONSTANTS.md`).

| rule | checked by | requirement | typical failure |
|---|---|---|---|
| J-P1 float64-computable | check-refs (`STAGE_IO` on the first steps, edges) | `ref(inputs)` returns exactly the stage's outputs, finite float64, from its input ports + weights; consumer input = producer reference output | a `ref` reading `S.boundary` of its own output; a quantity produced inside one stage that no port carries |
| J-P2 anchored | check-refs (coverage + captured identity) | every stage is covered by a passing CHECK against a value captured from the native layer | a stage only "checked" against another reference |
| J-P3 readable | direct probe (`probe_ports`) | every input and output port has name / dtype / shape the kernel can `probe.put`; a family-declared carried state (`probe_hints[].carries`) is an input port of every stage downstream of its entry | an MTP / hyper-connection stream or recurrent state consumed but not a port |
| J-P4 bound derivable | check-refs + finish | `numerics` for every output port; compose into `layer_derived > 0`; `layer_derived` within the mechanical composition (N-7) | a port without numerics; an envelope set by hand |
| J-P5 state writes are ports | finish (template keep, KV-write declaration) | `kv_write` / `state_write` declared on the stage that writes, or a truthful `kv_write_skip` naming every cache | "writes nothing" on a stage that writes |
| J-P6 sequenceable | direct gate (phase check + probe) | the task hook builds single / cached / fresh (tv_*) sequences of the required length for every declared phase, and the fresh sequence reads its own earlier writes (poisoning step 0's writes changes step 1's native output) | no `probe_sequences` for a phase → `blocked`; a fresh sequence that re-seeds each step → refused |

## Examples

- **GQA + MoE (vLLM / SGLang)**: `ln1` → `qkv_proj` → `qk_rope` (writes K/V: `kv_write`) → `attn` → `o_proj_ar`
  (tp) → `ln2` → `router` (scores out: the selection is recomputed locally) → `experts_ar` (tp). Captured boundaries
  anchor `attn` / `mlp` groups.
- **MLA + DSA indexer**: the indexer's scores and its top-k are separate ports; the index-K cache write is a second
  state write (its own pool); the attention stage takes the top-k as an input port.
- **Hyper-connection stream (DSv4)**: the stream state entering the layer is a carried state (`carries`): an input
  port of the mix stages; each fused stream-mix call is captured per call (`call=k`).
- **Gated delta net (linear attention)**: the recurrent state is `state_write` of the recurrence stage and an input
  port of the next step; the fresh sequence must start from a zeroed state and read it back.
