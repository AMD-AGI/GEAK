# Layers that return their own top-k (`meta.compare.topk_out`)

Folded from OLD `roles/fusion_engineer.md` (PHASE=direct inputs) and the layer-direct pitfall D-14.

A layer that runs its own DSA indexer (e.g. GLM-5.3 `moe_full`) returns `(hidden_states, topk_indices)`; the next
shared layers read the top-k as `prev_topk_indices`, so it is a layer output:
- `topk_indices` int32 `[w, index_topk]`: the physical KV locations of each row's own sequence (`req_to_token` of that
  row, below its seq_len);
- rows in canonical order: non-negative ascending, `-1` padding last, ties to the lower id;
- a fresh tensor of this call (never a view of a persistent buffer the next call overwrites).
The UT judges it per row as a set against the native one (the `-1` count included) and checks the order: a wrong set,
a foreign location, a duplicate, an unsorted row or a missing top-k is a CORRECTNESS FAIL, whatever the branch.
A fused indexer must sort its top-k itself: the native hook that canonicalises the indexer's output does not reach a
kernel that bypasses the `indexer` module. In the Contract the indexer stage's top-k is a port and `LAYER` yields the
reference top-k (`skills/layer-contract/references/references_f64.md`).
