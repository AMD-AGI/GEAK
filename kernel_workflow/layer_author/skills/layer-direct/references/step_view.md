# Step view reader: the framework's batch -> `mk.step_view/1` (layer-direct §2)

`mk_runtime/step.py` is framework-neutral: it classifies a plain dict (`mk.step_view/1`, fields in its module doc)
and never reads a framework object (a ForwardBatch / attention metadata handed to `step_of` directly is refused:
native). Reading the framework's batch metadata is YOUR code, `kernel_src/mk_step_view.py`, started from the example
written for the nearest framework version:

| example | written for | reads |
|---|---|---|
| `knowledge/framework_views/sglang_v0_5_23/step_view.py` | SGLang v0.5.23 (5d9c956f8e / ca4bedfffa) | `forward_mode`, `out_cache_loc` / `seq_lens` rows, `spec_info` (type, topk, spec_steps, draft tokens, ragged layout) |
| `knowledge/framework_views/vllm_v0_32/step_view.py` | vLLM 0.32.1rc1 | attention metadata `num_decodes` / `num_decode_tokens` / `num_prefills` / `max_query_len` |

Examples are illustrations, not dependencies: the version in the frozen task (`meta.json` framework, the image) decides.
The same rule holds for the KV handle an op template launcher reads: your code maps the framework's metadata to roles
(`kv.mk_fields`, mandatory: `references/op_templates.md` "Roles"); the launcher never guesses a field name.

## Adapting to the installed version

1. Find the fields in the INSTALLED source (inside the task's container, read-only): SGLang
   `srt/model_executor/forward_batch_info.py` (ForwardMode predicates, ForwardBatch fields),
   `srt/speculative/*_info.py` (verify / draft inputs: tokens per request, branching, draft depth, ragged layout);
   vLLM `v1/attention/backends/` (the metadata class of the layer's backend; how decode / prefill rows are split).
2. Copy the example to `kernel_src/mk_step_view.py` and change only the reads. Keep the rules: never read tensor
   values (host sync in graph capture), never import the framework, and when a field the rule needs is missing,
   return a `problem` (refused = native), never a guess. Chain verify must be POSITIVE (known type, branching 1).
3. Check on CPU: stand-in objects with the installed class's field names (as `runtime/tests/test_step_view.py`
   does), `mk_runtime.step.check_view(view) == []` for each, `admit(MK_CASES, step_of(view))` true for every frozen
   `(phase, T, Q)` and false for a draft step, a tree / ragged verify, a prefill, T != R x Q.
4. The direct gate (probe, census, engagement) and the handback check judge the result; `mk_runtime` itself is never
   edited (the gate refuses a `kernel_src/mk_runtime/` that is not the shared runtime).

## Context view (MKHAND1)

`context_of(<batch>) -> {"ctx", "ctx_bound", "problem", "source"}` (`mk.context_view/1`, checked by
`mk_runtime.claims.context_problem`): `ctx` = the largest number of tokens any request of the call had in its KV
BEFORE this call's tokens, from values the framework already holds on the CPU (vLLM: `max_seq_len - max_query_len`
of an attention metadata entry; a GDN entry has none -- read any entry that has one); never `seq_lens.max().item()`
(a GPU->CPU sync). `ctx_bound` = the largest `ctx` any step of the deployment can have (maximum model length - 1),
read where the framework exposes it (vLLM: in `__init__`, `max_model_len_now()`). A field the reader cannot read is
a `problem` (the claims then run native), never a guess. Under FULL graph capture vLLM sets `max_seq_len` to
`max_model_len`, so the capture-time view equals the bound.
