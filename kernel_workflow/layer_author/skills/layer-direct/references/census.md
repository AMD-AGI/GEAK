# The launch census (layer-direct §7)

Folded from OLD `docs/direct_layer.md` §6. Counts (replays, warm-up) are judge constants (`judge/CONSTANTS.md`).

Per rank and per frozen timing case (every declared phase), the census captures and replays the layer call between
sentinels on the native leg and the candidate leg, and also runs a **harness phase**: the same call with the layer
swapped for a stub that returns the learned output without tensor work. That window is the harness's own per-call
multiset H (SGLang harnesses launch their own ops around the layer: allocator fill, top-k position mapping, its
snapshot and check; vLLM: usually empty).

Verdict per rank and case: the candidate leg minus H must be **exactly one kernel per replay**, not named like an op of
H and not a kernel of the native leg's remainder; the candidate leg's H must equal the native leg's H. Problems also:
a missing / failed / uncaptured harness phase, a window whose replay raised, counts that are not whole per replay, a
verify task without a captured window of every declared phase.

Consequences for you:
- Return the native output's **dtype and a contiguous layout**: PyTorch picks elementwise kernel variants by dtype /
  stride / alignment, so a strided view into a workspace changes the harness's ops ("differ between the legs" /
  "lacks the harness's own op") even with one kernel.
- No native kernel may run: a guard refusal, a fallback for one width, or a helper that calls a framework op shows up.
- Tamper checks: rebinding what the harness's ops resolve through (`torch.Tensor` / `torch` /
  `torch.nn.functional` callables, the vendored harness modules, the env class) between setup and the census, a
  tensor-subclass output, or torch function / dispatch modes left pushed are problems. Do not touch any of these.

Verify tasks (MKM2B T07V, MKCENS1): the census replays every declared phase's graphs under rocprofv3, with
`DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` on every rank (judge-set). If a rank still aborts inside the profiler
(`HSA_STATUS_ERROR_INVALID_PACKET_FORMAT`, `rocprofv3 caught signal N`) the census stops at once: a native-leg abort or that
profiler signature gives no verdict (env_abort), any other candidate-leg abort is a census FAIL. Check the native leg's
rank.log before suspecting your kernel (pitfalls D-21).
