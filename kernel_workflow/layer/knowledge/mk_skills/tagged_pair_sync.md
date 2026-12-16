# Skill: tagged (value, tag) hand-offs instead of barriers and zeroed flags

## When
Stages hand off through grid barriers or through flags that must be cleared every step; the timeline shows gaps
between stages or between layers, or short-context steps are slower than native.

## Recipe
1. **Pack the datum and its tag in one 64-bit word**, published by one 64-bit atomic store; the consumer polls
   until the tag matches and then the value is this step's by construction (e.g. tag = step × L + layer + 1 with
   L ≥ the number of layers). No buffer has to be zeroed between steps.
2. **Wait only for what you consume.** A CTA waits for the shards it needs, not for the whole previous stage, so
   a stage's tail delays only its dependants (no grid barrier anywhere in the layer).
3. **Advance the step once per step, not once per layer.** A per-layer completion counter is an atomic on every
   CTA per layer and shows up as the layer-to-layer gap; let the last CTA of the last layer bump the step number.
4. **Poll in batches.** Polling tags one by one costs a round trip each and can make short-context steps slower
   than native; poll many tags per lane and reissue only the stale ones.
5. **Scopes:** agent-scope relaxed atomics inside a GPU; system scope + IPC mailboxes (`PeerBuffer`) across GPUs.
   Peer buffers uncached. Waits that clear flags need ACQUIRE at system scope.
6. **Bounded waits.** Every cross-CTA / cross-rank wait has a deadline (seconds); on expiry set an error word and
   `trap` — never continue with stale data. A host thread can read the error word as a second check (it must run
   in relaxed graph-capture mode or it breaks graph capture at start-up).

## Pitfalls
- **Tag wrap.** A 32-bit tag wraps after 2^32 / L steps. Either size the tag for the longest serving session, or
  clear the work and peer areas at a known point between two cross-rank rounds; test the wrap either way.
- Fixed device addresses for every buffer, so the kernel can be captured in a CUDA graph and replayed.
- A trapped process writes a GPU core dump and does not exit unless `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1`.
- Every rank must take the same path each step, or the system-scope waits hang until the deadline.

## Check
Layer-to-layer gap in the timeline (target: a few µs at most); a short-context step not slower than native; the
unittest's random parity on every rank; a forced-timeout test that the kernel traps instead of hanging.
