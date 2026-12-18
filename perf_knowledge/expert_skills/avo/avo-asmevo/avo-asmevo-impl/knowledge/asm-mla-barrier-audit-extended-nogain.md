---
name: asm-mla-barrier-audit-extended-nogain
description: removing all 6 MFMA-cluster lgkmcnt(4)+s_barrier separators is byte-exact but 1.0x (mid-loop removals cancel the tail gain)
metadata:
  type: project
---

variation_0024_1 (barrier-redundancy-audit-extended, base avo-v1): the 6 `s_waitcnt lgkmcnt(4)` + `s_barrier` MFMA-cluster separators (lines 1172/1746/2334/2908/3497/4052) all separate two MFMA clusters accumulating into the SAME v[32:35] with NO LDS write between the arms — provably dead cross-wave sync (lgkmcnt covers the ds_read operand RAW). Removing all 6 is byte-exact (oracle OK) but full-bench = 1.0x speedup / self ~0.999x. The 5 mid-loop removals are mildly regressing and cancel the proven tail-only gain ([[asm-mla-tail-barrier-gain]] = 1.006x, banked as avo-v2). Confirms the basement regime: only the single tail barrier carries a gain; the broader barrier class is neutral-to-regressing. Extended audit exhausted.

**Why:** basement starvation (1 wave/SIMD) means sync removal frees no real parallelism except the one tail-iteration drain.
**How to apply:** do not re-probe extended barrier removal; tail-only (avo-v2) is the ceiling of this class. See [[asm-mla-round23-reprofile-basement]].
