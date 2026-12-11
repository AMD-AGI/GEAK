"""regen — the rebuild-route declaration-layer regenerator.

When a transform changes resource usage (more/fewer VGPR/SGPR/AGPR, or frees
registers to lift occupancy), the patch route no longer applies: the KD/metadata
must be regenerated from the new ``.text`` (asm_opt_agent.md §4). Per
``design/kd_metadata_completion.md`` §2, the register-accounting fields are
**deterministically derivable** by scanning the maximum register number used.

This package implements that rule-based deriver:

* scan ``.text`` for the max v/s/a register index (incl. ``v[a:b]`` ranges);
* recompute ``.amdhsa_next_free_vgpr`` / ``next_free_sgpr`` / ``accum_offset``
  and the metadata ``.vgpr_count`` / ``.sgpr_count`` / ``.agpr_count``;
* **freeze the true-ABI fields** (``.args``, ``.kernarg_segment_size``, symbol
  names, ``.reqd_workgroup_size``, wavefront, LDS/scratch) untouched.

The result reassembles + relinks to a self-consistent ``.co``. Correctness
property (analogous to recover's round-trip): regenerating an *unmodified* ``.s``
must reproduce a byte-identical KD. LDS-from-dynamic and ``.args`` semantics are
the undecidable slots left to the original values / an LLM (see the design doc).
"""

__all__ = ["scan", "regenerate"]
