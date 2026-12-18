# kerncap capture — how it works (principle)

How kerncap harvests a single REAL kernel dispatch (kernarg + full device-memory
snapshot + code object) from a running ROCm application, and replays it faithfully in
isolation. Implementation: `perf_knowledge/expert_skills/kerncap/src/kerncap.hip` (capture) and
`perf_knowledge/expert_skills/kerncap/src/replay.cpp` (replay).

---

## 1. What it is — a rocprofiler-sdk tool that intercepts the HSA API table

kerncap does **not** patch ROCm. It is a tool library (`libkerncap.so`) loaded via
`LD_PRELOAD`, registered through **rocprofiler-sdk**:

```cpp
rocprofiler_configure(...) {                       // called by ROCm at startup
    rocprofiler_at_intercept_table_registration(
        rocp_hsa_table_callback, ROCPROFILER_HSA_TABLE, nullptr);
}
rocp_hsa_table_callback(type, ..., tables, ...) {  // hands us the live HsaApiTable*
    CaptureState::get_instance(static_cast<HsaApiTable*>(tables[0]), ...);
}
```

Given the `HsaApiTable`, kerncap **swaps selected function pointers** for its own
wrappers (e.g. `api_table_->core_->hsa_queue_create_fn = CaptureState::hsa_queue_create`).
Each wrapper records what it needs, then forwards to the original via `hsa_core_call` /
`hsa_ext_call`. Completely transparent to the application — no recompilation, no source.

---

## 2. Which HSA calls are hooked, and what each harvests

**(a) Code-object load** — `hsa_code_object_reader_create_from_memory`,
`hsa_executable_load_agent_code_object`
Stores every loaded HSACO blob (deduplicated per executable, sha256'd) and parses its
AMDGPU metadata via **amd_comgr**: per-kernel **kernarg slot table** (each arg's
offset/size/value_kind/name), `.kernarg_segment_size`, `vgpr/sgpr_count`. Source of
`kernel.hsaco` and `metadata.json`.

**(b) Device-memory registration** — `hsa_amd_memory_pool_allocate/free` and the vmem
API `hsa_amd_vmem_address_reserve/free`, `hsa_amd_vmem_map/unmap`
Maintains a live table of **tracked device allocations** (base virtual address + size).
This is the scope for the later full snapshot and the basis of VA-faithful replay.

**(c) Queue creation** — `hsa_queue_create`
Re-creates the target queue with `hsa_amd_queue_intercept_create` and registers the
`on_submit_packet` callback, so **every AQL packet** submitted to the queue passes
through kerncap first.

---

## 3. The core — dispatch interception and capture timing

Every kernel dispatch packet → `on_submit_packet` → `handle_packets`:

1. **Match target**: substring match of the kernel name against `--kernel`
   (`kernel_name.find(target_kernel_) != npos`). Non-targets are passed straight
   through (`writer(packets)`), zero overhead.
2. **Dispatch filter**: `--dispatch -1` captures the first match; otherwise the N-th.
3. **Swap-signal → submit → wait → snapshot** (the critical timing):

```cpp
hsa_kernel_dispatch_packet_t modified = *disp;
modified.completion_signal = new_signal;     // our own signal
writer(&modified, count);                     // let the kernel REALLY run on the GPU
hsa_signal_wait_scacquire(new_signal, ...);   // block until it finishes
capture_kernel(disp, kernel_name);            // snapshot at this instant
// then decrement the app's original completion_signal — app never notices
```

`capture_kernel` records the complete state of this real dispatch:

- **kernarg**: read `*kernarg_segment_size` bytes straight from `disp->kernarg_address`
  → `kernarg.bin`. Holds both pointer args (real device VAs) and real scalars
  (M/N/K, strides, softmax scale, …).
- **launch geometry**: `disp->grid_size_*`, `workgroup_size_*`, `group_segment_size`
  (LDS) → `dispatch.json`.
- **code object**: the owning executable's raw bytes → `kernel.hsaco`.
- **all tracked memory regions**: `snapshot_all_tracked_memory` walks the table from
  §2(b) and D2H-copies each region (`hsa_memory_copy`, streamed in 64 MiB chunks) →
  `memory/region_*.bin` + `memory_regions.json` (each region's **original VA** + size).
- **module variables**: `__constant__`/`__device__` globals (the `hipMemcpyToSymbol`
  family), so replay doesn't read NULL.

Because the snapshot is taken *after* completion, the captured memory contains both the
(unchanged) **inputs** and the kernel's **reference outputs**.

---

## 4. kernarg size — authoritative, tiered (never guessed)

```
1. HSA symbol query  KERNEL_KERNARG_SEGMENT_SIZE   <- clang-emitted kernels (HIP/Triton)
2. AMDGPU note  .kernarg_segment_size              <- assembly-origin kernels (HSA = 0)
3. KERNCAP_KERNARG_SIZE env                        <- escape hatch
4. none -> refuse to capture (guessing silently corrupts replay)
```

aiter's hand-written asm kernels hit #2 (`kernarg size from AMDGPU note: 224 (HSA
symbol query reported 0)`). This same property motivated the replay-side variant
kernarg fallback (see `asm_variant_kernarg_fallback.md`).

---

## 5. Output — a self-contained reproducer

```
capture/
  kernarg.bin / kernarg_raw.bin              # real kernarg bytes
  metadata.json                              # kernarg slot table + size + vgpr/sgpr + arch
  dispatch.json                              # grid/block/lds/private + symbol name
  kernel.hsaco                               # original code object
  memory_regions.json + memory/region_*.bin  # each device region: original VA + content
  module_variables.json + module_variables/  # constant/global snapshots
  capture_complete                           # sentinel: present => safe to kill the host
```

---

## 6. VA-faithful replay (the counterpart — why pointer-chasing kernels work)

`kerncap-replay` re-reserves each region at its **original virtual address**
(`memory_regions.json`) and refills it from `region_*.bin`. The pointers inside
`kernarg.bin` (e.g. MLA's `kv_page_indices` / `kv_indptr`) therefore stay valid with
**no relocation** — the block-table indices point at real, in-bounds data. It then
dispatches the candidate (or original) HSACO and, for `validate`, **byte-compares the
output regions** (`N of N regions identical`). This is exactly why kernels that the
synthetic metadata-only harness cannot drive (mixed dtypes, strides, paged-attention
pointer chasing) can still be verified rigorously.

---

## 7. Pipeline summary

```
Profile   rocprofv3 --kernel-trace        rank kernels (optional)
Capture   LD_PRELOAD=libkerncap.so        intercept the target dispatch; snapshot
          (rocprofiler-sdk HSA table)     kernarg + all tracked device memory + HSACO
Replay    kerncap-replay (VA-faithful)    restore regions at original VAs; dispatch
Validate  --hsaco <variant>               byte-compare output regions vs captured baseline
```

---

## 8. Underlying technologies & learning resources

- **HSA (Heterogeneous System Architecture) runtime & AQL** — the user-space dispatch
  layer kerncap intercepts. AQL (Architected Queuing Language) kernel dispatch packets
  carry `kernel_object`, `kernarg_address`, grid/workgroup sizes, `completion_signal`.
  - HSA Platform System Architecture / Runtime Programmer's Reference (HSA Foundation).
  - ROCR-Runtime (ROCm's HSA implementation): https://github.com/ROCm/ROCR-Runtime
- **AMDGPU code object (HSACO) & ABI** — the `.co` ELF, kernel descriptor (`.kd`), and
  the `NT_AMDGPU_METADATA` note (`.kernarg_segment_size`, `.args`, vgpr/sgpr counts).
  - LLVM "User Guide for AMDGPU Backend" — AMDHSA Code Object & Metadata sections:
    https://llvm.org/docs/AMDGPUUsage.html
- **rocprofiler-sdk** — the tool-registration + HSA intercept-table mechanism kerncap
  uses (`rocprofiler_configure`, `rocprofiler_at_intercept_table_registration`).
  - https://github.com/ROCm/rocprofiler-sdk  (and the ROCm rocprofiler-sdk docs)
- **amd_comgr (Code Object Manager)** — parses the msgpack AMDGPU metadata note.
  - https://github.com/ROCm/llvm-project/tree/amd-staging/amd/comgr
- **HIP runtime** — `hipModuleLoadData`, `hipMemcpyToSymbol`, device properties.
  - https://rocm.docs.amd.com/projects/HIP/
- **HSA virtual-memory API (vmem / HMM)** — `hsa_amd_vmem_address_reserve/map`, used to
  track allocations and to re-reserve VAs for faithful replay.
  - hsa_ext_amd.h in ROCR-Runtime (AMD vendor extensions).
- **API interception via LD_PRELOAD / function-pointer table swap** — the general
  technique of wrapping a shared-library API surface transparently.
- **Differential / record-and-replay testing** — capture real inputs once, replay many
  variants against a frozen reference (the methodology behind kerncap validate).

Inside this repo: `perf_knowledge/expert_skills/kerncap/README.md` (usage), `perf_knowledge/expert_skills/kerncap/CLAUDE.md` (design
notes), `src/kernarg_metadata.{hpp,cpp}` (the metadata parser), `src/replay.cpp`
(VA-faithful replay), and `docs/asm_variant_kernarg_fallback.md` (the variant-kernarg fix).
