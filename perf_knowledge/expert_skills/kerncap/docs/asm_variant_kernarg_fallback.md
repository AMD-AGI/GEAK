# kerncap patch — accept assembly-origin `--hsaco` variants (kernarg fallback)

**Date:** 2026-06-23
**Scope:** `perf_knowledge/expert_skills/kerncap/src/replay.cpp`, `perf_knowledge/expert_skills/kerncap/src/CMakeLists.txt`
**Why:** enable `kerncap validate/replay --hsaco <variant>` for AMD **assembly-origin**
kernels (aiter hand-written `.co`, Tensile rocBLAS) so the asm-workflow optimize loop
can gate correctness/timing on a REAL captured dispatch.

---

## 1. Symptom

After capturing a real dispatch of aiter's MLA decode kernel
(`_ZN5aiter41mla_dec_stage1_bf16_a16w16_subQ128_mqa128E`) with `kerncap extract`,
the baseline replayed fine:

```
$ kerncap validate .
  Baseline replay OK (smoke test)   Result: PASS (smoke)
```

…but validating ANY candidate `.co` — *even one byte-identical to the captured
original* — hard-errored before running:

```
$ kerncap validate . --hsaco /tmp/mla_swapped.co
Fatal: --hsaco variant (...) exposes no kernarg_size via HSA symbol query, and the
captured kernarg_size (224 bytes from metadata.json (AMDGPU note)) cannot be safely
substituted -- the variant may have a different ABI. Re-assemble the variant with
proper AMDGPU metadata (.kernarg_segment_size).
Result: FAIL  (byte-exact, 0 of 0 regions identical, 0 differ)
```

This blocked the entire optimize loop: if correctness can't be checked for a
candidate, every candidate is rejected.

---

## 2. Root cause

`kerncap-replay` needs the kernel's **kernarg segment size** to allocate and upload
the captured kernarg block. It gets it from the HSA loader:

```cpp
hsa_executable_symbol_get_info(
    kernel_symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &kernarg_size);
```

For **assembly-origin kernels** (aiter asm, Tensile rocBLAS GEMMs) the kernel
descriptor (`.kd`) does **not** populate this symbol attribute — the query returns
`HSA_STATUS_SUCCESS` with `kernarg_size == 0`. kerncap already knew this and, for the
**captured baseline**, fell back to the authoritative AMDGPU-note value
(`kernarg_segment_size_meta`, recorded in `metadata.json` at capture time, = 224 here).

The bug was in the **variant (`--hsaco`) branch**: when the HSA query returned 0 for a
variant, the old code *unconditionally hard-errored* on the theory that substituting
the captured size into a possibly-different-ABI variant is unsafe. But:

- The byte-identical variant fails too → proving it's not really an ABI check.
- The variant `.co` *itself carries the same `.kernarg_segment_size` note* (224). The
  code simply never looked at it.

So a correct, ABI-identical candidate was indistinguishable from a genuinely-wrong
one, and both were refused.

---

## 3. Fix

Before failing, **parse the variant's own AMDGPU metadata note** and accept the
captured size **iff the variant independently declares the same
`.kernarg_segment_size`**. A mismatch (or a missing note) is a genuine ABI hazard and
still hard-errors.

This is safe because both candidate-build routes in the asm-workflow preserve the
kernarg ABI by construction:

- **patch route** (`co2s patch`): splices optimized `.text` into the original `.co`,
  reusing its KD/metadata/`.args` verbatim → note unchanged.
- **rebuild route** (`regen` + `ld.lld`): regenerates only register counts
  (VGPR/SGPR/accum) from the new `.text`; `.kernarg_segment_size` is frozen → note
  unchanged.

Verified: all five mirrored aiter kernels keep their kernarg size across a rebuild
(`fmoe_b16` 416, `fmoe_int8` 416, `i8gemm` 208, `mla` 224, `pa` 224).

### 3.1 `src/replay.cpp`

Added include:

```cpp
#include "kernarg_metadata.hpp"
```

Replaced the variant hard-error (old):

```cpp
if (!override_hsaco_path.empty()) {
    std::cerr << "Fatal: --hsaco variant (" << override_hsaco_path
              << ") exposes no kernarg_size via HSA symbol query, "
                 "and the captured kernarg_size (" << fallback_size
              << " bytes from " << fallback_source << ") cannot be "
                 "safely substituted -- the variant may have a "
                 "different ABI. ...\n";
    return 1;
}
std::cerr << "Note: HSACO kernarg_size unavailable; using "
          << fallback_size << " bytes from " << fallback_source
          << " (assembly-origin kernel).\n";
kernarg_size = fallback_size;
```

with (new): parse the variant note, accept on agreement, else hard-error:

```cpp
if (!override_hsaco_path.empty()) {
    // The variant may itself be an assembly-origin kernel whose .kd doesn't
    // expose the HSA kernarg symbol attribute either (aiter asm) -- yet its
    // AMDGPU note declares a .kernarg_segment_size. co2s patch/rebuild preserve
    // it, so an ABI-identical variant is the norm. Accept the captured size only
    // when the variant independently agrees; disagreement/missing note errors.
    uint32_t variant_note_size = 0;
    std::vector<char> variant_hsaco = read_file(hsaco_path);
    if (!variant_hsaco.empty()) {
        auto kinfos = kerncap::parse_kernarg_metadata(
            variant_hsaco.data(), variant_hsaco.size());
        auto ki = kerncap::find_kernarg_metadata(kinfos, mangled);
        if (ki.has_value())
            variant_note_size = ki->kernarg_segment_size;
    }

    if (variant_note_size == 0 || variant_note_size != fallback_size) {
        std::cerr << "Fatal: --hsaco variant (" << override_hsaco_path
                  << ") exposes no kernarg_size via HSA symbol query";
        if (variant_note_size == 0)
            std::cerr << " and its AMDGPU note declares no .kernarg_segment_size for '"
                      << mangled << "' either";
        else
            std::cerr << " and its AMDGPU note .kernarg_segment_size ("
                      << variant_note_size << ") disagrees with the captured "
                      << fallback_size << " bytes from " << fallback_source;
        std::cerr << " -- the variant may have a different ABI. Re-assemble the "
                     "variant with proper AMDGPU metadata (.kernarg_segment_size), "
                     "e.g. via the co2s patch route.\n";
        return 1;
    }

    std::cerr << "Note: --hsaco variant kernarg_size unavailable via HSA symbol "
                 "query; variant AMDGPU note agrees with captured " << fallback_size
              << " bytes from " << fallback_source << " -- accepting "
                 "(ABI-identical assembly-origin kernel).\n";
    kernarg_size = fallback_size;
} else {
    std::cerr << "Note: HSACO kernarg_size unavailable; using " << fallback_size
              << " bytes from " << fallback_source << " (assembly-origin kernel).\n";
    kernarg_size = fallback_size;
}
```

`parse_kernarg_metadata()` / `find_kernarg_metadata()` already exist in
`kernarg_metadata.{hpp,cpp}` (amd_comgr msgpack walk); `mangled` and `hsaco_path` are
already in scope at this point.

### 3.2 `src/CMakeLists.txt`

`kerncap-replay` previously built from `replay.cpp` alone. To call the metadata
parser it now also compiles `kernarg_metadata.cpp`, includes the source dir, and links
`amd_comgr`:

```cmake
add_executable(kerncap-replay replay.cpp kernarg_metadata.cpp)

target_include_directories(kerncap-replay PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${VENDOR_DIR}"
)

target_link_libraries(kerncap-replay PRIVATE
    hsa-runtime64::hsa-runtime64
    hip::host
    amd_comgr
)
```

---

## 4. Rebuild

```bash
cd perf_knowledge/expert_skills/kerncap
pip install .         # scikit-build-core -> recompiles libkerncap.so + kerncap-replay
```

(Requires ROCm 7.0+, hipcc, cmake, rocprofiler-sdk, amd_comgr — all in the standard
ROCm image. The C++ build needs no network; nlohmann/json is vendored.)

---

## 5. Validation evidence

Capture: `kerncap extract _ZN5aiter41mla_dec_stage1_bf16_a16w16_subQ128_mqa128E
--cmd "python op_tests/test_mla.py -n 128,1 -b 1 -c 256 -d bf16 -kvd bf16"`
→ grid (256,1,16), block (256,1,1), 224-B kernarg, 11 memory regions; captured HSACO
byte-identical to the mirrored `.co`.

| candidate                                   | route   | kerncap validate              |
|---------------------------------------------|---------|-------------------------------|
| `co2s patch` of identity `kernel.s`         | patch   | PASS — 11/11 regions identical|
| `regen` + `ld.lld` fresh link (not byte-eq) | rebuild | PASS — 11/11 regions identical|

Both also replay for timing (`kerncap replay --hsaco … --iterations N --json`,
`timing.average` ≈ 19 µs), feeding the harness's `GEAK_RESULT_LATENCY_MS` /
`GEAK_RESULT_SPEEDUP`.

---

## 6. Behaviour summary / limitations

- **Unchanged** for clang-emitted kernels (HIP/Triton): HSA reports a real
  kernarg_size > 0, so the fallback block is never entered.
- **Unchanged** for the captured baseline (no `--hsaco`): note fallback as before.
- **New**: an `--hsaco` variant whose HSA kernarg query is 0 is accepted **iff** its
  own AMDGPU note `.kernarg_segment_size` equals the captured size.
- **Still hard-errors** when the variant's note is absent or disagrees — i.e. a real
  kernarg-ABI change. (This is correct: the captured kernarg bytes would be
  mis-sized for such a variant.) The guard only covers the kernarg *size*; an
  edit that reorders/retypes kernarg slots while keeping the same total size is out of
  scope and must be avoided (the asm-workflow freezes the kernarg layout anyway).
