"""Tiny IR text fixtures for the deterministic ir_probe parser tests (no toolchain)."""

# A minimal Triton GPU IR snippet with the high-value markers the TTGIR parser reads.
TTGIR = """\
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [4]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-stages" = 2 : i32} {
  tt.func public @add_kernel(%arg0: !tt.ptr<f32>) {
    %0 = ttg.convert_layout %arg0 : tensor<128xf32, #blocked>
    %1 = ttg.local_alloc {allocation.shared = 2048 : i32} : () -> !ttg.memdesc<128xf32>
    tt.return
  }
}
"""

# A minimal textual LLVM IR snippet (HIP device) exercising the new llvm tier:
# vector ops, a fast intrinsic, an fdiv, a load/store, loop metadata, addrspace(3).
LLVM_IR = """\
target triple = "amdgcn-amd-amdhsa"
define protected amdgpu_kernel void @k(ptr addrspace(1) %p) #0 {
entry:
  %v = load <4 x float>, ptr addrspace(1) %p, align 16
  %r = call float @llvm.amdgcn.rcp.f32(float 2.000000e+00)
  %d = fdiv float 1.000000e+00, %r
  %s = fadd <4 x float> %v, %v
  store <4 x float> %s, ptr addrspace(3) null, align 16
  br label %loop
loop:
  br label %loop, !llvm.loop !0
}
!0 = distinct !{!0}
"""

# A minimal AMDGPU asm snippet with the occupancy markers parse_amdgcn reads.
AMDGCN = """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
\t.amdhsa_kernel k
\t\t.amdhsa_next_free_vgpr 40
\t\t.amdhsa_next_free_sgpr 18
\t\t.amdhsa_group_segment_fixed_size 2048
\t\t.amdhsa_private_segment_fixed_size 0
\t.end_amdhsa_kernel
\tv_mfma_f32_16x16x16_f16 a[0:3], v0, v1, a[0:3]
"""
