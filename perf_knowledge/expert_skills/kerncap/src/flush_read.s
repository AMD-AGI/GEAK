// flush_read: load-only cache flush kernel for clean-cold timing (gfx942 class, wave64, 4 waves = 256 threads per workgroup).
// Purpose: before the timed dispatch, and outside its timing window, read >= 1 GiB of a device buffer so that the dirty
//          lines in L2 (8 x 4 MiB) and MALL (256 MiB) are evicted (written back). The caches then hold only clean lines
//          of this buffer. The kernel has no stores, so it leaves no dirty lines of its own.
// kernarg (16 B): +0 u64 src (buffer base) | +8 u32 iters (iterations per thread) | +12 u32 stride (bytes, = threads x 16)
// Each thread: off = tid x 16; iters times: global_load_dwordx4 (saddr=src, voffset=off); off += stride.
// Requires iters x stride <= 4 GiB (voffset is an unsigned 32-bit value; parse_read_flush_bytes enforces it).
// s_waitcnt vmcnt(16) after every load keeps at most 17 loads in flight, below the vmcnt limit of 63; vmcnt(0) at the end.
	// target chosen at build time: clang -x assembler -target amdgcn-amd-amdhsa -mcpu=<gfx9 arch> -c; ld.lld -shared -o kerncap_flush_read.co
	.text
	.globl	cdna_flush_read
	.p2align	8
	.type	cdna_flush_read,@function
cdna_flush_read:
	s_load_dwordx2 s[4:5], s[0:1], 0x0
	s_load_dwordx2 s[6:7], s[0:1], 0x8
	s_lshl_b32 s8, s2, 8
	v_add_u32_e32 v1, s8, v0
	v_lshlrev_b32_e32 v2, 4, v1
	s_waitcnt lgkmcnt(0)
	s_mov_b32 s9, s6
	s_cmp_eq_u32 s9, 0
	s_cbranch_scc1 .Ldone
.Lloop:
	global_load_dwordx4 v[4:7], v2, s[4:5]
	v_add_u32_e32 v2, s7, v2
	s_waitcnt vmcnt(16)
	s_sub_u32 s9, s9, 1
	s_cmp_lg_u32 s9, 0
	s_cbranch_scc1 .Lloop
.Ldone:
	s_waitcnt vmcnt(0)
	s_endpgm
.Lfunc_end0:
	.size	cdna_flush_read, .Lfunc_end0-cdna_flush_read

	.rodata
	.p2align	6
	.amdhsa_kernel cdna_flush_read
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_kernarg_size 16
		.amdhsa_next_free_vgpr 8
		.amdhsa_next_free_sgpr 16
		.amdhsa_accum_offset 8
		.amdhsa_reserve_vcc 0
	.end_amdhsa_kernel

	.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.kernels:
  - .name: cdna_flush_read
    .symbol: cdna_flush_read.kd
    .kernarg_segment_size: 16
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 64
    .sgpr_count: 16
    .vgpr_count: 8
    .agpr_count: 0
    .max_flat_workgroup_size: 256
    .args:
      - { .size: 8, .offset: 0, .value_kind: global_buffer, .address_space: global, .actual_access: read_only }
      - { .size: 4, .offset: 8, .value_kind: by_value }
      - { .size: 4, .offset: 12, .value_kind: by_value }
...
	.end_amdgpu_metadata
