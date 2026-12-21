.text
.globl h_mfma_read_fixed
.p2align 8
.type h_mfma_read_fixed,@function
  h_mfma_read_fixed:
  s_load_dwordx2 s[4:5], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  v_mov_b32 v2, 0x0
  v_mov_b32 v3, 0x0
  v_mov_b32 v4, 0x0
  v_mov_b32 v5, 0x0
  s_nop 1
  v_mfma_f32_16x16x16_bf16 acc[0:3], v[2:3], v[4:5], 0x0
  s_nop 6
  v_accvgpr_read_b32 v6, acc0
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel h_mfma_read_fixed
  .amdhsa_next_free_sgpr 6
  .amdhsa_next_free_vgpr 12
  .amdhsa_accum_offset 8
  .amdhsa_group_segment_fixed_size 0
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_sgpr_workgroup_id_y 0
  .amdhsa_system_sgpr_workgroup_id_z 0
  .amdhsa_system_vgpr_workitem_id 0
.end_amdhsa_kernel
.rodata
.p2align 6
.amdgpu_metadata
amdhsa.version:
- 1
- 0
amdhsa.kernels:
- .name: 'h_mfma_read_fixed'
  .symbol: h_mfma_read_fixed.kd
  .kernarg_segment_size: 8
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 6
  .vgpr_count: 7
  .agpr_count: 4
  .max_flat_workgroup_size: 64
  .args:
  - .name: 'p0'
    .size: 8
    .value_kind: global_buffer
    .offset: 0
    .address_space: global
    .is_const: false
.end_amdgpu_metadata
