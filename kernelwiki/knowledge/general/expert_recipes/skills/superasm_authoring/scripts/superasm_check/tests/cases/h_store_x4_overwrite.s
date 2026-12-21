.text
.globl h_store_x4_overwrite
.p2align 8
.type h_store_x4_overwrite,@function
  h_store_x4_overwrite:
  s_load_dwordx2 s[4:5], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32 v1, 0x4, v0
  v_mov_b32 v4, 0x1
  v_mov_b32 v5, 0x2
  v_mov_b32 v6, 0x3
  v_mov_b32 v7, 0x4
  global_store_dwordx4 v1, v[4:7], s[4:5]
  v_mov_b32 v4, 0x0
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel h_store_x4_overwrite
  .amdhsa_next_free_sgpr 6
  .amdhsa_next_free_vgpr 8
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
- .name: 'h_store_x4_overwrite'
  .symbol: h_store_x4_overwrite.kd
  .kernarg_segment_size: 8
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 6
  .vgpr_count: 8
  .agpr_count: 0
  .max_flat_workgroup_size: 64
  .args:
  - .name: 'p0'
    .size: 8
    .value_kind: global_buffer
    .offset: 0
    .address_space: global
    .is_const: false
.end_amdgpu_metadata
