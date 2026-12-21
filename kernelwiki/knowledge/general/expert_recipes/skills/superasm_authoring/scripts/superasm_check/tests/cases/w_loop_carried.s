.text
.globl w_loop_carried
.p2align 8
.type w_loop_carried,@function
  w_loop_carried:
  s_load_dwordx2 s[4:5], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32 v1, 0x2, v0
  s_mov_b32 s10, 0x0
  v_mov_b32 v2, 0x0
  v_mov_b32 v3, 0x0
  loop:
  v_add_u32 v3, v3, v2
  global_load_dword v2, v1, s[4:5]
  s_add_u32 s10, s10, 0x1
  s_cmp_lt_u32 s10, 0x8
  s_cbranch_scc1 loop
  s_waitcnt vmcnt(0)
  global_store_dword v1, v3, s[4:5]
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel w_loop_carried
  .amdhsa_next_free_sgpr 11
  .amdhsa_next_free_vgpr 4
  .amdhsa_accum_offset 4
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
- .name: 'w_loop_carried'
  .symbol: w_loop_carried.kd
  .kernarg_segment_size: 8
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 11
  .vgpr_count: 4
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
