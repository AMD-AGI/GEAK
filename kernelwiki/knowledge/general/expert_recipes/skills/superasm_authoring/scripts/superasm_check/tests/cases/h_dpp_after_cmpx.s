.text
.globl h_dpp_after_cmpx
.p2align 8
.type h_dpp_after_cmpx,@function
  h_dpp_after_cmpx:
  s_load_dwordx2 s[4:5], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  v_add_u32 v3, 0x1, v0
  s_nop 1
  v_cmpx_gt_u32_e64 s[8:9], 0x20, v0
  v_mov_b32_dpp v2, v3 quad_perm:[1, 0, 3, 2] row_mask:15 bank_mask:15
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel h_dpp_after_cmpx
  .amdhsa_next_free_sgpr 10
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
- .name: 'h_dpp_after_cmpx'
  .symbol: h_dpp_after_cmpx.kd
  .kernarg_segment_size: 8
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 10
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
