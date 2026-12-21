.text
.globl h_sgpr_valu_mask
.p2align 8
.type h_sgpr_valu_mask,@function
  h_sgpr_valu_mask:
  s_load_dwordx2 s[4:5], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_u32_e64 s[8:9], v0, 0x3
  v_cndmask_b32_e64 v1, 0x0, v0, s[8:9]
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel h_sgpr_valu_mask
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
- .name: 'h_sgpr_valu_mask'
  .symbol: h_sgpr_valu_mask.kd
  .kernarg_segment_size: 8
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 10
  .vgpr_count: 2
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
