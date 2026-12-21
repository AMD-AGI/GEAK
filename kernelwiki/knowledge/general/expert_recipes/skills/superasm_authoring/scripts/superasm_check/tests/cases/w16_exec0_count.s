.text
.globl w16_exec0_count
.p2align 8
.type w16_exec0_count,@function
  w16_exec0_count:
  s_load_dwordx2 s[4:5], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32 v1, 0x2, v0
  global_load_dword v2, v1, s[4:5]
  s_mov_b64 s[12:13], exec
  v_cmpx_gt_u32_e64 s[14:15], 0x3, v0
  global_load_dword v3, v1, s[4:5] offset:256
  s_mov_b64 exec, s[12:13]
  s_waitcnt vmcnt(1)
  v_add_u32 v4, 0x1, v2
  s_waitcnt vmcnt(0)
  global_store_dword v1, v4, s[4:5]
  global_store_dword v1, v3, s[4:5] offset:256
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel w16_exec0_count
  .amdhsa_next_free_sgpr 16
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
- .name: 'w16_exec0_count'
  .symbol: w16_exec0_count.kd
  .kernarg_segment_size: 8
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 16
  .vgpr_count: 5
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
