.text
.globl c_never_written_addr_fixed
.p2align 8
.type c_never_written_addr_fixed,@function
  c_never_written_addr_fixed:
  s_load_dwordx2 s[4:5], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b64 s[20:21], s[4:5]
  v_lshlrev_b32 v1, 0x2, v0
  global_store_dword v1, v0, s[20:21]
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel c_never_written_addr_fixed
  .amdhsa_next_free_sgpr 22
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
- .name: 'c_never_written_addr_fixed'
  .symbol: c_never_written_addr_fixed.kd
  .kernarg_segment_size: 8
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 22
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
