.text
.globl c13_kernarg_y_fixed
.p2align 8
.type c13_kernarg_y_fixed,@function
  c13_kernarg_y_fixed:
  s_load_dwordx4 s[4:7], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel c13_kernarg_y_fixed
  .amdhsa_next_free_sgpr 8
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
- .name: 'c13_kernarg_y_fixed'
  .symbol: c13_kernarg_y_fixed.kd
  .kernarg_segment_size: 16
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 8
  .vgpr_count: 0
  .agpr_count: 0
  .max_flat_workgroup_size: 64
  .args:
  - .name: 'x_ptr'
    .size: 8
    .value_kind: global_buffer
    .offset: 0
    .address_space: global
    .is_const: true
  - .name: 'y_ptr'
    .size: 8
    .value_kind: global_buffer
    .offset: 8
    .address_space: global
    .is_const: false
.end_amdgpu_metadata
