.text
.globl ln_lane4
.p2align 8
.type ln_lane4,@function
  ln_lane4:
  s_load_dwordx2 s[4:5], s[0:1], 0x0
  s_load_dwordx2 s[6:7], s[0:1], 0x8
  s_load_dwordx2 s[8:9], s[0:1], 0x10
  s_load_dwordx2 s[10:11], s[0:1], 0x18
  s_load_dword s3, s[0:1], 0x20
  s_load_dword s12, s[0:1], 0x24
  s_waitcnt lgkmcnt(0)
  s_load_dwordx4 s[16:19], s[6:7], 0x0
  s_load_dwordx4 s[20:23], s[8:9], 0x0
  s_mov_b32 s24, s4
  s_mov_b32 s25, s5
  s_mov_b32 s26, s3
  s_mov_b32 s27, 0x20000
  s_mov_b32 s28, s10
  s_mov_b32 s29, s11
  s_mov_b32 s30, s3
  s_mov_b32 s31, 0x20000
  s_mul_i32 s13, s2, 0x400
  v_lshlrev_b32 v1, 0x4, v0
  buffer_load_dwordx4 v[4:7], v1, s[24:27], s13 offen
  s_waitcnt vmcnt(0)
  v_add_f32 v2, v4, v6
  v_add_f32 v3, v5, v7
  v_add_f32 v2, v2, v3
  v_mul_f32 v8, v4, v4
  v_mul_f32 v15, v6, v6
  v_add_f32 v8, v8, v15
  v_mul_f32 v9, v5, v5
  v_mul_f32 v15, v7, v7
  v_add_f32 v9, v9, v15
  v_add_f32 v8, v8, v9
  v_mul_f32 v10, 0.25, v2
  v_sub_f32 v11, 0x0, v2
  v_fma_f32 v12, v11, v10, v8
  v_mov_b32 v16, 3.0
  v_rcp_f32 v14, v16
  s_nop 1
  v_mul_f32 v11, v12, v14
  v_mov_b32 v15, -3.0
  v_fma_f32 v13, v15, v11, v12
  v_fma_f32 v12, v13, v14, v11
  v_max_f32 v12, 0x0, v12
  v_sqrt_f32 v12, v12
  s_nop 1
  v_add_f32 v12, s12, v12
  v_rcp_f32 v13, v12
  s_nop 1
  v_sub_f32 v11, 0x0, v12
  v_fma_f32 v14, v11, v13, 1.0
  v_fma_f32 v13, v14, v13, v13
  s_waitcnt lgkmcnt(0)
  v_sub_f32 v4, v4, v10
  v_mul_f32 v4, v4, v13
  v_mov_b32 v15, s20
  v_fma_f32 v4, s16, v4, v15
  v_sub_f32 v5, v5, v10
  v_mul_f32 v5, v5, v13
  v_mov_b32 v15, s21
  v_fma_f32 v5, s17, v5, v15
  v_sub_f32 v6, v6, v10
  v_mul_f32 v6, v6, v13
  v_mov_b32 v15, s22
  v_fma_f32 v6, s18, v6, v15
  v_sub_f32 v7, v7, v10
  v_mul_f32 v7, v7, v13
  v_mov_b32 v15, s23
  v_fma_f32 v7, s19, v7, v15
  buffer_store_dwordx4 v[4:7], v1, s[28:31], s13 offen
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel ln_lane4
  .amdhsa_next_free_sgpr 32
  .amdhsa_next_free_vgpr 20
  .amdhsa_accum_offset 20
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
- .name: 'ln_lane4'
  .symbol: ln_lane4.kd
  .kernarg_segment_size: 40
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 32
  .vgpr_count: 17
  .agpr_count: 0
  .max_flat_workgroup_size: 64
  .args:
  - .name: 'x_ptr'
    .size: 8
    .value_kind: global_buffer
    .offset: 0
    .address_space: global
    .is_const: false
  - .name: 'g_ptr'
    .size: 8
    .value_kind: global_buffer
    .offset: 8
    .address_space: global
    .is_const: false
  - .name: 'b_ptr'
    .size: 8
    .value_kind: global_buffer
    .offset: 16
    .address_space: global
    .is_const: false
  - .name: 'o_ptr'
    .size: 8
    .value_kind: global_buffer
    .offset: 24
    .address_space: global
    .is_const: false
  - .name: 'total_bytes'
    .size: 4
    .value_kind: by_value
    .offset: 32
  - .name: 'eps_f'
    .size: 4
    .value_kind: by_value
    .offset: 36
.end_amdgpu_metadata
