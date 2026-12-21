.text
.globl ln_rowwave
.p2align 8
.type ln_rowwave,@function
  ln_rowwave:
  s_load_dwordx2 s[4:5], s[0:1], 0x0
  s_load_dwordx2 s[6:7], s[0:1], 0x8
  s_load_dwordx2 s[8:9], s[0:1], 0x10
  s_load_dwordx2 s[10:11], s[0:1], 0x18
  s_load_dword s3, s[0:1], 0x20
  s_load_dword s12, s[0:1], 0x24
  s_load_dword s13, s[0:1], 0x28
  s_load_dword s14, s[0:1], 0x2c
  s_load_dword s15, s[0:1], 0x30
  s_load_dword s16, s[0:1], 0x34
  s_load_dword s17, s[0:1], 0x38
  s_load_dword s18, s[0:1], 0x3c
  v_lshrrev_b32 v2, 0x6, v0
  s_nop 1
  v_readfirstlane_b32 s19, v2
  s_lshl_b32 s20, s2, 0x2
  s_waitcnt lgkmcnt(0)
  s_add_u32 s19, s19, s20
  s_cmp_lt_u32 s19, s12
  s_cbranch_scc1 L_go
  s_endpgm
  L_go:
  v_and_b32 v2, 0x3f, v0
  v_lshlrev_b32 v1, 0x2, v2
  s_mul_i32 s21, s19, s3
  s_mul_hi_u32 s22, s19, s3
  s_add_u32 s24, s4, s21
  s_addc_u32 s25, s5, s22
  s_add_u32 s36, s10, s21
  s_addc_u32 s37, s11, s22
  s_mov_b32 s28, s6
  s_mov_b32 s29, s7
  s_mov_b32 s32, s8
  s_mov_b32 s33, s9
  s_mov_b32 s26, s3
  s_mov_b32 s27, 0x20000
  s_mov_b32 s30, s3
  s_mov_b32 s31, 0x20000
  s_mov_b32 s34, s3
  s_mov_b32 s35, 0x20000
  s_mov_b32 s38, s3
  s_mov_b32 s39, 0x20000
  v_mov_b32 v4, 0x0
  v_mov_b32 v5, 0x0
  s_mov_b32 s23, 0x0
  L_p1:
  buffer_load_dword v3, v1, s[24:27], s23 offen offset:0
  s_waitcnt vmcnt(0)
  v_add_f32 v4, v4, v3
  v_fma_f32 v5, v3, v3, v5
  s_add_u32 s23, s23, 0x100
  s_cmp_lt_u32 s23, s3
  s_cbranch_scc1 L_p1
  s_nop 1
  v_add_f32_dpp v4, v4, v4 row_shr:1 bound_ctrl:1
  v_add_f32_dpp v5, v5, v5 row_shr:1 bound_ctrl:1
  s_nop 1
  v_add_f32_dpp v4, v4, v4 row_shr:2 bound_ctrl:1
  v_add_f32_dpp v5, v5, v5 row_shr:2 bound_ctrl:1
  s_nop 1
  v_add_f32_dpp v4, v4, v4 row_shr:4 bound_ctrl:1
  v_add_f32_dpp v5, v5, v5 row_shr:4 bound_ctrl:1
  s_nop 1
  v_add_f32_dpp v4, v4, v4 row_shr:8 bound_ctrl:1
  v_add_f32_dpp v5, v5, v5 row_shr:8 bound_ctrl:1
  s_nop 1
  v_add_f32_dpp v4, v4, v4 row_bcast:15 row_mask:10
  v_add_f32_dpp v5, v5, v5 row_bcast:15 row_mask:10
  s_nop 1
  v_add_f32_dpp v4, v4, v4 row_bcast:31 row_mask:12
  v_add_f32_dpp v5, v5, v5 row_bcast:31 row_mask:12
  s_nop 1
  v_readlane_b32 s40, v4, 0x3f
  v_readlane_b32 s41, v5, 0x3f
  s_nop 4
  v_rcp_f32 v6, s13
  s_nop 1
  v_mul_f32 v7, s40, v6
  v_mov_b32 v11, s40
  v_fma_f32 v8, s14, v7, v11
  v_fma_f32 v7, v8, v6, v7
  v_sub_f32 v8, 0x0, v11
  v_fma_f32 v10, v8, v7, s41
  v_rcp_f32 v6, s15
  s_nop 1
  v_mul_f32 v8, v10, v6
  v_fma_f32 v9, s16, v8, v10
  v_fma_f32 v10, v9, v6, v8
  v_max_f32 v10, 0x0, v10
  v_sqrt_f32 v10, v10
  s_nop 1
  v_add_f32 v10, s17, v10
  v_rcp_f32 v9, v10
  s_nop 1
  v_sub_f32 v8, 0x0, v10
  v_fma_f32 v6, v8, v9, 1.0
  v_fma_f32 v9, v6, v9, v9
  s_mov_b32 s23, 0x0
  L_p2:
  buffer_load_dword v3, v1, s[24:27], s23 offen offset:0
  buffer_load_dword v12, v1, s[28:31], s23 offen offset:0
  buffer_load_dword v13, v1, s[32:35], s23 offen offset:0
  s_waitcnt vmcnt(2)
  v_sub_f32 v3, v3, v7
  v_mul_f32 v3, v3, v9
  s_waitcnt vmcnt(0)
  v_fma_f32 v3, v12, v3, v13
  buffer_store_dword v3, v1, s[36:39], s23 offen offset:0
  s_add_u32 s23, s23, 0x100
  s_cmp_lt_u32 s23, s3
  s_nop 1
  s_cbranch_scc1 L_p2
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel ln_rowwave
  .amdhsa_next_free_sgpr 42
  .amdhsa_next_free_vgpr 16
  .amdhsa_accum_offset 16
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
- .name: 'ln_rowwave'
  .symbol: ln_rowwave.kd
  .kernarg_segment_size: 64
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 42
  .vgpr_count: 14
  .agpr_count: 0
  .max_flat_workgroup_size: 256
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
  - .name: 'row_bytes'
    .size: 4
    .value_kind: by_value
    .offset: 32
  - .name: 'm_rows'
    .size: 4
    .value_kind: by_value
    .offset: 36
  - .name: 'nf'
    .size: 4
    .value_kind: by_value
    .offset: 40
  - .name: 'neg_nf'
    .size: 4
    .value_kind: by_value
    .offset: 44
  - .name: 'nm1'
    .size: 4
    .value_kind: by_value
    .offset: 48
  - .name: 'neg_nm1'
    .size: 4
    .value_kind: by_value
    .offset: 52
  - .name: 'eps_f'
    .size: 4
    .value_kind: by_value
    .offset: 56
  - .name: 'unused_pad'
    .size: 4
    .value_kind: by_value
    .offset: 60
.end_amdgpu_metadata
