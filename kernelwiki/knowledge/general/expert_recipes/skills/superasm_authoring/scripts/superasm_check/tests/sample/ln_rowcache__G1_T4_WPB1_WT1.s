.text
.globl ln_rowcache
.p2align 8
.type ln_rowcache,@function
  ln_rowcache:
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
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s19, s2
  s_cmp_lt_u32 s19, s12
  s_cbranch_scc1 L_go
  s_endpgm
  L_go:
  v_and_b32 v2, 0x3f, v0
  v_lshlrev_b32 v1, 0x4, v2
  s_mul_i32 s20, s19, s3
  s_mul_hi_u32 s21, s19, s3
  s_add_u32 s24, s4, s20
  s_addc_u32 s25, s5, s21
  s_add_u32 s36, s10, s20
  s_addc_u32 s37, s11, s21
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
  v_mov_b32 v20, 0x0
  v_mov_b32 v24, 0x0
  v_mov_b32 v21, 0x0
  v_mov_b32 v25, 0x0
  v_mov_b32 v22, 0x0
  v_mov_b32 v26, 0x0
  v_mov_b32 v23, 0x0
  v_mov_b32 v27, 0x0
  s_mov_b32 s22, 0x0
  s_mov_b32 s23, 0x0
  buffer_load_dwordx4 v[4:7], v1, s[24:27], s23 offen offset:0
  buffer_load_dwordx4 v[8:11], v1, s[24:27], s23 offen offset:1024
  buffer_load_dwordx4 v[12:15], v1, s[24:27], s23 offen offset:2048
  buffer_load_dwordx4 v[16:19], v1, s[24:27], s23 offen offset:3072
  buffer_load_dwordx4 v[28:31], v1, s[28:31], s23 offen offset:0
  buffer_load_dwordx4 v[36:39], v1, s[32:35], s23 offen offset:0
  s_waitcnt vmcnt(5)
  v_add_f32 v20, v20, v4
  v_fma_f32 v24, v4, v4, v24
  v_add_f32 v21, v21, v5
  v_fma_f32 v25, v5, v5, v25
  v_add_f32 v22, v22, v6
  v_fma_f32 v26, v6, v6, v26
  v_add_f32 v23, v23, v7
  v_fma_f32 v27, v7, v7, v27
  s_waitcnt vmcnt(4)
  v_add_f32 v20, v20, v8
  v_fma_f32 v24, v8, v8, v24
  v_add_f32 v21, v21, v9
  v_fma_f32 v25, v9, v9, v25
  v_add_f32 v22, v22, v10
  v_fma_f32 v26, v10, v10, v26
  v_add_f32 v23, v23, v11
  v_fma_f32 v27, v11, v11, v27
  s_waitcnt vmcnt(3)
  v_add_f32 v20, v20, v12
  v_fma_f32 v24, v12, v12, v24
  v_add_f32 v21, v21, v13
  v_fma_f32 v25, v13, v13, v25
  v_add_f32 v22, v22, v14
  v_fma_f32 v26, v14, v14, v26
  v_add_f32 v23, v23, v15
  v_fma_f32 v27, v15, v15, v27
  s_waitcnt vmcnt(2)
  v_add_f32 v20, v20, v16
  v_fma_f32 v24, v16, v16, v24
  v_add_f32 v21, v21, v17
  v_fma_f32 v25, v17, v17, v25
  v_add_f32 v22, v22, v18
  v_fma_f32 v26, v18, v18, v26
  v_add_f32 v23, v23, v19
  v_fma_f32 v27, v19, v19, v27
  v_add_f32 v20, v20, v22
  v_add_f32 v21, v21, v23
  v_add_f32 v20, v20, v21
  v_add_f32 v24, v24, v26
  v_add_f32 v25, v25, v27
  v_add_f32 v24, v24, v25
  s_nop 1
  v_add_f32_dpp v20, v20, v20 row_shr:1 bound_ctrl:1
  v_add_f32_dpp v24, v24, v24 row_shr:1 bound_ctrl:1
  s_nop 1
  v_add_f32_dpp v20, v20, v20 row_shr:2 bound_ctrl:1
  v_add_f32_dpp v24, v24, v24 row_shr:2 bound_ctrl:1
  s_nop 1
  v_add_f32_dpp v20, v20, v20 row_shr:4 bound_ctrl:1
  v_add_f32_dpp v24, v24, v24 row_shr:4 bound_ctrl:1
  s_nop 1
  v_add_f32_dpp v20, v20, v20 row_shr:8 bound_ctrl:1
  v_add_f32_dpp v24, v24, v24 row_shr:8 bound_ctrl:1
  s_nop 1
  v_add_f32_dpp v20, v20, v20 row_bcast:15 row_mask:10
  v_add_f32_dpp v24, v24, v24 row_bcast:15 row_mask:10
  s_nop 1
  v_add_f32_dpp v20, v20, v20 row_bcast:31 row_mask:12
  v_add_f32_dpp v24, v24, v24 row_bcast:31 row_mask:12
  s_nop 1
  v_readlane_b32 s40, v20, 0x3f
  v_readlane_b32 s41, v24, 0x3f
  s_nop 4
  v_rcp_f32 v3, s13
  s_nop 1
  v_mul_f32 v44, s40, v3
  v_mov_b32 v48, s40
  v_fma_f32 v45, s14, v44, v48
  v_fma_f32 v44, v45, v3, v44
  v_sub_f32 v45, 0x0, v48
  v_fma_f32 v47, v45, v44, s41
  v_rcp_f32 v3, s15
  s_nop 1
  v_mul_f32 v45, v47, v3
  v_fma_f32 v46, s16, v45, v47
  v_fma_f32 v47, v46, v3, v45
  v_max_f32 v47, 0x0, v47
  v_sqrt_f32 v47, v47
  s_nop 1
  v_add_f32 v47, s17, v47
  v_rcp_f32 v46, v47
  s_nop 1
  v_sub_f32 v45, 0x0, v47
  v_fma_f32 v3, v45, v46, 1.0
  v_fma_f32 v46, v3, v46, v46
  buffer_load_dwordx4 v[32:35], v1, s[28:31], s23 offen offset:1024
  buffer_load_dwordx4 v[40:43], v1, s[32:35], s23 offen offset:1024
  s_waitcnt vmcnt(2)
  v_sub_f32 v4, v4, v44
  v_mul_f32 v4, v4, v46
  v_fma_f32 v4, v28, v4, v36
  v_sub_f32 v5, v5, v44
  v_mul_f32 v5, v5, v46
  v_fma_f32 v5, v29, v5, v37
  v_sub_f32 v6, v6, v44
  v_mul_f32 v6, v6, v46
  v_fma_f32 v6, v30, v6, v38
  v_sub_f32 v7, v7, v44
  v_mul_f32 v7, v7, v46
  v_fma_f32 v7, v31, v7, v39
  buffer_store_dwordx4 v[4:7], v1, s[36:39], s23 offen offset:0 sc0 sc1
  buffer_load_dwordx4 v[28:31], v1, s[28:31], s23 offen offset:2048
  buffer_load_dwordx4 v[36:39], v1, s[32:35], s23 offen offset:2048
  s_waitcnt vmcnt(3)
  v_sub_f32 v8, v8, v44
  v_mul_f32 v8, v8, v46
  v_fma_f32 v8, v32, v8, v40
  v_sub_f32 v9, v9, v44
  v_mul_f32 v9, v9, v46
  v_fma_f32 v9, v33, v9, v41
  v_sub_f32 v10, v10, v44
  v_mul_f32 v10, v10, v46
  v_fma_f32 v10, v34, v10, v42
  v_sub_f32 v11, v11, v44
  v_mul_f32 v11, v11, v46
  v_fma_f32 v11, v35, v11, v43
  buffer_store_dwordx4 v[8:11], v1, s[36:39], s23 offen offset:1024 sc0 sc1
  buffer_load_dwordx4 v[32:35], v1, s[28:31], s23 offen offset:3072
  buffer_load_dwordx4 v[40:43], v1, s[32:35], s23 offen offset:3072
  s_waitcnt vmcnt(3)
  v_sub_f32 v12, v12, v44
  v_mul_f32 v12, v12, v46
  v_fma_f32 v12, v28, v12, v36
  v_sub_f32 v13, v13, v44
  v_mul_f32 v13, v13, v46
  v_fma_f32 v13, v29, v13, v37
  v_sub_f32 v14, v14, v44
  v_mul_f32 v14, v14, v46
  v_fma_f32 v14, v30, v14, v38
  v_sub_f32 v15, v15, v44
  v_mul_f32 v15, v15, v46
  v_fma_f32 v15, v31, v15, v39
  buffer_store_dwordx4 v[12:15], v1, s[36:39], s23 offen offset:2048 sc0 sc1
  s_waitcnt vmcnt(1)
  v_sub_f32 v16, v16, v44
  v_mul_f32 v16, v16, v46
  v_fma_f32 v16, v32, v16, v40
  v_sub_f32 v17, v17, v44
  v_mul_f32 v17, v17, v46
  v_fma_f32 v17, v33, v17, v41
  v_sub_f32 v18, v18, v44
  v_mul_f32 v18, v18, v46
  v_fma_f32 v18, v34, v18, v42
  v_sub_f32 v19, v19, v44
  v_mul_f32 v19, v19, v46
  v_fma_f32 v19, v35, v19, v43
  buffer_store_dwordx4 v[16:19], v1, s[36:39], s23 offen offset:3072 sc0 sc1
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel ln_rowcache
  .amdhsa_next_free_sgpr 42
  .amdhsa_next_free_vgpr 52
  .amdhsa_accum_offset 52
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
- .name: 'ln_rowcache'
  .symbol: ln_rowcache.kd
  .kernarg_segment_size: 64
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 42
  .vgpr_count: 49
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
