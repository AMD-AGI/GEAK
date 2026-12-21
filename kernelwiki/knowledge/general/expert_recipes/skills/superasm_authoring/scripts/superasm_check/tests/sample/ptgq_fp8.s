.text
.globl ptgq_fp8
.p2align 8
.type ptgq_fp8,@function
  ptgq_fp8:
  s_load_dwordx2 s[4:5], s[0:1], 0x0
  s_load_dwordx2 s[6:7], s[0:1], 0x8
  s_load_dwordx2 s[8:9], s[0:1], 0x10
  s_load_dword s10, s[0:1], 0x1c
  s_load_dword s11, s[0:1], 0x20
  s_load_dword s12, s[0:1], 0x24
  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1
  v_lshlrev_b32 v1, 0x2, v0
  v_lshlrev_b32 v2, 0x1, v0
  s_waitcnt lgkmcnt(0)
  s_mul_i32 s14, s2, s11
  s_mul_hi_u32 s15, s2, s11
  s_lshl_b32 s16, s3, 0x7
  s_add_u32 s14, s14, s16
  s_addc_u32 s15, s15, 0x0
  s_lshl_b64 s[14:15], s[14:15], 0x1
  s_add_u32 s4, s4, s14
  s_addc_u32 s5, s5, s15
  global_load_dword v3, v1, s[4:5]
  s_mul_i32 s14, s2, s10
  s_mul_hi_u32 s15, s2, s10
  s_add_u32 s14, s14, s16
  s_addc_u32 s15, s15, 0x0
  s_add_u32 s6, s6, s14
  s_addc_u32 s7, s7, s15
  s_lshr_b32 s17, s10, 0x7
  s_mul_i32 s14, s2, s17
  s_mul_hi_u32 s15, s2, s17
  s_add_u32 s14, s14, s3
  s_addc_u32 s15, s15, 0x0
  s_lshl_b64 s[14:15], s[14:15], 0x2
  s_add_u32 s8, s8, s14
  s_addc_u32 s9, s9, s15
  s_mov_b32 s18, 0xc3600000
  v_mov_b32 v4, 0x43600000
  v_max_f32_e64 v5, s12, s12
  s_waitcnt vmcnt(0)
  v_and_b32 v6, 0xffff0000, v3
  v_lshlrev_b32 v7, 0x10, v3
  v_max_f32_e64 v8, abs(v6), abs(v6)
  v_max_f32_e64 v9, abs(v7), abs(v7)
  v_max_f32 v8, v9, v8
  s_nop 1
  v_mov_b32_dpp v9, v8 row_shr:8 row_mask:15 bank_mask:15 bound_ctrl:1
  v_max_f32 v9, v9, v9
  v_max_f32 v8, v8, v9
  s_nop 1
  v_mov_b32_dpp v9, v8 row_shr:4 row_mask:15 bank_mask:15 bound_ctrl:1
  v_max_f32 v9, v9, v9
  v_max_f32 v8, v8, v9
  s_nop 1
  v_mov_b32_dpp v9, v8 row_shr:2 row_mask:15 bank_mask:15 bound_ctrl:1
  v_max_f32 v9, v9, v9
  v_max_f32 v8, v8, v9
  s_nop 1
  v_mov_b32_dpp v9, v8 row_shr:1 row_mask:15 bank_mask:15 bound_ctrl:1
  v_max_f32 v9, v9, v9
  v_max_f32 v8, v8, v9
  v_mov_b32 v9, v8
  s_nop 1
  v_mov_b32_dpp v9, v9 row_bcast:15 row_mask:10 bank_mask:15 bound_ctrl:1
  v_max_f32 v9, v9, v9
  v_max_f32 v8, v8, v9
  s_nop 1
  v_mov_b32_dpp v9, v8 row_bcast:31 row_mask:15 bank_mask:15 bound_ctrl:1
  v_max_f32 v9, v9, v9
  v_max_f32 v8, v8, v9
  s_nop 1
  v_readlane_b32 s24, v8, 0x3f
  s_nop 1
  v_max_f32_e64 v10, s24, s24
  v_max_f32 v10, v10, v5
  v_mul_f32 v10, 0x3b924925, v10
  v_div_scale_f32 v11, s[22:23], v10, v10, v7
  v_div_scale_f32 v12, s[22:23], v10, v10, v6
  v_rcp_f32 v13, v11
  v_rcp_f32 v14, v12
  v_div_scale_f32 v15, vcc, v7, v10, v7
  v_fma_f32 v17, neg(v11), v13, 1.0
  v_fma_f32 v18, neg(v12), v14, 1.0
  v_fmac_f32 v13, v17, v13
  v_div_scale_f32 v16, s[22:23], v6, v10, v6
  v_fmac_f32 v14, v18, v14
  v_mul_f32 v19, v15, v13
  v_mul_f32 v20, v16, v14
  v_fma_f32 v21, neg(v11), v19, v15
  v_fma_f32 v22, neg(v12), v20, v16
  v_fmac_f32 v19, v21, v13
  v_fmac_f32 v20, v22, v14
  v_fma_f32 v11, neg(v11), v19, v15
  v_fma_f32 v12, neg(v12), v20, v16
  v_div_fmas_f32 v11, v11, v13, v19
  s_mov_b64 vcc, s[22:23]
  v_div_fixup_f32 v11, v11, v10, v7
  v_div_fmas_f32 v12, v12, v14, v20
  v_div_fixup_f32 v12, v12, v10, v6
  v_med3_f32 v11, v11, s18, v4
  v_med3_f32 v12, v12, s18, v4
  v_cvt_pk_fp8_f32 v23, v11, v12
  global_store_short v2, v23, s[6:7]
  v_cmp_eq_u32 vcc, 0x0, v0
  s_and_saveexec_b64 s[20:21], vcc
  s_cbranch_execz done
  v_mov_b32 v24, 0x0
  global_store_dword v24, v10, s[8:9]
  done:
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel ptgq_fp8
  .amdhsa_next_free_sgpr 25
  .amdhsa_next_free_vgpr 28
  .amdhsa_accum_offset 28
  .amdhsa_group_segment_fixed_size 0
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_sgpr_workgroup_id_y 1
  .amdhsa_system_sgpr_workgroup_id_z 0
  .amdhsa_system_vgpr_workitem_id 0
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
  .amdhsa_ieee_mode 1
  .amdhsa_dx10_clamp 1
.end_amdhsa_kernel
.rodata
.p2align 6
.amdgpu_metadata
amdhsa.version:
- 1
- 0
amdhsa.kernels:
- .name: 'ptgq_fp8'
  .symbol: ptgq_fp8.kd
  .kernarg_segment_size: 40
  .group_segment_fixed_size: 0
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 64
  .sgpr_count: 27
  .vgpr_count: 25
  .agpr_count: 0
  .max_flat_workgroup_size: 64
  .args:
  - .name: 'y_ptr'
    .size: 8
    .value_kind: global_buffer
    .offset: 0
    .address_space: global
    .is_const: true
  - .name: 'yq_ptr'
    .size: 8
    .value_kind: global_buffer
    .offset: 8
    .address_space: global
    .is_const: false
  - .name: 'ys_ptr'
    .size: 8
    .value_kind: global_buffer
    .offset: 16
    .address_space: global
    .is_const: false
  - .name: 'group_size'
    .size: 4
    .value_kind: by_value
    .offset: 24
  - .name: 'num_cols'
    .size: 4
    .value_kind: by_value
    .offset: 28
  - .name: 'row_stride'
    .size: 4
    .value_kind: by_value
    .offset: 32
  - .name: 'eps'
    .size: 4
    .value_kind: by_value
    .offset: 36
.end_amdgpu_metadata
