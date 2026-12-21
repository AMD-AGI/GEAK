# superasm_check — minimal superasm reproductions of the pitfalls the checker must catch, each buggy case with a
# FIXED twin that must come out clean. The committed fixtures in tests/cases/ are str(KernelFile) of these builders
# (superasm 0.0.5, no hiprtc, no GPU); `python -m superasm_check.tests.run_cases --rebuild` regenerates them and
# needs superasm (Python >= 3.12). Without superasm this module still loads, so the expectations stay readable.
from __future__ import annotations

try:
    from superasm.gen.cdna3_isa import *        # noqa: F401,F403
    from superasm.kerneldesc import *           # noqa: F401,F403
    HAVE_SUPERASM = True
except Exception:  # noqa: BLE001 — Python < 3.12 or superasm not installed: fixtures only
    HAVE_SUPERASM = False

    class _Stub:
        def __getattr__(self, name):
            return self

        def __call__(self, *a, **k):
            return self

    DbgOptions = _Stub()

    def kernel(*a, **k):
        return lambda fn: fn

CASES: dict[str, dict] = {}


def case(name, expect, absent=(), launch=None, fixed_of=None, superasm_asserts=False):
    """expect: rule ids that must be reported (severity error unless 'RULE:warn'/'RULE:info');
    absent: rule ids that must NOT be reported (default for a fixed twin: every expected rule of the buggy one)."""
    def deco(fn):
        CASES[name] = {"builder": fn, "expect": tuple(expect), "absent": tuple(absent), "launch": launch,
                       "fixed_of": fixed_of, "superasm_asserts": superasm_asserts}
        return fn
    return deco


def _std(func, nargs=1):
    """common prologue: kernarg ptr s[0:1], wg id s2; returns (s, v)"""
    s = sregs(102)
    v = vregs(64)
    for i in range(nargs):
        func.add_arg(f"p{i}", ValueKindV3.GlobalBuffer, size=8, address_space=AddressSpaceV3.Global, is_const=False)
    s_load_dwordx2(s[4:5], s[0:1], 0)
    s_waitcnt(lgkmcnt(0))
    return s, v


# ============================================================================================ constraints (T2)
@case("c12_vop3_literal", ["CS-VOP3-LITERAL"])
@kernel(dbg_options=DbgOptions.Non)
def c12_vop3_literal(func: Function):
    s, v = _std(func)
    v_cvt_f32_u32(v[1], v[0])
    v_med3_f32(v[1], v[1], -224.0, 224.0)          # pitfall #12: literals in VOP3
    s_endpgm()


@case("c12_vop3_literal_fixed", [], ["CS-VOP3-LITERAL", "CS-ASM"], fixed_of="c12_vop3_literal")
@kernel(dbg_options=DbgOptions.Non)
def c12_vop3_literal_fixed(func: Function):
    s, v = _std(func)
    v_cvt_f32_u32(v[1], v[0])
    s_mov_b32(s[8], -224.0)
    v_mov_b32(v[2], 224.0)
    v_med3_f32(v[1], v[1], s[8], v[2])
    s_endpgm()


@case("c_const_bus", ["CS-CONST-BUS"])
@kernel(dbg_options=DbgOptions.Non)
def c_const_bus(func: Function):
    s, v = _std(func)
    v_add_f32_e64(v[1], s[4], s[5])                # two SGPRs on the constant bus
    s_endpgm()


@case("c_const_bus_mask", ["CS-CONST-BUS"])
@kernel(dbg_options=DbgOptions.Non)
def c_const_bus_mask(func: Function):
    s, v = _std(func)
    v_cmp_gt_u32_e64(s[8:9], v[0], 3)
    s_nop(1)
    v_cndmask_b32_e64(v[1], s[4], v[0], s[8:9])    # SGPR source + SGPR mask
    s_endpgm()


@case("c_const_bus_fixed", [], ["CS-CONST-BUS", "CS-ASM"], fixed_of="c_const_bus")
@kernel(dbg_options=DbgOptions.Non)
def c_const_bus_fixed(func: Function):
    s, v = _std(func)
    v_mov_b32(v[2], s[5])
    v_add_f32_e64(v[1], s[4], v[2])
    s_endpgm()


@case("c13_kernarg_y", ["CS-KERNARG-NAME"])
@kernel(dbg_options=DbgOptions.Non)
def c13_kernarg_y(func: Function):
    s = sregs(102)
    func.add_arg("x", ValueKindV3.GlobalBuffer, size=8, address_space=AddressSpaceV3.Global, is_const=True)
    func.add_arg("y", ValueKindV3.GlobalBuffer, size=8, address_space=AddressSpaceV3.Global, is_const=False)
    s_load_dwordx4(s[4:7], s[0:1], 0)
    s_waitcnt(lgkmcnt(0))
    s_endpgm()


@case("c13_kernarg_y_fixed", [], ["CS-KERNARG-NAME"], fixed_of="c13_kernarg_y")
@kernel(dbg_options=DbgOptions.Non)
def c13_kernarg_y_fixed(func: Function):
    s = sregs(102)
    func.add_arg("x_ptr", ValueKindV3.GlobalBuffer, size=8, address_space=AddressSpaceV3.Global, is_const=True)
    func.add_arg("y_ptr", ValueKindV3.GlobalBuffer, size=8, address_space=AddressSpaceV3.Global, is_const=False)
    s_load_dwordx4(s[4:7], s[0:1], 0)
    s_waitcnt(lgkmcnt(0))
    s_endpgm()


@case("c25_lds_too_small", ["CS-LDS-BOUND"], launch={"block": [256, 1, 1]})
@kernel(workgroup_size=256, lds_size=512, dbg_options=DbgOptions.Non)
def c25_lds_too_small(func: Function):
    s, v = _std(func)
    v_lshlrev_b32(v[1], 2, v[0])                   # tid*4: 1024 bytes needed (epilogue staging, pitfall #25)
    ds_write_b32(v[1], v[0])
    s_waitcnt(lgkmcnt(0))
    s_endpgm()


@case("c25_lds_too_small_fixed", [], ["CS-LDS-BOUND", "CS-LDS-MAYBE"], launch={"block": [256, 1, 1]},
      fixed_of="c25_lds_too_small")
@kernel(workgroup_size=256, lds_size=1024, dbg_options=DbgOptions.Non)
def c25_lds_too_small_fixed(func: Function):
    s, v = _std(func)
    v_lshlrev_b32(v[1], 2, v[0])
    ds_write_b32(v[1], v[0])
    s_waitcnt(lgkmcnt(0))
    s_endpgm()


@case("c25_lds_offset_epilogue", ["CS-LDS-BOUND"], launch={"block": [64, 1, 1]})
@kernel(workgroup_size=64, lds_size=1024, dbg_options=DbgOptions.Non)
def c25_lds_offset_epilogue(func: Function):
    s, v = _std(func)
    v_lshlrev_b32(v[1], 4, v[0])                   # 16 B per lane = 1024 B ...
    for i in range(4, 8):
        v_mov_b32(v[i], v[0])
    ds_write_b128(v[1], v[4:7], offset16=512)      # ... at a +512 B staging offset -> needs 1536
    s_waitcnt(lgkmcnt(0))
    s_endpgm()


@case("c25_lds_undeclared", ["CS-LDS-UNDECLARED"], superasm_asserts=True)   # superasm finalize asserts already
@kernel(workgroup_size=64, dbg_options=DbgOptions.Non)
def c25_lds_undeclared(func: Function):
    s, v = _std(func)
    v_lshlrev_b32(v[1], 2, v[0])
    ds_write_b32(v[1], v[0])
    s_waitcnt(lgkmcnt(0))
    s_endpgm()


@case("c_user_sgpr_wgid_y", ["CS-USER-SGPR"])
@kernel(dbg_options=DbgOptions.Non)
def c_user_sgpr_wgid_y(func: Function):
    s, v = _std(func)
    s_mul_i32(s[8], s[3], 64)                      # assumes workgroup_id_y in s3; only x (s2) is enabled
    v_mov_b32(v[1], s[8])
    s_endpgm()


@case("c_never_written_addr", ["CS-UNINIT-READ"])
@kernel(dbg_options=DbgOptions.Non)
def c_never_written_addr(func: Function):
    # NEWFEAT A1 r1 compute engineer: a refactor dropped the instruction that set the address registers; the build
    # passed (warn) and the GPU run died with "illegal memory access"
    s, v = _std(func)
    v_lshlrev_b32(v[1], 2, v[0])
    global_store_dword(v[1], v[0], s[20:21])        # s[20:21] never written
    s_endpgm()


@case("c_never_written_addr_fixed", [], ["CS-UNINIT-READ", "CS-USER-SGPR"], fixed_of="c_never_written_addr")
@kernel(dbg_options=DbgOptions.Non)
def c_never_written_addr_fixed(func: Function):
    s, v = _std(func)
    s_mov_b64(s[20:21], s[4:5])
    v_lshlrev_b32(v[1], 2, v[0])
    global_store_dword(v[1], v[0], s[20:21])
    s_endpgm()


@case("c_xor_zero_idiom", [], ["CS-UNINIT-READ"])
@kernel(dbg_options=DbgOptions.Non)
def c_xor_zero_idiom(func: Function):
    s, v = _std(func)
    v_xor_b32(v[9], v[9], v[9])                     # zeroing idiom: reads garbage, result independent of it
    v_lshlrev_b32(v[1], 2, v[0])
    global_store_dword(v[1], v[9], s[4:5])
    s_endpgm()


@case("c_kernarg_load_oob", ["CS-KERNARG-LOAD"])
@kernel(dbg_options=DbgOptions.Non)
def c_kernarg_load_oob(func: Function):
    s, v = _std(func)                              # one 8-byte arg
    s_load_dword(s[8], s[0:1], 16)                 # reads past the kernarg segment
    s_waitcnt(lgkmcnt(0))
    s_endpgm()


# ============================================================================================ hazards (T3)
@case("h11_readfirstlane", ["HZ-VALU-VGPR-LANEREAD"])
@kernel(dbg_options=DbgOptions.Non)
def h11_readfirstlane(func: Function):
    s, v = _std(func)
    v_lshrrev_b32(v[1], 6, v[0])
    v_readfirstlane_b32(s[8], v[1])                # pitfall #11: no wait state
    s_endpgm()


@case("h11_readfirstlane_fixed", [], ["HZ-VALU-VGPR-LANEREAD"], fixed_of="h11_readfirstlane")
@kernel(dbg_options=DbgOptions.Non)
def h11_readfirstlane_fixed(func: Function):
    s, v = _std(func)
    v_lshrrev_b32(v[1], 6, v[0])
    s_nop(0)
    v_readfirstlane_b32(s[8], v[1])
    s_endpgm()


@case("h_dpp_after_valu", ["HZ-VALU-VGPR-DPP"])
@kernel(dbg_options=DbgOptions.Non)
def h_dpp_after_valu(func: Function):
    s, v = _std(func)
    v_add_u32(v[1], 1, v[0])
    s_nop(0)                                       # one wait state is not enough (need 2)
    v_mov_b32_dpp(v[2], v[1], quad_perm=(1, 0, 3, 2), row_mask=0xF, bank_mask=0xF)
    s_endpgm()


@case("h_dpp_after_cmpx", ["HZ-VALU-EXEC-DPP"])
@kernel(dbg_options=DbgOptions.Non)
def h_dpp_after_cmpx(func: Function):
    s, v = _std(func)
    v_add_u32(v[3], 1, v[0])
    s_nop(1)
    v_cmpx_gt_u32_e64(s[8:9], 32, v[0])
    v_mov_b32_dpp(v[2], v[3], quad_perm=(1, 0, 3, 2), row_mask=0xF, bank_mask=0xF)
    s_endpgm()


@case("h_trans", ["HZ-TRANS-VALU"])
@kernel(dbg_options=DbgOptions.Non)
def h_trans(func: Function):
    s, v = _std(func)
    v_cvt_f32_u32(v[1], v[0])
    v_exp_f32(v[2], v[1])
    v_add_f32(v[3], v[2], v[1])                    # consumes the trans result immediately
    s_endpgm()


@case("h_divfmas", ["HZ-VALU-VCC-DIVFMAS"])
@kernel(dbg_options=DbgOptions.Non)
def h_divfmas(func: Function):
    s, v = _std(func)
    vcc = Vcc()
    v_cvt_f32_u32(v[1], v[0])
    v_mov_b32(v[2], 3.0)
    v_div_scale_f32(v[3], vcc, v[1], v[2], v[1])
    v_div_fmas_f32(v[4], v[3], v[2], v[1])         # needs 4 wait states after the VCC write
    s_endpgm()


@case("h_sgpr_vmem", ["HZ-VALU-SGPR-VMEM"])
@kernel(dbg_options=DbgOptions.Non)
def h_sgpr_vmem(func: Function):
    s, v = _std(func)
    v_mov_b32(v[2], s[4])
    v_mov_b32(v[3], s[5])
    s_nop(1)
    v_readfirstlane_b32(s[8], v[2])
    v_readfirstlane_b32(s[9], v[3])
    v_lshlrev_b32(v[1], 2, v[0])
    global_load_dword(v[5], v[1], s[8:9])          # SGPR written by VALU 2 instructions ago (needs 5)
    s_waitcnt(vmcnt(0))
    s_endpgm()


@case("h_sgpr_valu_const", ["HZ-VALU-SGPR-VALU:warn"])
@kernel(dbg_options=DbgOptions.Non)
def h_sgpr_valu_const(func: Function):
    s, v = _std(func)
    v_readfirstlane_b32(s[8], v[0])
    v_add_u32(v[1], s[8], v[0])                    # SGPR written by a VALU, read as a constant right away (needs 2)
    s_endpgm()


@case("h_sgpr_valu_mask", ["HZ-VALU-SGPR-MASK:info"])
@kernel(dbg_options=DbgOptions.Non)
def h_sgpr_valu_mask(func: Function):
    s, v = _std(func)
    v_cmp_gt_u32_e64(s[8:9], v[0], 3)
    v_cndmask_b32_e64(v[1], 0, v[0], s[8:9])       # mask SGPR read right after the VALU write (needs 2)
    s_endpgm()


@case("h_mfma_read", ["HZ-MFMA-RAW"])
@kernel(dbg_options=DbgOptions.Non)
def h_mfma_read(func: Function):
    s, v = _std(func)
    a = accregs(4)
    v_mov_b32(v[2], 0)
    v_mov_b32(v[3], 0)
    v_mov_b32(v[4], 0)
    v_mov_b32(v[5], 0)
    s_nop(1)
    v_mfma_f32_16x16x16_bf16(a[0:3], v[2:3], v[4:5], 0)
    s_nop(2)                                       # 3 < 7 wait states for a 4-pass XDL result
    v_accvgpr_read_b32(v[6], a[0])
    s_endpgm()


@case("h_mfma_read_fixed", [], ["HZ-MFMA-RAW", "HZ-VALU-VGPR-MFMA"], fixed_of="h_mfma_read")
@kernel(dbg_options=DbgOptions.Non)
def h_mfma_read_fixed(func: Function):
    s, v = _std(func)
    a = accregs(4)
    v_mov_b32(v[2], 0)
    v_mov_b32(v[3], 0)
    v_mov_b32(v[4], 0)
    v_mov_b32(v[5], 0)
    s_nop(1)
    v_mfma_f32_16x16x16_bf16(a[0:3], v[2:3], v[4:5], 0)
    s_nop(6)
    v_accvgpr_read_b32(v[6], a[0])
    s_endpgm()


@case("h_store_x4_overwrite", ["HZ-STORE-DATA-VALU"])
@kernel(dbg_options=DbgOptions.Non)
def h_store_x4_overwrite(func: Function):
    s, v = _std(func)
    v_lshlrev_b32(v[1], 4, v[0])
    v_mov_b32(v[4], 1)
    v_mov_b32(v[5], 2)
    v_mov_b32(v[6], 3)
    v_mov_b32(v[7], 4)
    global_store_dwordx4(v[1], v[4:7], s[4:5])
    v_mov_b32(v[4], 0)                             # overwrites x4 store data 1 instruction later (needs 2)
    s_endpgm()


# ============================================================================================ waitcnt (T4)
@case("w8_no_wait", ["WC-RAW"])
@kernel(dbg_options=DbgOptions.Non)
def w8_no_wait(func: Function):
    s, v = _std(func)
    v_lshlrev_b32(v[1], 2, v[0])
    global_load_dword(v[2], v[1], s[4:5])
    v_add_u32(v[3], 1, v[2])                       # pitfall #8: load result used without s_waitcnt
    global_store_dword(v[1], v[3], s[4:5])
    s_endpgm()


@case("w8_too_loose", ["WC-RAW"])
@kernel(dbg_options=DbgOptions.Non)
def w8_too_loose(func: Function):
    s, v = _std(func)
    v_lshlrev_b32(v[1], 2, v[0])
    global_load_dword(v[2], v[1], s[4:5])
    global_load_dword(v[3], v[1], s[4:5], offset13s=256)
    s_waitcnt(vmcnt(1))                            # only the FIRST load is guaranteed
    v_add_u32(v[4], 1, v[3])                       # ... but the second is used
    global_store_dword(v[1], v[4], s[4:5])
    s_endpgm()


@case("w8_too_loose_fixed", [], ["WC-RAW", "WC-LOOSE"], fixed_of="w8_too_loose")
@kernel(dbg_options=DbgOptions.Non)
def w8_too_loose_fixed(func: Function):
    s, v = _std(func)
    v_lshlrev_b32(v[1], 2, v[0])
    global_load_dword(v[2], v[1], s[4:5])
    global_load_dword(v[3], v[1], s[4:5], offset13s=256)
    s_waitcnt(vmcnt(0))
    v_add_u32(v[4], 1, v[3])
    global_store_dword(v[1], v[4], s[4:5])
    s_endpgm()


@case("w8_too_tight", ["WC-LOOSE:info"], ["WC-RAW"])
@kernel(dbg_options=DbgOptions.Non)
def w8_too_tight(func: Function):
    s, v = _std(func)
    v_lshlrev_b32(v[1], 2, v[0])
    global_load_dword(v[2], v[1], s[4:5])
    global_load_dword(v[3], v[1], s[4:5], offset13s=256)
    s_waitcnt(vmcnt(0))                            # vmcnt(1) suffices: only v2 is used
    v_add_u32(v[4], 1, v[2])
    s_waitcnt(vmcnt(0))
    global_store_dword(v[1], v[4], s[4:5])
    global_store_dword(v[1], v[3], s[4:5], offset13s=256)
    s_endpgm()


@case("w_waw_load", ["WC-WAW"])
@kernel(dbg_options=DbgOptions.Non)
def w_waw_load(func: Function):
    s, v = _std(func)
    v_lshlrev_b32(v[1], 2, v[0])
    global_load_dword(v[2], v[1], s[4:5])
    v_mov_b32(v[2], 0)                             # the in-flight load can land after this write
    s_waitcnt(vmcnt(0))
    global_store_dword(v[1], v[2], s[4:5])
    s_endpgm()


@case("w_smem_partial", ["WC-SMEM-PARTIAL:warn", "WC-RAW"])
@kernel(dbg_options=DbgOptions.Non)
def w_smem_partial(func: Function):
    s = sregs(102)
    v = vregs(16)
    func.add_arg("p0", ValueKindV3.GlobalBuffer, size=8, address_space=AddressSpaceV3.Global, is_const=False)
    func.add_arg("n_elems", ValueKindV3.ByValue, size=4)
    s_load_dwordx2(s[4:5], s[0:1], 0)
    s_load_dword(s[6], s[0:1], 8)
    s_waitcnt(lgkmcnt(1))                          # SMEM returns out of order: only lgkmcnt(0) is safe
    v_mov_b32(v[1], s[4])
    s_waitcnt(lgkmcnt(0))
    s_endpgm()


@case("w_lds_barrier", ["WC-BARRIER-LDS:warn"])
@kernel(workgroup_size=256, lds_size=1024, dbg_options=DbgOptions.Non)
def w_lds_barrier(func: Function):
    s, v = _std(func)
    v_lshlrev_b32(v[1], 2, v[0])
    ds_write_b32(v[1], v[0])
    s_barrier()                                    # LDS write may not have landed when other waves read
    ds_read_b32(v[2], v[1], offset16=0)
    s_waitcnt(lgkmcnt(0))
    s_endpgm()


@case("w_loop_carried", ["WC-RAW"])
@kernel(dbg_options=DbgOptions.Non)
def w_loop_carried(func: Function):
    s, v = _std(func)
    v_lshlrev_b32(v[1], 2, v[0])
    s_mov_b32(s[10], 0)
    v_mov_b32(v[2], 0)
    v_mov_b32(v[3], 0)
    label("loop")
    v_add_u32(v[3], v[3], v[2])                    # 2nd iteration: v2 still in flight from the previous one
    global_load_dword(v[2], v[1], s[4:5])
    s_add_u32(s[10], s[10], 1)
    s_cmp_lt_u32(s[10], 8)
    s_cbranch_scc1("loop")
    s_waitcnt(vmcnt(0))
    global_store_dword(v[1], v[3], s[4:5])
    s_endpgm()


@case("w16_exec0_count", ["WC-EXEC0-COUNT:info"], ["WC-RAW"])
@kernel(dbg_options=DbgOptions.Non)
def w16_exec0_count(func: Function):
    s, v = _std(func)
    v_lshlrev_b32(v[1], 2, v[0])
    global_load_dword(v[2], v[1], s[4:5])          # L0
    s_mov_b64(s[12:13], Exec())
    v_cmpx_gt_u32_e64(s[14:15], 3, v[0])           # EXEC may become 0 for whole waves
    global_load_dword(v[3], v[1], s[4:5], offset13s=256)   # L1 under a restricted EXEC
    s_mov_b64(Exec(), s[12:13])
    s_waitcnt(vmcnt(1))                            # relies on L1 counting (it does on gfx942 even at EXEC=0)
    v_add_u32(v[4], 1, v[2])
    s_waitcnt(vmcnt(0))
    global_store_dword(v[1], v[4], s[4:5])
    global_store_dword(v[1], v[3], s[4:5], offset13s=256)
    s_endpgm()
