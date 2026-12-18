#!/usr/bin/env python3
"""CPU-only coverage for tools/ep_routing.py: demangled kernel-name parsing,
routing specs, the per-case verdict, and reading rocprofv3 kernel traces. The
kernel names are as rocprofv3 records them for the HIP EP's MatMulNBits.

    python3 -m pytest tools/tests/test_ep_routing.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ep_routing as er  # noqa: E402

GEMV = ("void matmul_nbits_gemv_kernel<128, 8, true, 1>(_Float16 const*, unsigned char const*, "
        "_Float16 const*, _Float16 const*, _Float16*, int, int, int, int)")
DP4A = ("void matmul_nbits_gemv_dp4a_kernel<256, 2, {m}>(signed char const*, float const*, "
        "unsigned char const*, _Float16 const*, unsigned char const*, _Float16*, int, int, int)")
GROUP = ("void matmul_nbits_gemv_dp4a_group_kernel<128, 2, 0, {zp}>(signed char const*, "
         "float const*, Dp4aGroupArgs, long, long)")
QUANT = "void matmul_nbits_quant_act_i8_kernel<128>(_Float16 const*, signed char*, float*, int, int)"
# not a template, so rocprofv3 records it without the return type
QUANT_G32 = "matmul_nbits_quant_act_i8_g32_kernel(__half const*, signed char*, float*, int, int, int)"
EVICT = "gemv_evict_read_kernel(HIP_vector_type<unsigned int, 4u> const*, unsigned long, unsigned int*)"
WMMA = ("void MatMulNBitsWMMA_NoZP<128, 128, 2, 4, 6, true, 32>(int, int, int, _Float16 const*, "
        "int, unsigned char const*, _Float16 const*, _Float16 const*, int, int, _Float16*, int, "
        "int, int)")

TP = {"matmul_nbits_gemv_kernel": ["BLOCK_SIZE", "TILE_N", "COL_MAJOR", "TILE_M"],
      "matmul_nbits_gemv_dp4a_kernel": ["BLOCK_SIZE", "TILE_N", "TILE_M"],
      "matmul_nbits_gemv_dp4a_group_kernel": ["BLOCK_SIZE", "TILE_N", "EPI", "HAS_ZP"]}
SPECS = {"m1": ["matmul_nbits_quant_act_i8_kernel", "matmul_nbits_gemv_dp4a_kernel<TILE_M=1>"],
         "m4": ["matmul_nbits_quant_act_i8_kernel", "matmul_nbits_gemv_dp4a_kernel<TILE_M>1>"],
         "g32": ["matmul_nbits_quant_act_i8_g32_kernel", "matmul_nbits_gemv_dp4a_kernel<TILE_M=1>"],
         "fp16": ["matmul_nbits_gemv_kernel<COL_MAJOR=true,TILE_M=1>"],
         "grp": ["matmul_nbits_quant_act_i8_kernel",
                 "matmul_nbits_gemv_dp4a_group_kernel<EPI=0,HAS_ZP=true>"],
         "m8": ["MatMulNBitsWMMA_NoZP"]}
EDITABLE = {"matmul_nbits_quant_act_i8_kernel", "matmul_nbits_quant_act_i8_g32_kernel",
            "matmul_nbits_gemv_dp4a_kernel",
            "matmul_nbits_gemv_kernel", "matmul_nbits_gemv_dp4a_group_kernel",
            "MatMulNBitsWMMA_NoZP", "gemv_evict_read_kernel", "unpack_zp_nibbles_to_u8_kernel"}


def _defined(name):
    return name in EDITABLE


def _k(*names):
    return [er.parse_kernel_name(n) for n in names]


@pytest.mark.parametrize("name,parsed", [
    (GEMV, ("matmul_nbits_gemv_kernel", ("128", "8", "true", "1"))),
    (GROUP.format(zp="false"),
     ("matmul_nbits_gemv_dp4a_group_kernel", ("128", "2", "0", "false"))),
    (EVICT, ("gemv_evict_read_kernel", ())),
    (QUANT_G32, ("matmul_nbits_quant_act_i8_g32_kernel", ())),
    ("__amd_rocclr_copyBuffer", ("__amd_rocclr_copyBuffer", ())),
    ("void (anonymous namespace)::k<Foo<1, 2>, 3>(int)", ("k", ("Foo<1, 2>", "3"))),
    ("void ns::inner::k<(Mode)1>(void (*)(int))", ("k", ("(Mode)1",))),
])
def test_parse_kernel_name(name, parsed):
    assert er.parse_kernel_name(name) == parsed


def test_parse_spec():
    assert er.parse_spec(" MatMulNBitsWMMA_NoZP ") == ("MatMulNBitsWMMA_NoZP", ())
    assert er.parse_spec("k<COL_MAJOR=true, TILE_M>1>") == (
        "k", (("COL_MAJOR", "=", "true"), ("TILE_M", ">", "1")))


@pytest.mark.parametrize("spec", ["k<", "k<A=1", "k<A>x>", "k<A~1>", "a b", "k<>", "ns::k"])
def test_parse_spec_rejects(spec):
    with pytest.raises(ValueError, match="routing spec"):
        er.parse_spec(spec)


def test_check_specs_names_unknown_parameters():
    errs = er.check_specs({"c": ["matmul_nbits_gemv_kernel<TILE_K=1>", "MatMulNBitsWMMA_NoZP",
                                 "x<A=1"]}, TP)
    assert len(errs) == 2
    assert "names TILE_K, which is not in template_params[matmul_nbits_gemv_kernel]" in errs[0]
    assert "c: routing spec 'x<A=1'" in errs[1]
    assert er.check_specs(SPECS, TP) == []


@pytest.mark.parametrize("kernel,spec,ok", [
    (DP4A.format(m=1), "matmul_nbits_gemv_dp4a_kernel<TILE_M=1>", True),
    (DP4A.format(m=4), "matmul_nbits_gemv_dp4a_kernel<TILE_M=1>", False),
    (DP4A.format(m=4), "matmul_nbits_gemv_dp4a_kernel<TILE_M>1>", True),
    (DP4A.format(m=1), "matmul_nbits_gemv_dp4a_kernel<TILE_M>1>", False),
    (DP4A.format(m=4), "matmul_nbits_gemv_dp4a_kernel", True),
    (GEMV, "matmul_nbits_gemv_kernel<COL_MAJOR=true,TILE_M=1>", True),
    (GEMV.replace("true", "false"), "matmul_nbits_gemv_kernel<COL_MAJOR=true,TILE_M=1>", False),
    (GROUP.format(zp="true"), "matmul_nbits_gemv_dp4a_group_kernel<HAS_ZP=true>", True),
    (QUANT, "matmul_nbits_gemv_dp4a_kernel", False),
    # fewer template arguments than the spec names (a kernel that dropped a parameter)
    ("void matmul_nbits_gemv_dp4a_kernel<256>(int)", "matmul_nbits_gemv_dp4a_kernel<TILE_M=1>",
     False),
])
def test_spec_matches(kernel, spec, ok):
    assert er.spec_matches(er.parse_kernel_name(kernel), er.parse_spec(spec), TP) is ok


def test_verdict_accepts_the_cases_path_and_reports_extras():
    kernels = _k(*[QUANT, DP4A.format(m=1)] * 3, EVICT, "__amd_rocclr_fillBufferUnAligned")
    errs, extras = er.verdict("m1", kernels, 3, SPECS, TP, _defined)
    assert errs == [] and extras == ["gemv_evict_read_kernel"]


def test_verdict_counts_every_variant_of_a_spec():
    # tile configs are free: two TILE_N variants together cover the ops
    kernels = _k(QUANT, QUANT, DP4A.format(m=1), DP4A.format(m=1).replace("<256, 2,", "<64, 8,"))
    assert er.verdict("m1", kernels, 2, SPECS, TP, _defined) == ([], [])


def test_verdict_flags_a_missing_spec_and_another_paths_kernel():
    # what the EP's grouping pass does to ops that share an activation
    kernels = _k(*[QUANT] * 4, *[GROUP.format(zp="true")] * 4)
    errs, _ = er.verdict("m1", kernels, 4, SPECS, TP, _defined)
    assert errs[0] == ("m1: matmul_nbits_gemv_dp4a_kernel<TILE_M=1> launched 0 times, "
                       "expected at least 4 (one per op)")
    assert errs[1] == ("m1: matmul_nbits_gemv_dp4a_group_kernel<128, 2, 0, true> is another "
                       "dispatch path's kernel")
    assert errs[-1].startswith("m1: launched 4 x matmul_nbits_quant_act_i8_kernel<128>")


def test_verdict_rejects_an_m8_reroute_to_the_gemv():
    # e.g. a candidate that raises the dp4a M ceiling inside a launcher
    kernels = _k(*[QUANT, DP4A.format(m=8)] * 2)
    errs, _ = er.verdict("m8", kernels, 2, SPECS, TP, _defined)
    assert errs[0].startswith("m8: MatMulNBitsWMMA_NoZP launched 0 times")
    assert "m8: matmul_nbits_quant_act_i8_kernel<128> is another dispatch path's kernel" in errs
    assert "m8: matmul_nbits_gemv_dp4a_kernel<256, 2, 8> is another dispatch path's kernel" in errs


def test_verdict_rejects_a_gemv_layout_reroute():
    # the fp16-zero-point case moved to the row-major GEMV: its spec goes unmet
    # even though the row-major kernel is in the editable file
    kernels = _k(GEMV.replace("true", "false"), GEMV.replace("true", "false"))
    errs, extras = er.verdict("fp16", kernels, 2, SPECS, TP, _defined)
    assert errs[0].startswith("fp16: matmul_nbits_gemv_kernel<COL_MAJOR=true,TILE_M=1> launched 0")
    assert extras == ["matmul_nbits_gemv_kernel<128, 8, false, 1>"]


def test_verdict_flags_too_few_launches():
    errs, _ = er.verdict("m8", _k(WMMA, WMMA), 3, SPECS, TP, _defined)
    assert "m8: MatMulNBitsWMMA_NoZP launched 2 times, expected at least 3" in errs[0]


def test_verdict_flags_kernels_outside_the_editable_file():
    kernels = _k(WMMA, "void rocblas_hgemm_kernel<64>(int)")
    errs, extras = er.verdict("m8", kernels, 1, SPECS, TP, _defined)
    assert errs[0] == "m8: rocblas_hgemm_kernel<64> is not defined in the editable kernel file"
    assert extras == []


def test_verdict_own_spec_wins_over_another_cases_spec():
    # quant is in m1's and m4's specs alike; in m1 it is m1's own kernel
    kernels = _k(QUANT, DP4A.format(m=1))
    assert er.verdict("m1", kernels, 1, SPECS, TP, _defined) == ([], [])


def test_verdict_accepts_the_g32_quantizer():
    kernels = _k(*[QUANT_G32, DP4A.format(m=1)] * 2)
    assert er.verdict("g32", kernels, 2, SPECS, TP, _defined) == ([], [])


def test_verdict_flags_the_block_quantizer_in_a_g32_case():
    # what HIPDNN_EP_MATMUL_DP4A_QUANT_G=0 does: same bytes, another case's kernel
    kernels = _k(*[QUANT, DP4A.format(m=1)] * 2)
    errs, _ = er.verdict("g32", kernels, 2, SPECS, TP, _defined)
    assert errs[0] == ("g32: matmul_nbits_quant_act_i8_g32_kernel launched 0 times, "
                       "expected at least 2 (one per op)")
    assert "g32: matmul_nbits_quant_act_i8_kernel<128> is another dispatch path's kernel" in errs


def test_verdict_fails_on_an_empty_trace():
    errs, extras = er.verdict("m1", [], 1, SPECS, TP, _defined)
    assert "rocprofv3 recorded no kernels" in errs[0] and extras == []
    only_runtime = _k("__amd_rocclr_copyBuffer")
    errs, _ = er.verdict("m1", only_runtime, 1, SPECS, TP, _defined)
    assert "launched 0 times" in errs[0]


def test_trace_kernels_reads_every_csv_in_launch_order(tmp_path):
    a = tmp_path / "host" / "111"
    b = tmp_path / "host" / "222"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    head = '"Kind","Agent_Id","Kernel_Name","Start_Timestamp","End_Timestamp"\n'
    (a / "kt_kernel_trace.csv").write_text(
        head + f'"KERNEL_DISPATCH",1,"{DP4A.format(m=1)}",300,310\n'
               f'"KERNEL_DISPATCH",1,"{QUANT}",100,110\n')
    (b / "kt_kernel_trace.csv").write_text(head + f'"KERNEL_DISPATCH",1,"{EVICT}",200,210\n')
    (b / "kt_agent_info.csv").write_text("ignored\n")
    names = [k[0] for k in er.trace_kernels(str(tmp_path))]
    assert names == ["matmul_nbits_quant_act_i8_kernel", "gemv_evict_read_kernel",
                     "matmul_nbits_gemv_dp4a_kernel"]
    assert er.trace_kernels(str(tmp_path / "missing")) == []


def test_trace_kernels_reads_a_full_rocprofv3_row(tmp_path):
    # every column rocprofv3 --kernel-trace --output-format csv writes; the
    # m1_gptoss_qkv_g32 case's first op, as traced on gfx1201
    cols = ["Kind", "Agent_Id", "Queue_Id", "Stream_Id", "Thread_Id", "Dispatch_Id",
            "Kernel_Id", "Kernel_Name", "Correlation_Id", "Start_Timestamp", "End_Timestamp",
            "LDS_Block_Size", "Scratch_Size", "VGPR_Count", "Accum_VGPR_Count", "SGPR_Count",
            "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z",
            "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z"]
    dp4a = ("void matmul_nbits_gemv_dp4a_kernel<128, 2, 1>(signed char const*, float const*, "
            "unsigned char const*, __half const*, unsigned char const*, __half const*, __half*, "
            "long, long, long, long)")
    rows = [("__amd_rocclr_copyBuffer", 100), (QUANT_G32, 200), (dp4a, 300)]
    d = tmp_path / "host" / "4242"
    d.mkdir(parents=True)
    (d / "kt_kernel_trace.csv").write_text(
        ",".join(f'"{c}"' for c in cols) + "\n"
        + "".join(f'"KERNEL_DISPATCH",2,1,0,4242,{i},{i},"{name}",{i},{t},{t + 5},'
                  f"0,0,16,0,32,64,1,1,{64 * (i + 1)},1,1\n"
                  for i, (name, t) in enumerate(rows)))
    kernels = er.trace_kernels(str(tmp_path))
    assert [k[0] for k in kernels] == ["__amd_rocclr_copyBuffer",
                                       "matmul_nbits_quant_act_i8_g32_kernel",
                                       "matmul_nbits_gemv_dp4a_kernel"]
    assert kernels[2][1] == ("128", "2", "1")
    assert er.verdict("g32", kernels, 1, SPECS, TP, _defined) == ([], [])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
