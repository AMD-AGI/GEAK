#!/usr/bin/env python3
"""Pure-logic coverage for tools/hip_ep_e2e/lut_refresh.py: the decoder-only
model view handed to extract_shapes.py, the attention geometry and hip-ep's gqa
sweep grid, and the private source copy at the tag with an overlay. The sweeps and the build need
a GPU.

    python3 -m pytest tools/hip_ep_e2e/tests/test_lut_refresh.py
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import lut_refresh  # noqa: E402

FAKE_EXTRACT = """
import argparse, pathlib
ap = argparse.ArgumentParser()
ap.add_argument("--models"); ap.add_argument("--out"); ap.add_argument("--bits")
a = ap.parse_args()
graphs = sorted(str(p.relative_to(a.models)) for p in pathlib.Path(a.models).rglob("*.onnx"))
rows = [f"{g},5120,{n},4,32,0,1" for g in graphs for n in (34816, 248320)]
open(a.out, "w").write("\\n".join(["model,K,N,bits,block_size,has_zp,node_count"] + rows) + "\\n")
"""


def _src(tmp_path):
    src = tmp_path / "hip-ep"
    at = src / "lib" / "Runtime" / "Kernels" / "hip" / "autotune" / "matmul_nbits"
    (at / "scripts").mkdir(parents=True)
    (at / "lut").mkdir()
    (at / "scripts" / "extract_shapes.py").write_text(FAKE_EXTRACT)
    (at / "lut" / "gfx1151.json").write_text("{}")
    gqa = src / "lib" / "Runtime" / "Kernels" / "hip" / "autotune" / "gqa" / "scripts"
    gqa.mkdir(parents=True)
    (gqa / "update_lut.py").write_text("GEOMETRIES = [(16, 8, 128, 0, 'qwen3-1.7b', 'prefill_v6x'),\n"
                                       "              (24, 4, 256, 0, 'qwen3.6-27b', 'prefill_v8x')]\n")
    (src / "lib" / "Runtime" / "Kernels" / "include").mkdir()
    (src / "lib" / "Runtime" / "Kernels" / "include" / "a.h").write_text("orig")
    for cmd in (["git", "init", "-q"], ["git", "add", "-A"],
                ["git", "-c", "user.email=a@b", "-c", "user.name=t", "commit", "-qm", "tag"],
                # the real checkout is at the release tag; private_tree refuses anything else
                ["git", "tag", os.environ.get("HIPEP_TAG", "v0.5.3")]):
        subprocess.run(cmd, cwd=src, check=True)
    return src


def _genai_config(model, decoder_filename):
    (model / "genai_config.json").write_text(json.dumps({"model": {"decoder": {
        "filename": decoder_filename,
        "num_attention_heads": 24, "num_key_value_heads": 4, "head_size": 128,
    }}}))


def test_extract_shapes_sees_only_the_decoder(tmp_path):
    src = _src(tmp_path)
    model = tmp_path / "qwen-27b"
    model.mkdir()
    (model / "model.onnx").write_text("g")
    (model / "mtp.onnx").write_text("g")
    _genai_config(model, "model.onnx")
    out = tmp_path / "out"
    out.mkdir()
    csv, rows = lut_refresh.extract_shapes(str(src), str(model), str(out), str(out / "log"))
    # only the decoder graph, and no vocab projection
    assert rows == 1
    with open(csv) as f:
        assert f.read().splitlines()[1:] == ["qwen-27b/model.onnx,5120,34816,4,32,0,1"]


def test_extract_shapes_follows_the_config_when_the_decoder_is_not_model_onnx(tmp_path):
    # Most OGA exports in hip-ep's docs/models.json name the decoder text.onnx and
    # keep model.onnx for something else or not at all; Qwen3.8-27B is the exception.
    # Reading the name from genai_config.json is what makes those models work.
    src = _src(tmp_path)
    model = tmp_path / "flash-next"
    model.mkdir()
    (model / "text.onnx").write_text("g")
    (model / "vision.onnx").write_text("g")
    _genai_config(model, "text.onnx")
    out = tmp_path / "out"
    out.mkdir()
    csv, rows = lut_refresh.extract_shapes(str(src), str(model), str(out), str(out / "log"))
    assert rows == 1
    with open(csv) as f:
        assert f.read().splitlines()[1:] == ["flash-next/text.onnx,5120,34816,4,32,0,1"]


def test_private_tree_starts_from_the_tag(tmp_path):
    src = _src(tmp_path)
    lut = src / "lib" / "Runtime" / "Kernels" / "hip" / "autotune" / "matmul_nbits" / "lut" / "gfx1151.json"
    lut.write_text('{"left": "by the last build"}')
    root = lut_refresh.private_tree(str(src), None, str(tmp_path / "out"))
    with open(os.path.join(root, lut_refresh.hipep_env.autotune("matmul_nbits"), "lut", "gfx1151.json")) as f:
        assert f.read() == "{}"


def _model(tmp_path, heads, kv, d):
    model = tmp_path / "m"
    model.mkdir()
    (model / "genai_config.json").write_text(json.dumps({"model": {"decoder": {
        "num_attention_heads": heads, "num_key_value_heads": kv, "head_size": d}}}))
    return str(model)


def test_gqa_sweeps_the_models_geometry(tmp_path):
    root = lut_refresh.private_tree(str(_src(tmp_path)), None, str(tmp_path / "out"))
    (measure, build), _, _ = lut_refresh.Gqa.plan(root, _model(tmp_path, 24, 4, 256), str(tmp_path), "log")
    assert measure == ["--geometry", "24:4:256"] and build == ["--merge-existing", "--geometry", "24:4:256"]
    assert "--data" not in measure + build, \
        "update_lut's default data dir is inside the private tree, which every run rebuilds"
    assert lut_refresh.Gqa.arch("gfx1151") == "1151"


def test_gqa_skips_a_geometry_its_sweep_grid_lacks(tmp_path):
    root = lut_refresh.private_tree(str(_src(tmp_path)), None, str(tmp_path / "out"))
    args, reason, points = lut_refresh.Gqa.plan(root, _model(tmp_path, 32, 8, 128), str(tmp_path), "log")
    assert args is None and "32:8:128" in reason
    # points is "how many this sweep measured", and a skipped op measures none: recording 1 here
    # would say the opposite of the skip reason beside it.
    assert points == 0


class _FakeOp:
    """An op whose `update_lut.py build` rewrites its table as `new` (None: leaves it)."""
    def __init__(self, name, new):
        self.name, self.new = name, new

    def arch(self, gfx):
        return gfx

    phases = ("prefill",)

    def plan(self, root, model, out, log):
        return (["--m"], ["--merge-existing"]), "", 1

    def build_sweep(self, root, build, out, therock, log):
        return "sweep"


def _main(tmp_path, monkeypatch, ops, arch="gfx1151", overlay=None):
    root = tmp_path / "out" / "src"
    calls = []
    for op in ops:
        lut = root / lut_refresh.hipep_env.autotune(op.name) / "lut"
        lut.mkdir(parents=True)
        (lut / "gfx1151.json").write_text('{"rows": 1}')
        (lut / "gfx1151.fb").write_bytes(b"fb")

    def run(cmd, log, env=None):
        calls.append(cmd)
        op = next((o for o in ops if f"/{o.name}/scripts/" in " ".join(cmd)), None)
        if op and "build" in cmd and op.new is not None:
            (root / lut_refresh.hipep_env.autotune(op.name) / "lut" / "gfx1151.json").write_text(op.new)

    monkeypatch.setattr(lut_refresh, "OPS", {o.name: o for o in ops})
    monkeypatch.setattr(lut_refresh, "private_tree", lambda src, overlay, out: str(root))
    monkeypatch.setattr(lut_refresh, "_run", run)
    monkeypatch.setattr(lut_refresh.hipep_env, "require", lambda k: "/" + k)
    monkeypatch.setattr(lut_refresh.hipep_env.Env, "from_environ",
                        staticmethod(lambda pkg=None: lut_refresh.hipep_env.Env("/p", "/tr", "/s")))
    monkeypatch.setenv("SERVING_GPU_LOCK", str(tmp_path / "l"))
    (tmp_path / "out" / "lut_refresh.json").parent.mkdir(exist_ok=True)
    (tmp_path / "out" / "lut_refresh.json").write_text("an earlier verdict")
    (tmp_path / "out" / "overlay" / "lib").mkdir(parents=True)  # an earlier run's overlay
    (tmp_path / "out" / "overlay" / "lib" / "old.fb").write_text("old")
    monkeypatch.setattr(sys, "argv", ["lut_refresh.py", "--model", "m", "--out", str(tmp_path / "out"),
                                      "--arch", arch, "--ops", ",".join(o.name for o in ops)]
                        + (["--overlay", overlay] if overlay else []))
    lut_refresh.main()
    with open(tmp_path / "out" / "lut_refresh.json") as f:
        return json.load(f), calls   # the whole record: ops, and overlay when given


def test_only_changed_tables_are_built(tmp_path, monkeypatch):
    res, calls = _main(tmp_path, monkeypatch, [_FakeOp("matmul_nbits", '{"rows": 2}'), _FakeOp("gqa", None)])
    assert res["ops"] == {"matmul_nbits": {"changed": True, "skipped": "", "points": 1},
                          "gqa": {"changed": False, "skipped": "", "points": 1}}
    build = [c for c in calls if c[1].endswith("build_kernels.sh")]
    assert len(build) == 1
    overlay = tmp_path / "out" / "overlay"
    assert sorted(str(p.relative_to(overlay)) for p in overlay.rglob("*") if p.is_file()) == \
        [f"lib/Runtime/Kernels/hip/autotune/matmul_nbits/lut/gfx1151.{e}" for e in ("fb", "json")]


def test_no_change_builds_nothing(tmp_path, monkeypatch):
    res, calls = _main(tmp_path, monkeypatch, [_FakeOp("matmul_nbits", '{"rows": 1}')])
    assert res["ops"] == {"matmul_nbits": {"changed": False, "skipped": "", "points": 1}}
    assert "overlay" not in res, "no overlay was given, so nothing explains a build"
    assert not any(c[1].endswith("build_kernels.sh") for c in calls)
    assert not (tmp_path / "out" / "overlay").exists()


def test_an_arch_hip_ep_ships_no_table_for_is_skipped(tmp_path, monkeypatch):
    res, calls = _main(tmp_path, monkeypatch, [_FakeOp("matmul_nbits", '{"rows": 2}')], arch="gfx1036")
    assert res["ops"] == {"matmul_nbits": {"changed": False, "skipped": "hip-ep ships no matmul_nbits table for gfx1036 (it ships: gfx1151)"}}
    assert calls == []


# -- an op is swept only when its table governs a real share of a phase ---------

def _profile(prefill=(), decode=()):
    def table(rows):
        return {"by_base": [{"base": b, "share": sh} for b, sh in rows]}
    return {"phases": {"prefill": table(prefill), "decode": table(decode)}}


def test_phase_share_is_the_ops_own_kernels_largest_phase():
    """Only this op's kernels count toward its share, and an op that runs in two phases is judged
    on the larger: a gqa table worth sweeping for decode alone still qualifies."""
    mixed = _profile(prefill=[("MatMulNBitsWMMA_NoZP", 0.6), ("MatMulNBitsWMMAX_ZP", 0.2),
                              ("gqa_flash_fwd", 0.1), ("elementwise_add", 0.1)])
    assert abs(lut_refresh.phase_share(lut_refresh.MatMulNBits, mixed) - 0.8) < 1e-9
    assert abs(lut_refresh.phase_share(lut_refresh.Gqa, mixed) - 0.1) < 1e-9
    split = _profile(prefill=[("gqa_flash_fwd", 0.05)], decode=[("gqa_flash_fwd", 0.45)])
    assert abs(lut_refresh.phase_share(lut_refresh.Gqa, split) - 0.45) < 1e-9


def _run_main(monkeypatch, src, model, out, extra):
    monkeypatch.setenv("HIPEP_SRC", str(src))
    monkeypatch.setenv("HIPEP_BUILD", str(out / "build"))
    monkeypatch.setenv("HIPEP_PKG", str(out / "pkg"))
    monkeypatch.setenv("HIPEP_THEROCK", str(out / "tr"))
    monkeypatch.setenv("HIPEP_SYSROOT", str(out / "sys"))
    monkeypatch.setattr(sys, "argv", ["lut_refresh.py", "--model", str(model), "--out", str(out),
                                      "--arch", "gfx1151", *extra])
    lut_refresh.main()
    with open(out / "lut_refresh.json") as f:
        return json.load(f)


def test_a_low_share_op_is_skipped_with_its_number(tmp_path, monkeypatch):
    """A sweep costs tens of minutes; a table governing 3% of a phase cannot pay for it. The skip
    must name the share, so a reader can tell it from "hip-ep ships no table"."""
    src, model, out = _src(tmp_path), tmp_path / "m", tmp_path / "out"
    model.mkdir(); (model / "model.onnx").write_text("g")
    prof = tmp_path / "heads.json"
    prof.write_text(json.dumps(_profile(prefill=[("MatMulNBitsWMMA_NoZP", 0.03)])))
    planned = []
    monkeypatch.setattr(lut_refresh.MatMulNBits, "plan",
                        staticmethod(lambda *a: planned.append(a) or ((["x"], ["y"]), "", 1)))
    res = _run_main(monkeypatch, src, model, out, ["--ops", "matmul_nbits", "--profile", str(prof)])
    assert planned == [], "it must not plan, let alone sweep, an op below the floor"
    row = res["ops"]["matmul_nbits"]
    assert row["changed"] is False and "3.0%" in row["skipped"]
    assert abs(row["phase_share"] - 0.03) < 1e-9


def test_without_a_profile_every_requested_op_is_planned(tmp_path, monkeypatch):
    """The share rule needs a profile; absent one the caller's --ops is the whole instruction."""
    src, model, out = _src(tmp_path), tmp_path / "m", tmp_path / "out"
    model.mkdir(); (model / "model.onnx").write_text("g")
    planned = []
    monkeypatch.setattr(lut_refresh.MatMulNBits, "plan",
                        staticmethod(lambda *a: planned.append(a) or (None, "stubbed", None)))
    res = _run_main(monkeypatch, src, model, out, ["--ops", "matmul_nbits"])
    assert len(planned) == 1
    assert "phase_share" not in res["ops"]["matmul_nbits"]


def test_a_checkout_off_the_release_tag_is_refused(tmp_path):
    """build_kernels.sh resets this checkout to the tag around every build; sweeping sources the
    shipped library was not built from would measure the wrong code and never be noticed."""
    src = _src(tmp_path)
    subprocess.run(["git", "tag", "-d", "v0.5.3"], cwd=src, check=True,
                   capture_output=True)
    try:
        lut_refresh.private_tree(str(src), None, str(tmp_path / "out"))
        assert False, "it must refuse a checkout that is not at the tag"
    except SystemExit as e:
        assert "v0.5.3" in str(e)


def test_a_profile_without_the_phases_is_refused(tmp_path, monkeypatch):
    """Absent a phase, phase_share reads 0 and every op looks 'below the floor' -- a skip that
    reads as a verdict. The file has to be rejected instead."""
    src, model, out = _src(tmp_path), tmp_path / "m", tmp_path / "out"
    model.mkdir(); (model / "model.onnx").write_text("g")
    prof = tmp_path / "heads.json"
    prof.write_text(json.dumps({"prefill": {"by_base": [{"base": "MatMulNBitsWMMA_NoZP", "share": 0.72}]}}))
    try:
        _run_main(monkeypatch, src, model, out, ["--ops", "matmul_nbits", "--profile", str(prof)])
        assert False, "a profile missing the phase must raise"
    except SystemExit as e:
        assert "no prefill phase" in str(e)


def test_a_generic_arch_is_refused_not_silently_skipped(tmp_path, monkeypatch):
    """The release ships libcustom_kernels_gfx11-generic.so, but tables are per device gfx. Reading
    the arch off the library name would name no table, skip every op and exit 0."""
    src, model, out = _src(tmp_path), tmp_path / "m", tmp_path / "out"
    model.mkdir(); (model / "model.onnx").write_text("g")
    monkeypatch.setenv("HIPEP_SRC", str(src))
    monkeypatch.setenv("HIPEP_BUILD", str(out / "build"))
    monkeypatch.setattr(sys, "argv", ["lut_refresh.py", "--model", str(model), "--out", str(out),
                                      "--arch", "gfx11-generic"])
    try:
        lut_refresh.main()
        assert False, "a generic arch must be refused"
    except SystemExit as e:
        assert "gfx1151" in str(e) and "covers" in str(e)


def test_share_counts_only_what_the_table_configures(tmp_path, monkeypatch):
    """A phase can be dominated by a kernel of the same op that the sweep does not configure.
    On Qwen3.8-Flash-Next the grouped small-M kernel is 42.8% of prefill and takes its config from
    smallMWmmaDefaultConfig, so counting it would promise a ceiling the lane cannot reach — the
    run that measured 69.8% here returned 5.2% end to end."""
    prof = _profile(prefill=[("MatMulNBitsWMMA_SmallM_Grouped", 0.428),
                             ("MatMulNBitsWMMA_NoZP", 0.270)])
    assert abs(lut_refresh.phase_share(lut_refresh.MatMulNBits, prof) - 0.270) < 1e-9
    missed, why = lut_refresh.out_of_reach(lut_refresh.MatMulNBits, prof)
    assert abs(missed - 0.428) < 1e-9 and "smallMWmmaDefaultConfig" in why


def test_the_record_names_what_the_table_does_not_govern(tmp_path, monkeypatch):
    """So a reader sees the ceiling before the lane spends hours proving it."""
    src, model, out = _src(tmp_path), tmp_path / "m", tmp_path / "out"
    model.mkdir(); (model / "model.onnx").write_text("g")
    (model / "genai_config.json").write_text(json.dumps(
        {"model": {"decoder": {"filename": "model.onnx", "num_attention_heads": 24,
                               "num_key_value_heads": 2, "head_size": 256}}}))
    prof = tmp_path / "heads.json"
    prof.write_text(json.dumps(_profile(prefill=[("MatMulNBitsWMMA_SmallM_Grouped", 0.428),
                                                 ("MatMulNBitsWMMA_NoZP", 0.270)])))
    monkeypatch.setattr(lut_refresh.MatMulNBits, "plan",
                        staticmethod(lambda *a: (None, "stubbed", 0)))
    res = _run_main(monkeypatch, src, model, out, ["--ops", "matmul_nbits", "--profile", str(prof)])
    row = res["ops"]["matmul_nbits"]
    assert row["phase_share"] == 0.27
    assert row["out_of_reach"]["share"] == 0.428
def test_private_tree_applies_overlay(tmp_path):
    src = _src(tmp_path)
    ov = tmp_path / "ov" / "lib" / "Runtime" / "Kernels" / "include"
    ov.mkdir(parents=True)
    (ov / "a.h").write_text("edited")
    root = lut_refresh.private_tree(str(src), str(tmp_path / "ov"), str(tmp_path / "out"))
    with open(os.path.join(root, "lib/Runtime/Kernels/include/a.h")) as f:
        assert f.read() == "edited"
    assert (src / "lib" / "Runtime" / "Kernels" / "include" / "a.h").read_text() == "orig"


def test_the_output_overlay_keeps_the_input_overlay(tmp_path):
    root = tmp_path / "src"
    lut = root / lut_refresh.hipep_env.autotune("matmul_nbits") / "lut"
    lut.mkdir(parents=True)
    for ext in ("json", "fb"):
        (lut / f"gfx1151.{ext}").write_text(f"new {ext}")
    kin = tmp_path / "overlay_k" / "lib" / "Runtime" / "Kernels" / "hip" / "matmul_nbits_kernel.hip"
    kin.parent.mkdir(parents=True)
    kin.write_text("edited kernel")
    old = tmp_path / "overlay_k" / lut_refresh.hipep_env.autotune("matmul_nbits") / "lut"  # the tuning lane's table
    old.mkdir(parents=True)
    (old / "gfx1151.fb").write_text("tuning lane's table")
    out = tmp_path / "overlay"
    lut_refresh.write_overlay(str(tmp_path / "overlay_k"), str(root), [str(lut / "gfx1151")], str(out))
    assert (out / "lib/Runtime/Kernels/hip/matmul_nbits_kernel.hip").read_text() == "edited kernel"
    assert (out / lut_refresh.hipep_env.autotune("matmul_nbits") / "lut" / "gfx1151.fb").read_text() == "new fb", \
        "the re-swept table replaces the one the input overlay carried"


def test_a_kernel_overlay_is_built_even_when_no_table_changes(tmp_path, monkeypatch):
    kin = tmp_path / "overlay_k" / "lib" / "Runtime" / "Kernels" / "hip" / "matmul_nbits_kernel.hip"
    kin.parent.mkdir(parents=True)
    kin.write_text("edited kernel")
    res, calls = _main(tmp_path, monkeypatch, [_FakeOp("matmul_nbits", '{"rows": 1}')],
                       overlay=str(tmp_path / "overlay_k"))
    assert res["ops"] == {"matmul_nbits": {"changed": False, "skipped": "", "points": 1}}
    # The record has to say why a package was built with every op unchanged, or a reader
    # following the fragment throws the kernel gain away.
    assert res["overlay"].endswith("overlay_k")
    assert any(c[1].endswith("build_kernels.sh") for c in calls), "the kernel patch was dropped"
    kout = tmp_path / "out" / "overlay" / "lib/Runtime/Kernels/hip/matmul_nbits_kernel.hip"
    assert kout.read_text() == "edited kernel"
