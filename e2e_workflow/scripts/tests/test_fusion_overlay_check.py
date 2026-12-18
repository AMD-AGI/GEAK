"""fusion_overlay_check.py: the accepted overlay keeps the overlay it was built on and is the one its A/B measured."""
import importlib.abc
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "fusion_overlay_check.py"
_spec = importlib.util.spec_from_file_location("fusion_overlay_check", SCRIPT)
foc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(foc)

EMPTY = {"modules": [], "rebinds": [], "markers": [], "captures": []}
INIT = {"sitecustomize.py": "import tuned\n", "tuned.py": "T = 2\n"}
KEPT = {"_initial_sitecustomize.py": "import tuned\n", "tuned.py": "T = 2\n"}
GOOD_SITE = "import _initial_sitecustomize\nimport _kf_c1\n"


def _write(d, files):
    for rel, text in files.items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(text)


def make_overlay(run_dir, initial=None, site="import _kf_c1\n", extra=None):
    ov = Path(run_dir) / "overlay" / "cand_kf_c1"
    _write(ov, {**(initial or {}), "_kf_c1.py": "X = 1\n", "sitecustomize.py": site, **(extra or {}),
                "cand/bench_summary.json": "{}"})
    _write(Path(run_dir), {"integrate_kf_c1/integrate_result.json": json.dumps(
        {"ab_complete": True, "accepted_overlay": str(ov),
         "measurement_evidence": {"cand_summary": str(ov / "cand" / "bench_summary.json")}})})
    return str(ov)


def _initial(root, files):
    _write(root / "initial_overlay", files)
    return str(root / "initial_overlay")


def _expect(check, needle, name=""):
    if needle is None:
        assert check["ok"], (name, check["problems"])
    else:
        assert not check["ok"] and any(needle in p for p in check["problems"]), (name, check["problems"])


def _manifest_check(tmp_path, name, init_manifest, new_manifest, files=None):
    site, files, root = "import json, os\n", files or {}, tmp_path / name.replace(" ", "_").replace(":", "_")
    ov = make_overlay(root / "e2e_x", initial={"_overlay_manifest.json": json.dumps(new_manifest), **files}, site=site)
    init = _initial(root, {"sitecustomize.py": site, "_overlay_manifest.json": json.dumps(init_manifest), **files})
    return foc.validate_overlay(ov, init, root / "e2e_x")


def _stacked(mod, target):
    return ({**EMPTY, "modules": [mod]},
            {**EMPTY, "modules": [mod], "rebinds": [{"target": target, "impl_module": "kf_impl", "impl_attr": "f"}]})


def _stock_pkg(tmp_path, monkeypatch, pkg, mod, src):
    stock = tmp_path / "site_packages"
    _write(stock, {f"{pkg}/__init__.py": "", f"{pkg}/{mod}.py": src})
    monkeypatch.syspath_prepend(str(stock))
    return stock


def test_accepts_an_overlay_that_keeps_the_initial_overlay(tmp_path):
    init = _initial(tmp_path, {**INIT, "pkg/a.py": "A = 1\n"})
    check = foc.validate_overlay(make_overlay(tmp_path / "e2e_x", {**KEPT, "pkg/a.py": "A = 1\n"}, GOOD_SITE), init,
                                 tmp_path / "e2e_x")
    assert check["ok"], check["problems"]
    assert len(check["manifest_sha256"]) == 64


def test_rejects_what_would_lose_or_break_an_optimization(tmp_path):
    cases = {
        "missing": ({"initial": {"_initial_sitecustomize.py": "import tuned\n"}, "site": GOOD_SITE}, "tuned.py"),
        "changed": ({"initial": {**KEPT, "tuned.py": "T = 3\n"}, "site": GOOD_SITE}, "was changed"),
        "not imported": ({"initial": KEPT, "site": "import _kf_c1\n"}, "does not import it"),
        "dropped site": ({"initial": {"tuned.py": "T = 2\n"}, "site": GOOD_SITE}, "is not kept"),
        "syntax": ({"initial": KEPT, "site": GOOD_SITE, "extra": {"_kf_bad.py": "def (:\n"}}, "does not compile"),
        "dangling kernel": ({"initial": KEPT, "site": GOOD_SITE,
                             "extra": {"_kf_k.py": "K = '{kf}/kernels/c1/kernel'\n"}}, "does not exist"),
    }
    for i, (name, (kw, needle)) in enumerate(cases.items()):
        run_dir = tmp_path / str(i) / "e2e_x"
        if "extra" in kw:
            kw["extra"] = {k: v.replace("{kf}", str(run_dir)) for k, v in kw["extra"].items()}
        _expect(foc.validate_overlay(make_overlay(run_dir, **kw), _initial(tmp_path / str(i), INIT), run_dir),
                needle, name)


def test_ties_the_overlay_to_the_ab_that_accepted_it(tmp_path):
    run_dir = tmp_path / "e2e_x"
    ov = make_overlay(run_dir)
    first = foc.validate_overlay(ov, "", run_dir)
    assert first["ok"]
    later = os.path.getmtime(Path(ov) / "cand" / "bench_summary.json") + 240
    for rec in ("e2e_validation.json", "manifests.json"):  # A/B records written later are not overlay content
        (Path(ov) / rec).write_text("{}")
        os.utime(Path(ov) / rec, (later, later))
    check = foc.validate_overlay(ov, "", run_dir)
    assert check["ok"] and check["manifest_sha256"] == first["manifest_sha256"], check["problems"]
    os.utime(Path(ov) / "_kf_c1.py", (later, later))
    _expect(foc.validate_overlay(ov, "", run_dir), "after the A/B")
    (run_dir / "integrate_kf_c1" / "integrate_result.json").unlink()
    _expect(foc.validate_overlay(ov, "", run_dir), "no integrate_result.json")
    _expect(foc.validate_overlay(make_overlay(tmp_path / "other_run"), "", run_dir), "outside the run dir")


def test_edge_cases(tmp_path):
    init = _initial(tmp_path, INIT)
    run_dir = tmp_path / "e2e_a"
    ov = make_overlay(run_dir, initial={"tuned.py": "T = 2\n"}, site="import tuned\n", extra={"_kf_c1.hsaco": "\x7fELF"})
    _write(run_dir, {"integrate_aborted/integrate_result.json": "{not json"})
    check = foc.validate_overlay(ov, os.pathsep.join([init, str(tmp_path / "gone")]), run_dir)
    assert check["ok"] and check["files"] == 4, check["problems"]

    run_dir = tmp_path / "e2e_b"
    ov = make_overlay(run_dir)
    (Path(ov) / "sitecustomize.py").unlink()
    _expect(foc.validate_overlay(ov, "", run_dir), "no sitecustomize.py at the overlay root")

    run_dir = tmp_path / "e2e_c"
    ov = make_overlay(run_dir)
    rec = run_dir / "integrate_kf_c1" / "integrate_result.json"
    rec.write_text(json.dumps({**json.loads(rec.read_text()), "ab_complete": False}))
    _expect(foc.validate_overlay(ov, "", run_dir), "the A/B is not complete")


def test_cli_prints_one_json_object_and_exits_1_on_failure(tmp_path, capsys, monkeypatch):
    run_dir, init = tmp_path / "e2e_x", _initial(tmp_path, INIT)
    ov = make_overlay(run_dir, initial=KEPT, site=GOOD_SITE)
    args = ["--overlay", ov, "--initial", init, "--root", str(run_dir)]
    p = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, timeout=60, check=False)
    assert p.returncode == 0 and json.loads(p.stdout)["ok"], p.stderr

    def cli(*argv):
        return foc.main(list(argv)), json.loads(capsys.readouterr().out)

    (Path(ov) / "tuned.py").write_text("T = 3\n")
    rc, out = cli(*args)
    assert rc == 1 and any("was changed" in p for p in out["problems"])
    rc, out = cli("--overlay", str(tmp_path / "nope"), "--root", str(run_dir))
    assert rc == 1 and not out["ok"] and out["problems"]
    monkeypatch.setattr(foc, "validate_overlay", lambda *a, **k: (_ for _ in ()).throw(OSError("disk gone")))
    assert cli(*args) == (1, {"ok": False, "problems": ["check failed: OSError: disk gone"]})


def test_merged_injection_manifest_is_checked_as_a_superset(tmp_path):
    site = "import json, os\n_MAN = os.path.join(os.path.dirname(__file__), '_overlay_manifest.json')\n"
    woa = {"module": "sglang.kernels.ops.gemm.gfx95_batched_gemm_bf16_fp8_grid",
           "file": "_patched/sglang.kernels.ops.gemm.gfx95_batched_gemm_bf16_fp8_grid.py"}
    kf = {"module": "sglang.srt.models.deepseek_v4_platform_stage",
          "file": "_patched/sglang.srt.models.deepseek_v4_platform_stage.py"}

    def manifest(modules, **extra):
        return json.dumps({**EMPTY, "modules": modules, **extra})

    base = {woa["file"]: "W = 1\n", kf["file"]: "K = 1\n"}
    init_files = {"sitecustomize.py": site, "_overlay_manifest.json": manifest([woa]), woa["file"]: "W = 1\n"}
    cases = {
        "superset": ({"_overlay_manifest.json": manifest([woa, kf]), **base}, None),
        "dropped entry": ({"_overlay_manifest.json": manifest([kf]), **base}, "dropped or altered"),
        "altered entry": ({"_overlay_manifest.json": manifest([{**woa, "file": kf["file"]}, kf]), **base},
                          "dropped or altered"),
        "added field": ({"_overlay_manifest.json": manifest([woa, kf], version=2), **base}, None),
        "changed patched module": ({"_overlay_manifest.json": manifest([woa, kf]), **base, woa["file"]: "W = 2\n"},
                                   "was changed"),
        "not json": ({"_overlay_manifest.json": "[", woa["file"]: "W = 1\n"}, "not a JSON object"),
        "initial field changed": ({"_overlay_manifest.json": manifest([woa, kf], version=2), woa["file"]: "W = 1\n"},
                                  "'version'"),
    }
    for i, (name, (files, needle)) in enumerate(cases.items()):
        root = tmp_path / str(i)
        init = {**init_files, "_overlay_manifest.json": manifest([woa], version=1)} if "initial field" in name \
            else init_files
        ov = make_overlay(root / "e2e_x", initial=files, site=site)
        _expect(foc.validate_overlay(ov, _initial(root, init), root / "e2e_x"), needle, name)


def test_manifest_is_checked_by_key_like_overlay_merge(tmp_path):
    mod = {"module": "pkg.a", "file": "_patched/pkg.a.py"}
    files = {"_patched/pkg.a.py": "A = 1\n", "_patched/pkg.a2.py": "A = 2\n"}

    def inst(i, targets=()):
        return {"id": i, "module": f"inst_{i}", "callable": "install", "required": True, "targets": list(targets),
                "kernels": []}

    rb = {"target": "pkg.b:fn", "impl_module": "kf_impl", "impl_attr": "fn"}
    rb2 = {**rb, "target": "pkg.b:gn"}
    cases = {
        "installer stacked on installer": ([inst("a", ["pkg.c:f"])], {"installers": [inst("a", ["pkg.c:f"]),
                                                                                     inst("b", ["pkg.d:g"])]}, None),
        "entries reordered": ({"rebinds": [rb, rb2]}, {"rebinds": [rb2, rb]}, None),
        "installer dropped": ([inst("a")], {"installers": []}, "dropped or altered"),
        "same module twice": ({"modules": [mod]}, {"modules": [mod, {"module": "pkg.a", "file": "_patched/pkg.a2.py"}]},
                              "same module"),
        "rebind inside a replaced module": ({"modules": [mod]}, {"modules": [mod], "rebinds": [{**rb, "target": "pkg.a:fn"}]},
                                            "overlaps pkg.a"),
        "module over a rebind": ({"rebinds": [rb]}, {"rebinds": [rb], "modules": [{"module": "pkg.b",
                                                                                   "file": "_patched/pkg.a2.py"}]},
                                 "overlaps pkg.b:fn"),
        "installer target over a rebind": ({"rebinds": [rb]}, {"rebinds": [rb], "installers": [inst("b", ["pkg.b:fn"])]},
                                           "overlaps pkg.b:fn"),
        "list on one side only": ({"rebinds": [rb]}, {"rebinds": {"x": 1}}, "'rebinds' is not a list"),
    }
    for name, (before, after, needle) in cases.items():
        before = {"installers": before} if isinstance(before, list) else before
        _expect(_manifest_check(tmp_path, name, {**EMPTY, **before}, {**EMPTY, **after}, files), needle, name)


def test_a_rebind_on_an_unchanged_function_of_a_replaced_module_may_stack(tmp_path, monkeypatch):
    stock = _stock_pkg(tmp_path, monkeypatch, "pkg", "a",
                       "def fn(x):\n    return x + 1\n\n\ndef helper(x):\n    return x * 2\n\n\n"
                       "class C:\n    def m(self):\n        return 1\n\n    def n(self):\n        return 2\n")
    files = {"_patched/pkg.a.py": "# patched\ndef fn(x):\n    # same body\n    return x + 1\n\n"
                                  "def helper(x):\n    return x << 1\n\n"
                                  "class C:\n    def m(self):\n        return 1\n    def n(self):\n        return 3\n"}
    mod = {"module": "pkg.a", "file": "_patched/pkg.a.py"}
    cases = {
        "unchanged function": ("pkg.a:fn", None),
        "unchanged method": ("pkg.a:C.m", None),
        "changed function": ("pkg.a:helper", "the initial overlay changed helper"),
        "changed method": ("pkg.a:C.n", "the initial overlay changed C.n"),
        "missing attribute": ("pkg.a:nope", "nope is not defined in the patched pkg.a"),
        "whole module rebind": ("pkg.a", "overlaps pkg.a"),
    }
    for name, (target, needle) in cases.items():
        _expect(_manifest_check(tmp_path, name, *_stacked(mod, target), files), needle, name)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(stock)])  # fail closed without the stock source
    _expect(_manifest_check(tmp_path, "no_stock", *_stacked(mod, "pkg.a:fn"), files), "was not found on sys.path")


def test_the_installed_source_is_found_through_an_editable_install_finder(tmp_path, monkeypatch):
    src = tmp_path / "workspace" / "edpkg"
    _write(src, {"__init__.py": "raise RuntimeError('importing edpkg is not allowed here')\n", "sub/__init__.py": "",
                 "sub/mod.py": "def fn(x):\n    return x\n\n\ndef g(x):\n    return 1\n"})

    class EditableFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            return importlib.util.spec_from_file_location(name, src / "__init__.py",
                                                          submodule_search_locations=[str(src)]) \
                if name == "edpkg" else None

    monkeypatch.setattr(sys, "meta_path", sys.meta_path + [EditableFinder()])
    assert foc._installed_source("edpkg.sub.mod", []) == src / "sub" / "mod.py"
    mod = {"module": "edpkg.sub.mod", "file": "_patched/edpkg.sub.mod.py"}
    for target, needle in (("edpkg.sub.mod:fn", None), ("edpkg.sub.mod:g", "changed g")):
        _expect(_manifest_check(tmp_path, target, *_stacked(mod, target),
                                {mod["file"]: "def fn(x):\n    return x\n\n\ndef g(x):\n    return 2\n"}), needle, target)
    assert "edpkg" not in sys.modules


def test_a_definition_counts_every_binding_that_decides_it_at_import_time(tmp_path, monkeypatch):
    src = "class C:\n    def m(self):\n        return 1\n\n\ndef fn(x):\n    return x\n"
    stock = _stock_pkg(tmp_path, monkeypatch, "pkg2", "b", src)
    mod = {"module": "pkg2.b", "file": "_patched/pkg2.b.py"}
    variants = {
        "class attribute assigned at module level": ("pkg2.b:C.m", src + "\n\ndef _m2(self):\n    return 2\n\n\nC.m = _m2\n"),
        "setattr at module level": ("pkg2.b:C.m", src + "\nsetattr(C, 'm', lambda self: 2)\n"),
        "redefinition in an if block": ("pkg2.b:fn", src + "\nif True:\n    def fn(x):\n        return -x\n"),
        "rebinding import": ("pkg2.b:fn", src + "\nfrom os.path import basename as fn\n"),
        "class redefined": ("pkg2.b:C.m", src + "\nclass C:\n    def m(self):\n        return 1\n"),
    }
    for name, (target, patched) in variants.items():
        _expect(_manifest_check(tmp_path, name, *_stacked(mod, target), {mod["file"]: patched}),
                "the initial overlay changed", name)
    same = src + "\nsetattr(C, 'm', lambda self: 2)\n"  # the same write on both sides is not a change
    (stock / "pkg2" / "b.py").write_text(same)
    _expect(_manifest_check(tmp_path, "same_in_both", *_stacked(mod, "pkg2.b:C.m"), {mod["file"]: same}), None)


def test_a_per_candidate_integrate_result_counts_as_the_ab_record(tmp_path):
    """With CAND_TAG set the integrator may write only integrate_result_<CAND_TAG>.json (GLM-5.2 c40:
    kf_idx_qk_prep_fused was dropped at validation because no plain integrate_result.json existed)."""
    run_dir = tmp_path / "e2e_x"
    ov = make_overlay(run_dir)
    rec = run_dir / "integrate_kf_c1" / "integrate_result.json"
    tagged = rec.with_name("integrate_result_c0_kf_c1.json")
    rec.rename(tagged)
    check = foc.validate_overlay(ov, "", run_dir)
    assert check["ok"], check["problems"]
    # a partial checkpoint for the same overlay does not shadow the complete tagged record
    rec.write_text(json.dumps({"ab_complete": False, "accepted_overlay": ov}))
    assert foc.validate_overlay(ov, "", run_dir)["ok"]
    # only partial records -> still reported as an incomplete A/B
    tagged.write_text(json.dumps({"ab_complete": False, "accepted_overlay": ov}))
    assert any("not complete" in p for p in foc.validate_overlay(ov, "", run_dir)["problems"])
    # a tagged record written inside the overlay is a record, not overlay content
    first = foc.validate_overlay(ov, "", run_dir)["manifest_sha256"]
    (Path(ov) / "integrate_result_c0_kf_c1.json").write_text("{}")
    assert foc.validate_overlay(ov, "", run_dir)["manifest_sha256"] == first


def _tagged_overlay_without_accepted_overlay(run_dir, short="gemm_rowmajor_small_m", tag="c0_kf_moe_front_wide_m"):
    """A CAND_TAG candidate whose A/B record carries short_name/cand_tag/gate but no accepted_overlay:
    overlay cand_<short>_<tag>, record integrate_result_<tag>.json in the shared candidate dir cand_<short>."""
    ov = Path(run_dir) / "overlay" / f"cand_{short}_{tag}"
    ov.mkdir(parents=True)
    (ov / "sitecustomize.py").write_text("import _kf\n")
    (ov / "_kf.py").write_text("X = 1\n")
    cb = Path(run_dir) / "overlay" / f"cand_{short}"
    (cb / f"cand_{tag}").mkdir(parents=True)
    summary = cb / f"cand_{tag}" / "bench_summary.json"
    summary.write_text("{}")
    return ov, cb / f"integrate_result_{tag}.json", {
        "short_name": short, "cand_tag": tag, "ab_complete": True, "gate": "accepted",
        "measurement_evidence": {"cand_summary": str(summary)}}


def test_a_record_without_accepted_overlay_counts_by_short_name_and_cand_tag(tmp_path):
    run_dir = tmp_path / "e2e_f"
    ov, rec, d = _tagged_overlay_without_accepted_overlay(run_dir)
    rec.write_text(json.dumps(d))
    assert foc.validate_overlay(str(ov), "", run_dir)["ok"]
    rec.write_text(json.dumps({**d, "gate": "stack"}))
    assert foc.validate_overlay(str(ov), "", run_dir)["ok"]
    for gate in ("rejected", "incomplete", None):                            # only a gate that carries it forward
        rec.write_text(json.dumps({**d, "gate": gate}))
        assert not foc.validate_overlay(str(ov), "", run_dir)["ok"]
    for other in ({"cand_tag": "c1_other"}, {"short_name": "other"}, {"short_name": ""}):
        rec.write_text(json.dumps({**d, **other}))
        assert not foc.validate_overlay(str(ov), "", run_dir)["ok"]
    # an explicit accepted_overlay still decides, even when short_name/cand_tag would match
    rec.write_text(json.dumps({**d, "accepted_overlay": str(run_dir / "overlay" / "cand_other")}))
    assert any("no integrate_result.json" in p for p in foc.validate_overlay(str(ov), "", run_dir)["problems"])


def test_definition_helpers_cover_every_binding_form(tmp_path, monkeypatch):
    import ast
    src = ("try:\n    import fast as f\nexcept ImportError:\n    f = None\n"
           "a, (b, c) = 1, (2, 3)\nn: int = 1\nn += 1\nfrom pkg.sub import g\n")
    body = ast.parse(src).body
    scoped = foc._scope(body)
    assert any(isinstance(n, ast.Assign) and foc._binds(n, "f") for n in scoped)   # the except handler's body
    assert foc._names(ast.parse("a, [b, c] = x").body[0].targets[0]) == ["a", "b", "c"]
    assert foc._names(ast.parse("x[0] = 1").body[0].targets[0]) == []
    assert [foc._binds(n, "n") for n in body if isinstance(n, (ast.AnnAssign, ast.AugAssign))] == [True, True]
    assert foc._binds(body[-1], "g") and not foc._binds(body[-1], "pkg")
    assert not foc._binds(ast.parse("pass").body[0], "x")
    assert foc._dotted(ast.parse("f().x").body[0].value) is None
    # _installed_source: an unimportable name, an excluded search base, and a plain (non-package) module.
    assert foc._installed_source("no_such_mod_kf_xyz", []) is None
    monkeypatch.setattr(foc.importlib.util, "find_spec", lambda name: (_ for _ in ()).throw(ValueError()))
    assert foc._installed_source("json", [Path(p).resolve() for p in sys.path if p]) is None
    monkeypatch.undo()
    _write(tmp_path / "plain", {"kf_plain_mod.py": "def f():\n    return 1\n"})
    monkeypatch.syspath_prepend(str(tmp_path / "plain"))
    assert foc._installed_source("kf_plain_mod", []) == tmp_path / "plain" / "kf_plain_mod.py"


def test_a_rebind_site_that_cannot_be_compared_and_a_malformed_initial_manifest(tmp_path, monkeypatch):
    _stock_pkg(tmp_path, monkeypatch, "kfpkg_bad", "m", "def f():\n    return 1\n")
    root = tmp_path / "ov"
    _write(root, {"m.py": "def f(:\n"})
    why = foc._unchanged_rebind_site("kfpkg_bad.m:f", {"module": "kfpkg_bad.m", "file": "m.py"}, root, [root])
    assert why == "cannot compare f: SyntaxError"
    init, new = tmp_path / "init.json", tmp_path / "new.json"
    init.write_text("[1, 2]")
    new.write_text(json.dumps(EMPTY))
    assert "initial _overlay_manifest.json" in foc._manifest_superset_problems(new, init, tmp_path)[0]
    init.write_text(json.dumps({**EMPTY, "modules": {"not": "a list"}}))
    assert any("'modules' is not a list" in p and "initial" in p
               for p in foc._manifest_superset_problems(new, init, tmp_path))
