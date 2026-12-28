"""layer/tools/write_iface.py (unpinned): refuses to derive the instance before the task controls exist (MKUT8 T11:
a first pass on an empty controls/ recorded iface.norms 0, which would drop the family's required norm category)."""
import json
import os
import subprocess
import sys

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_refuses_empty_controls(tmp_path):
    t = tmp_path / "task"
    (t / "controls").mkdir(parents=True)
    (t / "run").mkdir()
    (t / "controls" / "controls.json").write_text("{}")
    (t / "meta.json").write_text(json.dumps({"tp": 2}))
    r = subprocess.run([sys.executable, "-B", os.path.join(LAYER, "tools", "write_iface.py"), "--task", str(t)],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode == 2 and "REFUSED" in r.stdout and "plan_controls" in r.stdout, r.stdout + r.stderr
    assert not (t / "run" / "layer_iface.json").exists()


def test_served_prefix(tmp_path):
    # MKUT8 T15n (SGLang key = module path) and T19 (MiniMax-M3 key path != module path): layer.prefix came out ""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_t_wi", os.path.join(LAYER, "tools", "write_iface.py"))
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    t = tmp_path / "task"
    (t / "facts").mkdir(parents=True)
    meta = {"representative_index": 3}
    assert W.served_prefix(str(t), meta, "model.layers.3") == "model.layers.3"
    (t / "facts" / "kv.json").write_text(json.dumps({"caches": [
        {"key": "language_model.model.layers.3.self_attn.attn", "path": "self_attn"}]}))
    assert W.served_prefix(str(t), meta, "") == "language_model.model.layers.3"
    (t / "freeze_spec.json").write_text(json.dumps({"prefix": "model.layers.3"}))
    assert W.served_prefix(str(t), meta, "") == "model.layers.3"
