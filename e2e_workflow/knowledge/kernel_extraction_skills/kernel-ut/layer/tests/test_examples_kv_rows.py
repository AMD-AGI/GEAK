"""The SGLang 1-pool shim's kv_rows names its entries by the facts/kv.json cache key (MKUT8 T07: OLD's
"<path>:k" / "<path>:v" matched no key, so a per-pool skip_kv_write@<key> raised). CPU, fake sglang pool."""
import importlib.util
import json
import os
import shutil
import sys
import types

import pytest

import example_hooks

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(LAYER, "examples")


def test_sglang_kv_rows_uses_kv_json_keys(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    task = tmp_path / "task"
    example_hooks.copy("sglang", task / "hooks")
    shutil.copy(os.path.join(EX, "decoder_residual_1pool", "sglang_mt", "layer_hooks.py"), task / "layer_hooks.py")
    (task / "mk_ut").mkdir()
    (task / "facts").mkdir()
    (task / "meta.json").write_text(json.dumps({"tp": 2, "layer_harness": "cases_sglang_mt", "sgl_fix": {
        "schema": "mk.sgl_fix/1", "generation": "r1", "version": "3"}}))
    (task / "facts" / "kv.json").write_text(json.dumps({"caches": [
        {"key": "self_attn.attn", "path": "self_attn.attn", "attn_module": "self_attn.attn"}]}))
    kb, vb = torch.zeros(16, 4, dtype=torch.bfloat16), torch.ones(16, 4, dtype=torch.bfloat16)
    pool = types.SimpleNamespace(get_key_buffer=lambda lid: kb, get_value_buffer=lambda lid: vb)
    fc = types.ModuleType("sglang.srt.model_executor.forward_context")
    fc.get_token_to_kv_pool = lambda: pool
    for name in ("sglang", "sglang.srt", "sglang.srt.model_executor"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, fc.__name__, fc)

    class Attn(torch.nn.Module):
        tp_k_head_num, layer_id = 1, 3

    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    layer.self_attn.attn = Attn()
    fb = types.SimpleNamespace(out_cache_loc=torch.tensor([5, 6]))
    before = set(sys.modules)
    try:
        spec = importlib.util.spec_from_file_location("_mk_test_kv_rows_lh", str(task / "layer_hooks.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        rows = m.kv_rows(layer, (None, None, fb), {})
        assert sorted(rows) == ["self_attn.attn", "self_attn.attn:v"]
        t, dim, idx = rows["self_attn.attn"]
        assert t.dtype == torch.uint8 and dim == 0 and idx.tolist() == [5, 6]
        (task / "facts" / "kv.json").write_text(json.dumps({"caches": [{"key": "other", "path": "other"}]}))
        with pytest.raises(RuntimeError, match="no facts/kv.json cache"):
            m.kv_rows(layer, (None, None, fb), {})
    finally:
        for k in set(sys.modules) - before:
            sys.modules.pop(k, None)
