"""I4: every framework-internal name the sparse-attention code and tables rely on exists in that framework.

vLLM (run in mk-vllm-001, CPU): the classes / functions of ``contract_aliases.SPARSE_VLLM_READS``, the
``get_name()`` values the tables are named by, the attention class's ``attn_backend=`` keyword that
``contract_draft`` reads off the model source, the env vars the tables read, and that each server-log line
``contract_aliases.SPARSE_LOG_PATTERNS`` parses is a message the framework formats (its format string in the
source, the regex matching a formatted instance).
SGLang (run in the SGLang image; skipped elsewhere, like test_frameworks_sglang_image): the names of
``SPARSE_SGLANG_READS``, the env vars, the backend-initialised log line, and the sglang tables' source
citations against the image's own source tree.
"""

import importlib
import importlib.util
import inspect
import os
import re
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import contract_aliases as CA  # noqa: E402


def _have(pkg):
    try:
        return importlib.util.find_spec(pkg) is not None
    except (ImportError, ValueError):
        return False


HAVE_VLLM = _have("vllm")
HAVE_SGLANG = _have("sglang")


def _resolve(reads):
    missing = []
    for m, names in sorted(reads.items()):
        try:
            mod = importlib.import_module(m)
        except Exception as exc:  # noqa: BLE001 (report every failure at once)
            missing.append(f"{m}: import failed: {exc!r}")
            continue
        for n in names:
            obj = mod
            for part in n.split("."):
                if not hasattr(obj, part):
                    missing.append(f"{m}:{n} (no {part!r})")
                    break
                obj = getattr(obj, part)
    return missing


def _resolve_ast(reads):
    """The same check on the installed source without importing it (SGLang's attention modules probe the GPU
    arch at import, which a device-less throw-away container cannot answer): each module's file is found with
    importlib.util.find_spec and parsed; ``Name`` is a top-level class / function / assignment / import of it,
    ``Class.attr`` a method or class-level assignment of that class."""
    import ast
    missing = []
    for m, names in sorted(reads.items()):
        spec = importlib.util.find_spec(m)
        if spec is None or not spec.origin:
            missing.append(f"{m}: not installed")
            continue
        with open(spec.origin) as fh:
            tree = ast.parse(fh.read())
        top = {}
        for n in tree.body:
            if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                top[n.name] = n
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        top[t.id] = n
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    top[(a.asname or a.name).split(".")[0]] = n
        for name in names:
            head, _, attr = name.partition(".")
            node = top.get(head)
            if node is None:
                missing.append(f"{m}:{name} (no {head!r})")
            elif attr and not (isinstance(node, ast.ClassDef) and any(
                    (isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)) and b.name == attr)
                    or (isinstance(b, ast.Assign) and any(isinstance(t, ast.Name) and t.id == attr for t in b.targets))
                    for b in node.body)):
                missing.append(f"{m}:{name} (no {attr!r} in {head})")
    return missing


def _source(m):
    with open(importlib.util.find_spec(m).origin) as fh:
        return fh.read()


@unittest.skipUnless(HAVE_VLLM, "vllm not installed here (run in mk-vllm-001)")
class VllmSparseNamesTest(unittest.TestCase):
    def setUp(self):
        # Scoped: the importers below must see no GPU, but the empty value must not outlive the
        # test (spawned GPU tests later in the same process would inherit it).
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.setdefault("HIP_VISIBLE_DEVICES", "")

    def test_reads_exist(self):
        self.assertEqual(_resolve(CA.SPARSE_VLLM_READS), [])

    def test_get_names(self):
        for (m, cls), want in CA.SPARSE_VLLM_GET_NAMES.items():
            got = getattr(importlib.import_module(m), cls).get_name()
            self.assertEqual(got, want, f"{m}.{cls}.get_name()")
        # every vLLM table name the maps use ships
        for t in list(CA.SPARSE_ATTN_TO_TABLE["vllm"].values()) + list(CA.SPARSE_INDEXER_TO_TABLE["vllm"].values()):
            self.assertTrue(CA.table_exists("vllm", t, os.path.join(os.path.dirname(os.path.join(os.path.dirname(_HERE), "scripts")),
                                                                   "knowledge", "backends")), t)
        self.assertEqual(set(CA.SPARSE_ATTN_BACKEND_CLASSES.values()) - set(CA.SPARSE_ATTN_TO_TABLE["vllm"]), set())

    def test_attn_backend_keyword(self):
        # contract_draft identifies the sparse MLA backend from `attn_backend=<Class>` in the attention class's
        # __init__ (model_source.init_kw_name); the class it names is the one SPARSE_ATTN_BACKEND_CLASSES maps
        from vllm.models.deepseek_v32.amd import rocm
        src = inspect.getsource(rocm.DeepseekV32MLAAttention.__init__)
        hits = re.findall(r"attn_backend=(\w+)", src)
        self.assertEqual(len(set(hits)), 1, hits)
        self.assertIn(hits[0], CA.SPARSE_ATTN_BACKEND_CLASSES)
        self.assertTrue(hasattr(rocm, hits[0]))
        self.assertEqual(getattr(rocm, hits[0]).get_name(), CA.SPARSE_ATTN_BACKEND_CLASSES[hits[0]])

    def test_module_attribute_names(self):
        # (I4 review) the vLLM module attribute names the I4 weight roles (contract_aliases.WEIGHT_ALIASES
        # self_attn.fused_qkv_a_proj / q_a_layernorm / kv_a_layernorm / index_q_proj / index_k_proj / index_k_norm),
        # the recipe's absorbed weights (W_UK_T / W_UV, contract_draft._sparse_indexed_facts) and the indexer
        # cache prefix (the `index` test of the cache key) are read off: each is assigned in the DSA attention
        # source this vLLM ships
        from vllm.models.deepseek_v32 import attention as A
        from vllm.models.deepseek_v32.amd import rocm as R
        src = inspect.getsource(A) + inspect.getsource(R)
        for attr in ("fused_qkv_a_proj", "q_a_layernorm", "kv_a_layernorm", "q_b_proj", "o_proj", "indexer",
                     "wq_b", "wk_weights_proj", "k_norm", "topk_indices_buffer"):
            self.assertRegex(src, r"self\." + attr + r"\b\s*(:[^=\n]*)?=", attr)
        # W_UK_T / W_UV: registered by the MLA layer after loading, read by the DSA attention's forward
        from vllm.model_executor.layers.attention import mla_attention as MA
        msrc = inspect.getsource(MA)
        for attr in ("W_UK_T", "W_UV"):
            self.assertIn(f'replace_parameter(self, "{attr}"', msrc, attr)
            self.assertIn(f"self.{attr}", src, attr)
        self.assertIn('prefix=f"{prefix}.k_cache"', src)
        self.assertIn('prefix=f"{prefix}.indexer"', src)
        for role, alias in (("self_attn.fused_qkv_a_proj", "self_attn.fused_qkv_a_proj"),
                            ("self_attn.index_q_proj", "self_attn.indexer.wq_b"),
                            ("self_attn.index_k_proj", "self_attn.indexer.wk_weights_proj"),
                            ("self_attn.index_k_norm", "self_attn.indexer.k_norm")):
            self.assertIn(alias, CA.WEIGHT_ALIASES[role])

    def test_envs(self):
        import vllm.envs as E
        for k in ("VLLM_ROCM_USE_AITER", "VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA"):
            self.assertIn(k, E.environment_variables)

    def test_log_lines(self):
        # each pattern matches a message formatted from the framework's own format string
        from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops
        from vllm.models.minimax_m3.common import indexer as mi, sparse_attention as ms
        from vllm.models.minimax_m3.amd import indexer_msa as mm
        cases = [
            (ops, '"Using AITER paged-MQA logits from %s."', ("aiter.ops.triton.attention.pa_mqa_logits",),
             "rocm_aiter_sparse_attn_indexer", None, "aiter.ops.triton.attention.pa_mqa_logits"),
            (mi, '"MiniMax M3 indexer: selected Triton (no fmha_sm100) "', (), "MINIMAX_M3_SPARSE_INDEXER", None, "Triton"),
            (mm, '"MiniMax M3 indexer: selected MSA (Triton fp8 MFMA score + top-k) "', (),
             "MINIMAX_M3_SPARSE_INDEXER", None, "MSA"),
            (ms, '"MiniMax M3 sparse attention selected %s (kv_cache_dtype=%s, topk_blocks=%s)"',
             ("Triton", "auto", 16), None, "MINIMAX_M3_SPARSE", "Triton"),
        ]
        for mod, fmt, args, idx, att, word in cases:
            self.assertIn(fmt, inspect.getsource(mod), f"{mod.__name__}: log format moved")
            msg = "INFO 11-17 [x.py:1] " + (eval(fmt) % args if args else eval(fmt))  # noqa: S307 (a literal)
            got = CA.parse_sparse_backends({}, [msg], framework="vllm")
            if idx:
                self.assertEqual((got["indexer_raw"], got["indexer_impl"]), (idx, word), msg)
            if att:
                self.assertEqual((got["sparse_attn_raw"], got["sparse_attn_impl"]), (att, word), msg)


@unittest.skipUnless(HAVE_SGLANG, "sglang not installed here (run in the SGLang image)")
class SglangSparseNamesTest(unittest.TestCase):
    def setUp(self):
        # Scoped: the importers below must see no GPU, but the empty value must not outlive the
        # test (spawned GPU tests later in the same process would inherit it).
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.setdefault("HIP_VISIBLE_DEVICES", "")

    def test_reads_exist(self):
        self.assertEqual(_resolve_ast(CA.SPARSE_SGLANG_READS), [])

    def test_envs_and_args(self):
        src = _source("sglang.srt.environ")
        for k in CA.SPARSE_SGLANG_ENVS:
            self.assertIn(k, src)
        reg = _source("sglang.srt.layers.attention.attention_registry")
        for name in CA.SGLANG_SPARSE_ATTN_ARGS:
            self.assertIn(f'"{name}"', reg)

    def test_log_line(self):
        src = _source("sglang.srt.layers.attention.minimax_sparse_backend")
        self.assertIn("[MiniMaxSparse] Backend initialized", src)
        self.assertIn("main_attn={'MSA' if self.use_msa else 'triton'}", src)
        msg = "[MiniMaxSparse] Backend initialized (score_type='max', main_attn=triton, index_topk_freq=1)"
        got = CA.parse_sparse_backends({}, [msg], framework="sglang")
        self.assertEqual((got["indexer_raw"], got["indexer_impl"]), ("minimax_sparse", "triton"))

    def test_sglang_tables_cite_the_image_source(self):
        import backend_table as BT
        root = os.path.dirname(os.path.dirname(importlib.util.find_spec("sglang").origin))
        for t in ("sgl_dsa", "sgl_minimax_sparse_hip"):
            self.assertEqual(BT.validate(BT.load(t, "sglang"), root), [], t)


if __name__ == "__main__":
    unittest.main()
