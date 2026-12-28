"""Diagnostic CLI: which AITER tuned-GEMM table rows a process would use, and which of them split K (DS-I1).

Not called by plan / init / freeze automatically; stdlib only, never imports aiter (see aiter_env.py). An operator or
the L2 agent runs it inside the deployment container when the smoke reports BASELINE_NOISE on an FP8 block-scale
layer (freeze_doctor FD-BASELINE-NONDET), or records the table set next to an eval.

Why: AITER's CK FP8 block-scale GEMM takes ``splitK`` from the tuned row keyed ``(gfx, cu_num, padded_M, N, K)``
(amd-aiter 0.1.26 ``ops/gemm_op_a8w8.py:468-514`` get_CKGEMM_config, ``gl in [None, 0, 1]`` padded M;
``:1035-1045`` gemm_a8w8_blockscale ``splitK = int(config.get("splitK", 0))``); a row with ``splitK > 0`` runs
KBatch = 2^splitK partial sums with bf16 atomic adds, i.e. run-to-run nondeterministic. Without ``AITER_CONFIG_<FAMILY>`` the table is ``configs/<family>.csv``
merged with every ``configs/model_configs/*<family>*.csv`` that is not ``untuned`` (``jit/core.py:663-700``
get_config_file), so a row tuned for another model applies to any layer with the same shape: DS-I1 was the
Qwen3.5-397B row ``gfx942,304,M=1,N=4096,K=1024,splitK=2`` (``a8w8_blockscale_tuned_gemm_qwen3_5_397b_a13b.csv:151``)
hitting the DeepSeek-V4-Flash shared-expert down_proj at TP2. A split-K row of the model's own table is the same
hazard: the property is splitK, not the file. A pin of two or more files is merged under ``gettempdir()`` -- give
the process a private TMPDIR (``aiter_env.tmpdir_hazard``).

Subcommands (json on stdout)::

  aiter_tables.py record [--family F] [--configs DIR] [--out FILE]
      the table set this env selects: per file path, exists, sha256, rows, split-K rows
  aiter_tables.py scan --shapes N,K [N,K ...] [--gfx gfx942] [--cu 304] [--family F] [--configs DIR]
      the split-K rows of that set whose (N, K) is one of the given shapes (the layer's per-rank GEMM shapes: N =
      output features, K = input features of the weight shard), each with file:line, M, splitK; plus the pin
      suggestion (base table + the model's own files) -- only legitimate if the deployment runs with it.

``--configs`` defaults to ``<installed aiter>/configs``; the env is ``os.environ``.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import aiter_env  # noqa: E402

# family (tuned_file_name of jit/core.py AITER_CONFIG) -> its env variable; same csv schema (gfx, cu_num, M, N, K, ...,
# splitK); one row per family, add more as needed
FAMILIES = {
    "a8w8_blockscale_tuned_gemm": "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE",
    "a8w8_blockscale_bpreshuffle_tuned_gemm": "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE",
    "a8w8_tuned_gemm": "AITER_CONFIG_GEMM_A8W8",
    "a8w8_bpreshuffle_tuned_gemm": "AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE",
}
DEFAULT_FAMILY = "a8w8_blockscale_tuned_gemm"


def configs_dir(pkg=None):
    pkg = aiter_env.pkg_dir() if pkg is None else pkg
    return os.path.join(pkg, "configs") if pkg else ""


def table_set(environ, configs, family=DEFAULT_FAMILY):
    """(source, files) like get_config_file: the stripped env value split on os.pathsep, else the base csv + the
    non-untuned ``model_configs/*<family>*.csv`` (sorted here; AITER's Path.glob order only affects the merge's row
    order, not which rows exist)."""
    env_name = FAMILIES.get(family, "")
    pin = (environ.get(env_name) or "").strip() if env_name else ""
    if pin:
        return env_name, pin.split(os.pathsep)
    mc = sorted(p for p in glob.glob(os.path.join(configs, "model_configs", f"*{family}*.csv"))
                if os.path.isfile(p) and "untuned" not in os.path.basename(p))
    return "default", [os.path.join(configs, f"{family}.csv")] + mc


def read_rows(path):
    """[(line, row dict)] of a csv (line = 1-based file line); [] for a missing / unreadable file."""
    try:
        with open(path, newline="") as fh:
            return [(i, r) for i, r in enumerate(csv.DictReader(fh), start=2)]
    except (OSError, UnicodeError, csv.Error):
        return []


def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def split_k_rows(files, gfx=None, cu=None, shapes=None):
    """Rows with splitK > 0, optionally of one gfx / cu_num (a file without a gfx column matches on cu_num only, like
    get_CKGEMM_config's fallback key) and (N, K) in ``shapes``."""
    out = []
    for f in files:
        for line, r in read_rows(f):
            sk = _int(r.get("splitK"))
            if not sk or sk <= 0:
                continue
            if gfx and "gfx" in r and r["gfx"] != gfx:
                continue
            if cu is not None and _int(r.get("cu_num")) != int(cu):
                continue
            nk = (_int(r.get("N")), _int(r.get("K")))
            if shapes is not None and nk not in shapes:
                continue
            out.append({"file": f, "line": line, "gfx": r.get("gfx"), "cu_num": _int(r.get("cu_num")),
                        "M": _int(r.get("M")), "N": nk[0], "K": nk[1], "splitK": sk, "libtype": r.get("libtype")})
    return out


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def record(environ, configs, family=DEFAULT_FAMILY):
    src, files = table_set(environ, configs, family)
    rows = []
    for f in files:
        ok = os.path.isfile(f)
        rows.append({"path": f, "exists": ok, "sha256": _sha(f) if ok else None, "rows": len(read_rows(f)),
                     "split_k_rows": len(split_k_rows([f]))})
    return {"family": family, "env": FAMILIES.get(family), "source": src, "files": rows,
            "tmpdir": aiter_env.effective_tmpdir(environ)[0]}


def scan(environ, configs, shapes, gfx=None, cu=None, family=DEFAULT_FAMILY):
    src, files = table_set(environ, configs, family)
    hits = split_k_rows(files, gfx, cu, set(shapes))
    for h in hits:
        h["at"] = f"{h['file']}:{h['line']}"
    base = os.path.join(configs, f"{family}.csv")
    return {"family": family, "source": src, "files": len(files), "shapes": [list(s) for s in shapes],
            "gfx": gfx, "cu_num": cu, "split_k_hits": hits,
            "suggest": (f"{FAMILIES.get(family)}={base}{os.pathsep}<the model's own model_configs/*{family}*.csv> and "
                        "TMPDIR=<a private existing dir>; only if the deployment runs with the same env, then "
                        "re-plan / re-freeze with it (--env)") if hits else ""}


def _shape(s):
    n, k = s.split(",")
    return int(n), int(k)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("record", "scan"):
        p = sub.add_parser(name)
        p.add_argument("--family", default=DEFAULT_FAMILY, choices=sorted(FAMILIES))
        p.add_argument("--configs", default=None, help="AITER configs dir (default: <installed aiter>/configs)")
        if name == "record":
            p.add_argument("--out", default=None)
        else:
            p.add_argument("--shapes", nargs="+", type=_shape, required=True, metavar="N,K")
            p.add_argument("--gfx", default=None)
            p.add_argument("--cu", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = a.configs or configs_dir()
    if not cfg or not os.path.isdir(cfg):
        print(f"aiter_tables: no AITER configs dir ({cfg or 'aiter not installed'}); pass --configs", file=sys.stderr)
        return 2
    env = dict(os.environ)
    if a.cmd == "record":
        out = record(env, cfg, a.family)
    else:
        out = scan(env, cfg, a.shapes, a.gfx, a.cu, a.family)
    text = json.dumps(out, indent=1)
    if a.cmd == "record" and a.out:
        with open(a.out, "w") as fh:
            fh.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
