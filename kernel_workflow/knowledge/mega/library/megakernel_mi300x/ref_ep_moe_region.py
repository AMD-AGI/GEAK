"""mono lane: the whole EP8 MoE layer as ONE persistent HIP kernel per rank (kernel_src/mega_moe.hip).

topk+renorm, 1x128 fnuz fp8 quant, P2P dispatch into static [parity][src][token] slots of the mori shmem
symmetric heap (uncached) with monotone epoch flags, in-kernel per-expert row lists, fp8 128x128 block-scale
GEMM1+SiLU*up (fp8 1x32 requant) -> GEMM2 (fp32 accumulation), weighted int8 (fp32 scale per 16 features) P2P push into the token owner's
[token][k] slot, per-(token,k) flags, owner sums -> bf16 out.  Graph-capturable: one launch, no host sync.
"""
import os
from pathlib import Path

import torch

_DIR = Path(__file__).resolve().parent
_S = {}
NB = int(os.environ.get("MONO_NB", "38"))      # blocks per XCD (8 XCDs, 1 block/CU)
MAXT = 128


def _build():
    from torch.utils.cpp_extension import load
    defs = [d for d in os.environ.get("MONO_DEFS", "").split(",") if d]   # dev arms only (unset in UT)
    tag = "".join(c if c.isalnum() else "_" for c in "_".join(defs))
    # MFMA dst/srcC in arch VGPRs (not AGPRs): removes most v_accvgpr_read/write around the per-k-block scale FMAs
    xf = [] if "MFMAV=0" in defs else ["-mllvm", "-amdgpu-mfma-vgpr-form"]
    return load(name="gf_mega_moe_r6" + (("_" + tag) if tag else ""), sources=[str(_DIR / "mega_moe.hip")],
                extra_cuda_cflags=["-O3", "--offload-arch=gfx942"] + xf + ["-D" + d for d in defs], verbose=False)


def _state(ctx):
    s = _S.get("s")
    if s is not None:
        return s
    import mori
    mod = _build()
    rank, ws = ctx["rank"], ctx["world_size"]
    assert ws == 8 and ctx["max_tokens_per_rank"] <= MAXT
    H = ctx["hidden"]
    sizes = dict(recv_x=2 * 8 * MAXT * H, recv_s=2 * 8 * MAXT * 32 * 4, meta=2 * 8 * MAXT * 16 * 4,
                 dflag=8 * MAXT * 4, comb=2 * MAXT * 8 * H * 2, cflag=MAXT * 8 * 4)
    offs, tot = {}, 0
    for k, v in sizes.items():
        offs[k] = tot
        tot += (v + 4095) // 4096 * 4096
    torch.cuda.synchronize()
    base = mori.shmem.shmem_malloc(tot)
    assert base != 0
    buf = torch.as_tensor(mori.shmem.MoriShmemBuffer(base, tot, torch.uint8), device="cuda")
    buf.zero_()
    torch.cuda.synchronize()
    peers = [base if p == rank else mori.shmem.shmem_ptr_p2p(base, rank, p) for p in range(8)]
    assert all(p != 0 for p in peers)
    pp = {k: [p + offs[k] for p in peers] for k in sizes}
    dev = "cuda"
    loc = dict(
        A1=torch.empty(16 * 1024 * H, dtype=torch.uint8, device=dev),
        A1s=torch.zeros(16 * 32 * 1024, dtype=torch.float32, device=dev),
        act=torch.empty(16 * 1024 * 1536, dtype=torch.bfloat16, device=dev),
        acts=torch.zeros(16 * 48 * 1024, dtype=torch.float32, device=dev),
        list=torch.zeros(16 * 1024, dtype=torch.int32, device=dev),
        lw=torch.zeros(16 * 1024, dtype=torch.float32, device=dev),
        cnt=torch.zeros(64, dtype=torch.int32, device=dev),
        sync=torch.zeros(4096, dtype=torch.int32, device=dev),
        st=torch.zeros(8 * NB, dtype=torch.int32, device=dev),
        ts=torch.zeros(8 * NB * 8, dtype=torch.int64, device=dev))
    # XCD placement check: the kernel assumes block b runs on XCD b % 8
    xcc = torch.full((8 * NB,), -1, dtype=torch.int32, device=dev)
    mod.probe(xcc.data_ptr(), 8 * NB)
    torch.cuda.synchronize()
    exp = torch.arange(8 * NB, device=dev, dtype=torch.int32) % 8
    assert torch.equal(xcc, exp), f"XCD mapping differs: {xcc[:16].tolist()}"
    sargs = (pp["recv_x"], pp["recv_s"], pp["meta"], pp["dflag"], pp["comb"], pp["cflag"],
             loc["A1"].data_ptr(), loc["A1s"].data_ptr(), loc["act"].data_ptr(), loc["acts"].data_ptr(),
             loc["list"].data_ptr(), loc["lw"].data_ptr(), loc["cnt"].data_ptr(), loc["sync"].data_ptr(),
             loc["st"].data_ptr(), rank, NB)
    mod.setup(*sargs)
    mori.shmem.shmem_barrier_all()
    torch.cuda.synchronize()
    s = _S["s"] = dict(mod=mod, _setup_args=sargs, buf=buf, loc=loc, ts=loc["ts"],
                       tsp=loc["ts"].data_ptr() if os.environ.get("MONO_TS") == "1" else 0)
    return s


def _shuffle_w1(w1):
    """[16, 3072, 4096] fp8 -> per (expert, cta s, k-block, wave, tile, v, lane) 16-byte chunks (gemm_first layout)."""
    ne = w1.shape[0]
    s = torch.arange(16).view(16, 1, 1, 1)
    w = torch.arange(4).view(1, 4, 1, 1)
    i = torch.arange(16).view(1, 1, 1, 16)
    fb = 96 * s + 24 * w
    r0 = (fb + i).expand(16, 4, 1, 16)
    r1 = (1536 + fb + i).expand(16, 4, 1, 16)
    r2 = torch.where(i < 8, fb + 16 + i, 1536 + fb + 16 + (i - 8)).expand(16, 4, 1, 16)
    idx = torch.cat([r0, r1, r2], dim=2).reshape(-1).to(w1.device)
    u = w1.view(torch.uint8)[:, idx]
    u = u.view(ne, 16, 4, 3, 16, 32, 4, 2, 16)                          # e s w t i kb q v b
    return u.permute(0, 1, 5, 2, 3, 7, 6, 4, 8).contiguous().view(-1)   # e s kb w t v q i b


def _shuffle_w2(w2, lay=0):
    """[16, 4096, 1536] fp8 -> per (expert, cta s, k-step 64, wave, tile, lane) 16-byte chunks.
    lay 1 (fp8 GEMM2): lane q's 16 bytes are k = 8q..8q+7 and 32+8q..32+8q+7 of the k-step (MFMA 16x16x32 order)."""
    ne = w2.shape[0]
    if lay == 1:
        u = w2.view(torch.uint8).view(ne, 16, 4, 4, 16, 24, 2, 4, 8)   # e s w t i ks h q bb
        return u.permute(0, 1, 5, 2, 3, 7, 4, 6, 8).contiguous().view(-1)   # e s ks w t q i h bb
    u = w2.view(torch.uint8).view(ne, 16, 4, 4, 16, 24, 4, 16)          # e s w t i ks q b
    u = u.permute(0, 1, 5, 2, 3, 6, 4, 7).contiguous().view(-1)         # e s ks w t q i b
    if lay == 2:   # byte bits s eeee mmm -> s e0 m2 m1 m0 e3 e2 e1 (kernel W2ENC remap: bf16 hi = b&0x87, lo = (b<<1)&0xf0)
        u = (u & 0x80) | ((u & 0x0F) << 3) | ((u >> 4) & 0x07)
    return u


def _weights(ctx, lay):
    key = "_wp%d" % lay
    w = ctx.get(key)
    if w is None:   # one-time per buffer set: per-CTA contiguous weight streams
        w = ctx[key] = (_shuffle_w1(ctx["w1"].contiguous()), _shuffle_w2(ctx["w2"].contiguous(), lay))
    return w


def region(ctx):
    s = _state(ctx)
    w1p, w2p = _weights(ctx, getattr(s["mod"], "w2lay", 0))
    x, logits = ctx["x"], ctx["logits"]
    m = x.shape[0]
    out = ctx.get("_out")
    if out is None or out.shape[0] != m:
        out = ctx["_out"] = torch.empty(m, x.shape[1], dtype=torch.bfloat16, device=x.device)
    s["mod"].run(x.data_ptr(), logits.data_ptr(), out.data_ptr(), w1p.data_ptr(), ctx["w1_scale"].data_ptr(),
                 w2p.data_ptr(), ctx["w2_scale"].data_ptr(), m, s["tsp"])
    return out
