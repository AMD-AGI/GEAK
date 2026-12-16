"""cases.py for the toy layer task (mp_harness contract). Identical on both legs."""

import torch
import torch.distributed as dist

H = 256
TOKENS = (1, 7, 32)
_layer = None


def setup(h, meta, rank, world):
    global _layer
    dist.init_process_group("nccl", rank=rank, world_size=world)
    import toyfw.layer as L          # resolves to the candidate's class under _cand_overlay
    _layer = L.ToyLayer(H, seed=int(meta["weights_seed"]))


def teardown():
    close = getattr(type(_layer), "mk_close", None)
    if close:
        close()
    dist.barrier()
    dist.destroy_process_group()


def call(args):
    with torch.no_grad():
        return _layer(*args)


def _inputs(m, g):
    x = torch.randn(m, H, generator=g, device="cuda").to(torch.bfloat16)
    r = torch.randn(m, H, generator=g, device="cuda").to(torch.bfloat16)
    return x, r


def _ref(args, meta):
    from toyfw.layer import reference_weights
    norm_w, w = (t.double() for t in reference_weights(H, int(meta["weights_seed"])))
    x, r = (t.double().cpu() for t in args)
    hsum = x + r
    y = hsum * torch.rsqrt(hsum.pow(2).mean(-1, keepdim=True) + 1e-6) * norm_w
    return (y @ w.t()).float().cuda(), hsum.float().cuda()


def timing_cases(h, meta):
    g = torch.Generator(device="cuda").manual_seed(7)
    return [{"sig": f"m{m}", "m": m, "args": _inputs(m, g)} for m in TOKENS]


def random_shapes(h, meta):
    return [{"sig": f"m{m}", "make_inputs": (lambda rng, m=m: _inputs(m, rng))} for m in TOKENS]


def eager_cases(h, meta):
    g = torch.Generator(device="cuda").manual_seed(11)
    out = []
    for m in TOKENS:
        args = _inputs(m, g)
        out.append({"sig": f"m{m}", "args": args, "ref": _ref(args, meta)})
    return out


def sequence_cases(h, meta):
    g = torch.Generator(device="cuda").manual_seed(13)
    out = []
    for m in (32, 1, 32, 7, 1):
        args = _inputs(m, g)
        out.append({"sig": f"m{m}", "args": args, "ref": _ref(args, meta)})
    return out


def replay(h, meta):
    """Capture once at the largest M, replay smaller batches padded into the same storage."""
    cap = max(TOKENS)
    sx = torch.zeros(cap, H, dtype=torch.bfloat16, device="cuda")
    sr = torch.zeros_like(sx)
    so, sres = torch.zeros_like(sx), torch.zeros_like(sx)
    cur = {"m": cap}

    def fill(case):
        x, r = case["args"]
        m = x.shape[0]
        sx.zero_()
        sr.zero_()
        sx[:m].copy_(x)
        sr[:m].copy_(r)
        cur["m"] = m

    def run():
        out, res = call((sx, sr))
        so.copy_(out)
        sres.copy_(res)

    def read_out():
        return so[:cur["m"]].clone(), sres[:cur["m"]].clone()

    g = torch.Generator(device="cuda").manual_seed(19)
    ms = sorted(TOKENS, reverse=True)
    cases = []
    for m in ms:
        args = _inputs(m, g)
        cases.append({"sig": f"m{m}", "args": args, "ref": _ref(args, meta)})
    return {"fill": fill, "run": run, "read_out": read_out, "cases": cases, "capture_idx": 0}


def independence_pair(h, meta):
    g = torch.Generator(device="cuda").manual_seed(17)
    return _inputs(7, g), _inputs(7, g)
