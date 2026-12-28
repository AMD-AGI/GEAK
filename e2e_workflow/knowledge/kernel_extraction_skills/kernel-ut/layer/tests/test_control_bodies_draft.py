"""MKDRAFT-3 (3): the three custom drafter control bodies in examples/sglang/control_bodies_sglang.py
(DRAFT_CONTROL_BODIES: swap_entry_norms, seed_row0, seed_count_by_position), rendered by tools/plan_controls.py
render_control around a FAKE entry owner shaped like SGLang ca4 DeepseekModelNextN (enorm / hnorm / decoder called
as decoder(positions, h, forward_batch, zero_allocator, prev_topk_indices=seed)). Each body changes exactly what it
claims while the forward runs and restores everything after it; the SGLang bodies every target task renders are not
changed. Fails on 68fb3fd5 (no DRAFT_CONTROL_BODIES)."""
import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(LAYER, "examples", "sglang", "control_bodies_sglang.py")
TOOL = os.path.join(LAYER, "tools", "plan_controls.py")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def CB():
    return _load("_t_cb_sglang_draft", EX)


@pytest.fixture(scope="module")
def P():
    return _load("_t_pc_draft", TOOL)


FAKE_SRC = '''
import torch
from torch import nn


class Dec(nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, positions, h, forward_batch, zero_allocator, prev_topk_indices=None):
        self.seen.append(None if prev_topk_indices is None else prev_topk_indices.clone())
        return h * 1.0, None


class Norm(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = nn.Parameter(w)

    def forward(self, x):
        return x * self.weight


class NextN(nn.Module):
    def __init__(self):
        super().__init__()
        self.enorm = Norm(torch.full((4,), 2.0))
        self.hnorm = Norm(torch.full((4,), 3.0))
        self.decoder = Dec()
        self.seen_entry = []

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        e, h = input_embeds, forward_batch.spec_info.hidden_states
        x = torch.cat((self.enorm(e), self.hnorm(h)), dim=-1)
        self.seen_entry.append(x.clone())
        seed = forward_batch.spec_info.dsa_topk_indices if forward_batch.reuse_dsa_topk_indices else None
        out, _ = self.decoder(positions, x, forward_batch, None, prev_topk_indices=seed)
        return out
'''


@pytest.fixture()
def fake(tmp_path, monkeypatch):
    mod = types.ModuleType("_mk_fake_nextn")
    exec(compile(FAKE_SRC, "_mk_fake_nextn", "exec"), mod.__dict__)
    monkeypatch.setitem(sys.modules, "_mk_fake_nextn", mod)
    return mod


def _control(P, CB, kind):
    src = P.render_control("_mk_fake_nextn:NextN", kind, "custom", "drafter control", "",
                           bodies={"custom": CB.DRAFT_CONTROL_BODIES[kind]})
    ns = {}
    exec(compile(src, f"<control {kind}>", "exec"), ns)
    return ns["MkNextN"]


def _batch(seed, reuse=True):
    T = seed.shape[0] if seed is not None else 3
    return types.SimpleNamespace(reuse_dsa_topk_indices=reuse,
                                 spec_info=types.SimpleNamespace(hidden_states=torch.ones(T, 4),
                                                                 dsa_topk_indices=seed))


def _seed():
    # 3 requests, width 6: request r's valid entries are 0..2+r (sequence positions), -1 padded; distinct rows
    s = torch.full((3, 6), -1, dtype=torch.int32)
    for r in range(3):
        s[r, :3 + r] = torch.arange(3 + r, dtype=torch.int32)
    return s


def test_contract_names(CB):
    assert set(CB.DRAFT_CONTROL_BODIES) == {"swap_entry_norms", "seed_row0", "seed_count_by_position"}
    assert not set(CB.DRAFT_CONTROL_BODIES) & (set(CB.CONTROL_BODIES) | set(CB.PLAN_BODIES))
    head = " ".join(open(EX).read(6000).split())
    assert "DRAFT_CONTROL_BODIES" in head and "WRITTEN FOR SGLang 0.0.0+gca4bedfffa, commit ca4bedfffa" in head


def test_swap_entry_norms(P, CB, fake):
    Mk = _control(P, CB, "swap_entry_norms")
    m = Mk()
    e, fb = torch.ones(3, 4), _batch(_seed())
    m.forward(None, torch.tensor([3, 4, 5]), fb, input_embeds=e)
    x = m.seen_entry[-1]
    assert torch.equal(x[:, :4], torch.full((3, 4), 3.0)) and torch.equal(x[:, 4:], torch.full((3, 4), 2.0))
    assert torch.equal(m.enorm.weight, torch.full((4,), 2.0)) and torch.equal(m.hnorm.weight, torch.full((4,), 3.0))
    base = fake.NextN()
    base.forward(None, torch.tensor([3, 4, 5]), fb, input_embeds=e)
    assert torch.equal(base.seen_entry[-1][:, :4], torch.full((3, 4), 2.0))


def test_seed_row0(P, CB, fake):
    Mk = _control(P, CB, "seed_row0")
    m = Mk()
    seed = _seed()
    m.forward(None, torch.tensor([3, 4, 5]), _batch(seed), input_embeds=torch.ones(3, 4))
    got = m.decoder.seen[-1]
    assert torch.equal(got, seed[:1].expand(3, 6)) and not torch.equal(got, seed)
    assert torch.equal(seed, _seed())                    # the framework's seed buffer is not changed
    assert "forward" not in vars(m.decoder)               # restored
    m.forward(None, torch.tensor([3, 4, 5]), _batch(None, reuse=False), input_embeds=torch.ones(3, 4))
    assert m.decoder.seen[-1] is None                     # a draft extend (no seed): untouched


def test_seed_count_by_position(P, CB, fake):
    Mk = _control(P, CB, "seed_count_by_position")
    m = Mk()
    seed = _seed()
    pos = torch.tensor([3, 4, 5])                     # decode step j=1: one more valid key than the seed per request
    m.forward(None, pos, _batch(seed), input_embeds=torch.ones(3, 4))
    got = m.decoder.seen[-1]
    for r in range(3):
        n = min(int(pos[r]) + 1, 6)
        want = torch.tensor([c if c < n else -1 for c in range(6)], dtype=torch.int32)
        assert torch.equal(got[r], want), (r, got[r])
        assert int((got[r] >= 0).sum()) == int((seed[r] >= 0).sum()) + 1
    assert got.dtype == seed.dtype and torch.equal(seed, _seed()) and "forward" not in vars(m.decoder)
    # a full seed (context >= width): the counted rows equal arange(width) -- why the family needs seed_has_pad
    full = torch.arange(6, dtype=torch.int32).repeat(3, 1)
    m.forward(None, torch.tensor([9, 9, 9]), _batch(full), input_embeds=torch.ones(3, 4))
    assert torch.equal(m.decoder.seen[-1], full)


def test_bodies_render_through_framework_controls(P, CB, monkeypatch):
    """The shipped example is the one plan_controls loads for sglang; its draft bodies render to valid Python."""
    monkeypatch.delenv("MK_CONTROLS_FW_DIR", raising=False)
    P._FW_CACHE.clear()
    fc = P.framework_controls("sglang")
    for kind, body in fc["module"].DRAFT_CONTROL_BODIES.items():
        compile(P.render_control("m.x:L", kind, "custom", "b", "", bodies={"custom": body}), kind, "exec")
