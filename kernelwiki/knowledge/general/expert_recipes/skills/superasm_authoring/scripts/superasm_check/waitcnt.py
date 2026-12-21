# superasm_check — compiler-style static checks for superasm (ROCm Super Assembler) / gfx942 assembly
"""s_waitcnt verification by abstract interpretation on the CFG (rules WC-* in rules.py).

Counter model (CDNA3 ISA §4.4; LLVM SIInsertWaitcnts):
  * VM_CNT: every MUBUF/MTBUF/FLAT(global/scratch/flat) load, store and atomic; returns IN ORDER, loads and stores
    mixed ("Memory reads and writes return in the order they were issued, including mixing reads and writes").
  * LGKM_CNT: LDS (DS) ops return in order among themselves; SMEM returns out of order (only lgkmcnt(0) is a
    guarantee), FLAT (flat_*) also counts here (treated as out of order), s_sendmsg too.
  * EXEC=0 VMEM instructions still issue and count (§4.3 "no optimization when EXEC = 0") - confirmed by GPU E7b.
State per pending register unit: k = number of newer events of the same in-order type issued after its producer
(the producer is complete once the counter is <= k), kf = how many of those ran with a provably full EXEC.
s_waitcnt X(N) retires every unit with k >= N. Joins keep a unit pending if pending on any path, with min(k).

Errors: read of a pending unit (WC-RAW), overwrite of a pending load destination (WC-WAW).
Warnings: SMEM result trusted after lgkmcnt(N>0) (WC-SMEM-PARTIAL), s_barrier with LDS writes in flight
(WC-BARRIER-LDS), waits that could be looser without any race (WC-LOOSE, by a what-if forward check).
"""
from __future__ import annotations

from functools import lru_cache

from . import isa_model as I
from .dataflow import exec_state
from .parse import Inst, Kernel, parse_waitcnt
from .rules import Finding, mk

VM_CAP = 64       # vmcnt is 6 bits: a 64th newer event cannot issue until the oldest returned
DS_CAP = 16
LDSW = ("ldsw", 0)        # pseudo unit: LDS write in flight
LDSDMA = ("ldsdma", 0)    # pseudo unit: buffer/global load ... lds (writes LDS through VM_CNT)
VMST = ("vmst", 0)        # pseudo unit: a VMEM store/atomic in flight (memory ordering, not a register)


def is_ordering_point(inst: Inst) -> bool:
    """Instructions whose correctness can depend on earlier stores having completed (release semantics): barriers,
    atomics, stores/loads with scope bits (flags, cross-WG handshakes), cache control, messages."""
    m = inst.mnem
    return (m in ("s_barrier", "s_sendmsg", "s_sendmsghalt", "s_endpgm") or I.is_atomic(m) or I.is_cache_ctl(m)
            or (I.is_vmem(m) and ("sc1" in inst.mods or "sc0" in inst.mods and I.is_store(m) or "glc" in inst.mods))
            or m.startswith("s_store") or m.startswith("s_dcache"))


class St:
    """One path-class of the abstract state. vm/ds: unit -> (k, kf, esym); ooo: unit -> kind.
    preds: frozenset of (cmp key, bool) known on this path class; esym: symbolic EXEC; saved: SGPR pair -> esym."""
    __slots__ = ("vm", "ds", "ooo", "preds", "esym", "saved", "scc")

    def __init__(self, vm=None, ds=None, ooo=None, preds=frozenset(), esym=("E0",), saved=(), scc=None):
        self.vm = vm or {}
        self.ds = ds or {}
        self.ooo = ooo or {}
        self.preds = preds
        self.esym = esym
        self.saved = saved
        self.scc = scc

    def copy(self):
        return St(dict(self.vm), dict(self.ds), dict(self.ooo), self.preds, self.esym, self.saved, self.scc)

    def key(self):
        return (tuple(sorted(self.vm.items(), key=repr)), tuple(sorted(self.ds.items(), key=repr)),
                tuple(sorted(self.ooo.items())), self.preds, self.esym, self.saved, self.scc)

    def join(self, o: "St") -> "St":
        def j(a, b):
            out = dict(a)
            for u, (k, kf, e) in b.items():
                if u in out:
                    k0, kf0, e0 = out[u]
                    out[u] = (min(k0, k), min(kf0, kf), e0 if e0 == e else None)
                else:
                    out[u] = (k, kf, e)
            return out
        ooo = dict(self.ooo)
        ooo.update(o.ooo)
        saved = tuple(sorted(set(self.saved) & set(o.saved)))
        return St(j(self.vm, o.vm), j(self.ds, o.ds), ooo, self.preds & o.preds,
                  self.esym if self.esym == o.esym else ("J",), saved, self.scc if self.scc == o.scc else None)

    def pending(self, u):
        if u in self.vm:
            return "vm", self.vm[u]
        if u in self.ds:
            return "ds", self.ds[u]
        if u in self.ooo:
            return self.ooo[u], None
        return None, None


MAX_DISJ = 6


def merge_disj(states: list) -> list:
    """Group path classes by their predicate set; cap the number of classes."""
    by: dict = {}
    for st in states:
        by[st.preds] = st if st.preds not in by else by[st.preds].join(st)
    out = list(by.values())
    if len(out) > MAX_DISJ:
        acc = out[0]
        for st in out[1:]:
            acc = acc.join(st)
        out = [acc]
    return out


def _depth(sym) -> int:
    d = 0
    while isinstance(sym, tuple) and len(sym) == 3 and isinstance(sym[1], tuple):
        d += 1
        sym = sym[1]
    return d


def _mk_sym(idx, parent, disjoint=None):
    if _depth(parent) > 4:
        return ("?", idx)
    return (idx, parent, disjoint)


def esym_disjoint(cur, e) -> bool:
    """True if EXEC symbol `cur` is provably disjoint from `e` (the mask a pending op was issued under)."""
    if not (isinstance(cur, tuple) and len(cur) == 3) or cur[2] is None or e is None:
        return False
    d = cur[2]
    x = e
    for _ in range(8):
        if x == d:
            return True
        if isinstance(x, tuple) and len(x) == 3 and isinstance(x[1], tuple):
            x = x[1]          # e is a subset of its parent
        else:
            break
    return False


def update_exec(st: St, inst: Inst) -> None:
    """Symbolic EXEC tracking (in place on a copied state)."""
    m = inst.mnem
    ops = inst.ops
    saved = dict(st.saved)

    def sreg(o):
        return o.reg.lo if (o.kind == "reg" and o.reg.file == "s") else None
    if m == "s_mov_b64" and len(ops) == 2 and ops[1].kind == "reg" and ops[1].reg.file == "exec" and sreg(ops[0]) is not None:
        saved[sreg(ops[0])] = st.esym
        st.saved = tuple(sorted(saved.items(), key=repr))
        return
    writes_exec = any(r.file == "exec" for r, _ in inst.writes)
    # invalidate saved copies overwritten by this instruction (except the saveexec destination below)
    for r, _ in inst.writes:
        if r.file == "s":
            for b in list(saved):
                if r.lo <= b + 1 and b <= r.hi:
                    saved.pop(b, None)
    if not writes_exec:
        st.saved = tuple(sorted(saved.items(), key=repr))
        return
    cur = st.esym
    new = _mk_sym(inst.idx, ("?",), None)
    if m.endswith("saveexec_b64") and ops and sreg(ops[0]) is not None:
        saved[sreg(ops[0])] = cur
        new = _mk_sym(inst.idx, cur, None) if m.startswith("s_and_saveexec") else new
    elif m.startswith("v_cmpx"):
        new = _mk_sym(inst.idx, cur, None)
    elif m in ("s_xor_b64",) and len(ops) == 3:
        other = [sreg(o) for o in ops[1:] if not (o.kind == "reg" and o.reg.file == "exec")]
        if len(other) == 1 and other[0] in saved and _is_subset(cur, saved[other[0]]):
            new = _mk_sym(inst.idx, saved[other[0]], cur)        # P \ cur : disjoint from cur
    elif m in ("s_andn2_b64",) and len(ops) == 3 and ops[2].kind == "reg" and ops[2].reg.file == "exec":
        b = sreg(ops[1])
        if b in saved and _is_subset(cur, saved[b]):
            new = _mk_sym(inst.idx, saved[b], cur)
    elif m == "s_mov_b64" and len(ops) == 2 and sreg(ops[1]) in saved:
        new = saved[sreg(ops[1])]
    elif m == "s_mov_b64" and len(ops) == 2 and ops[1].kind == "imm" and ops[1].value in (-1, 0xFFFFFFFFFFFFFFFF):
        new = ("E0",)
    st.esym = new
    st.saved = tuple(sorted(saved.items(), key=repr))


def _is_subset(a, b) -> bool:
    x = a
    for _ in range(8):
        if x == b:
            return True
        if isinstance(x, tuple) and len(x) == 3 and isinstance(x[1], tuple):
            x = x[1]
        else:
            return False
    return False


def _classify_cached(inst: Inst):
    c = getattr(inst, "_wc_class", None)
    if c is None:
        c = classify(inst)
        inst._wc_class = c
    return c


def classify(inst: Inst):
    """-> (kind, written units) ; kind in vm_load, vm_store, ds_read, ds_write, smem, flat, msg, wait, None."""
    m = inst.mnem
    if m == "s_waitcnt":
        return "wait", ()
    units = tuple(u for r, ro in inst.writes if r.file in ("v", "a", "s", "vcc", "m0") for u in r.units())
    if I.is_flat_any(m) and m.startswith("flat_"):
        return "flat", units
    if I.is_vmem(m):
        if I.is_cache_ctl(m):
            return "vm_store", ()
        if "lds" in inst.mods:
            return "vm_lds", ()
        return ("vm_load" if units else "vm_store"), units
    if I.is_ds(m):
        if m.startswith(("ds_nop",)):
            return None, ()
        return ("ds_read" if units else "ds_write"), units
    if I.is_smem(m):
        if m.startswith(("s_dcache", "s_store", "s_buffer_store")) and not units:
            return "smem_store", ()
        return "smem", units
    if m in ("s_sendmsg", "s_sendmsghalt"):
        return "msg", ()
    return None, units


def _cmp_key(inst: Inst):
    m = inst.mnem
    if m.startswith(("s_cmp_", "s_cmpk_", "s_bitcmp")):
        return (m, tuple(o.text.strip() for o in inst.ops))
    return None


def _touches_state(st: St, inst: Inst, kind) -> bool:
    if kind is not None:
        return True
    wr = _wr_units(inst)
    if not wr and not inst.mnem.startswith("s_mov_b64"):
        return False
    if any(f in ("scc", "exec") for f, _ in wr):
        return True
    if inst.mnem == "s_mov_b64":
        return True
    if st.preds and any(_key_units(key) & wr for key, _ in st.preds):
        return True
    if st.scc is not None and _key_units(st.scc) & wr:
        return True
    if st.saved and any(f == "s" for f, _ in wr):
        return True
    return False


def transfer(st: St, inst: Inst, full_exec: bool) -> St:
    kind, units = _classify_cached(inst)
    if not _touches_state(st, inst, kind):
        return st
    st = st.copy()
    # predicate / SCC bookkeeping
    if any(r.file == "scc" for r, _ in inst.writes):
        st.scc = _cmp_key(inst)
    wr = _wr_units(inst)
    if wr and st.preds:
        keep = [(key, val) for key, val in st.preds if not (_key_units(key) & wr)]
        if len(keep) != len(st.preds):
            st.preds = frozenset(keep)
    if st.scc is not None and (_key_units(st.scc) & wr) and not _cmp_key(inst):
        st.scc = None
    update_exec(st, inst)
    if kind is None:
        return st
    inc = 1
    kf_inc = 1 if full_exec else 0
    es = st.esym
    if kind == "wait":
        w = parse_waitcnt(inst.ops[0].text if inst.ops else "")
        if "vm" in w:
            n = w["vm"]
            st.vm = {u: v for u, v in st.vm.items() if v[0] < n}
        if "lgkm" in w:
            n = w["lgkm"]
            st.ds = {u: v for u, v in st.ds.items() if v[0] < n}
            if n == 0:
                st.ooo = {}
        return st
    if kind in ("vm_load", "vm_store", "vm_lds", "flat"):
        st.vm = {u: (min(k + inc, VM_CAP), min(kf + kf_inc, VM_CAP), e) for u, (k, kf, e) in st.vm.items()}
        st.vm = {u: v for u, v in st.vm.items() if v[0] < VM_CAP}
        for u in units:
            st.vm[u] = (0, 0, es)
        if kind in ("vm_store",) or I.is_atomic(inst.mnem):
            st.vm[VMST] = (0, 0, es)
        if kind == "vm_lds":
            st.vm[LDSDMA] = (0, 0, es)
        if kind == "flat":
            for u in units:
                st.ooo[u] = "flat"
    elif kind in ("ds_read", "ds_write"):
        st.ds = {u: (min(k + inc, DS_CAP), min(kf + kf_inc, DS_CAP), e) for u, (k, kf, e) in st.ds.items()}
        st.ds = {u: v for u, v in st.ds.items() if v[0] < DS_CAP}
        for u in units:
            st.ds[u] = (0, 0, es)
        if kind == "ds_write" or not units or "write" in inst.mnem or "atomic" in inst.mnem or "_add_" in inst.mnem:
            st.ds[LDSW] = (0, 0, es)
    elif kind == "smem":
        for u in units:
            st.ooo[u] = "smem"
    return st


@lru_cache(maxsize=65536)
def _units_of_text(t: str) -> tuple:
    from .parse import parse_reg
    r = parse_reg(t)
    return tuple(r.units()) if r is not None else ()


@lru_cache(maxsize=65536)
def _key_units(key) -> frozenset:
    return frozenset(u for t in key[1] for u in _units_of_text(t))


def _wr_units(inst: Inst) -> frozenset:
    w = getattr(inst, "_wr_units", None)
    if w is None:
        w = frozenset(u for r, _ in inst.writes for u in r.units())
        inst._wr_units = w
    return w


def solve(k: Kernel, assume_skipped: bool = False) -> tuple[list[list[St] | None], list[str]]:
    """Disjunctive (per predicate set) states before every instruction (None = unreachable).
    assume_skipped: also apply a conditionally-skipped s_waitcnt block on its skip path (see skipped_waits)."""
    n = len(k.insts)
    before: list[list[St] | None] = [None] * n
    ex = exec_state(k)
    if not k.blocks:
        return before, ex
    skip_waits = skipped_waits(k) if assume_skipped else {}
    IN: dict[int, list[St]] = {0: [St()]}
    work = [0]
    guard = 0
    while work and guard < 200000:
        guard += 1
        b = work.pop(0)
        blk = k.blocks[b]
        outs: dict[int, list[St]] = {}
        for st in IN[b]:
            for i in range(blk.start, blk.end):
                if before[i] is None:
                    before[i] = [st]
                elif st not in before[i]:
                    before[i] = merge_disj(before[i] + [st])
                st = transfer(st, k.insts[i], ex[i] == "full")
                if i in skip_waits:
                    st = transfer(st, k.insts[skip_waits[i]], ex[i] == "full")
            last = k.insts[blk.end - 1] if blk.end > blk.start else None
            succs = list(blk.succs)
            if last is not None and last.mnem in ("s_cbranch_scc0", "s_cbranch_scc1") and st.scc is not None:
                taken_val = last.mnem == "s_cbranch_scc1"
                tgt = k.labels.get(last.target)
                tb = k.block_of[tgt] if tgt is not None and tgt < n else None
                fb = k.block_of[blk.end] if blk.end < n else None
                known = dict(st.preds).get(st.scc)
                for sb in succs:
                    is_taken = sb == tb
                    val = taken_val if is_taken else (not taken_val)
                    if tb == fb:
                        val = None
                    if known is not None and val is not None and known != val:
                        continue           # infeasible edge on this path class
                    s2 = st.copy()
                    if val is not None and known is None:
                        s2.preds = s2.preds | {(st.scc, val)}
                    outs.setdefault(sb, []).append(s2)
            else:
                for sb in succs:
                    outs.setdefault(sb, []).append(st)
        for sb, lst in outs.items():
            old = IN.get(sb)
            new = merge_disj((old or []) + lst)
            if old is None or {x.key() for x in new} != {x.key() for x in old}:
                IN[sb] = new
                if sb not in work:
                    work.append(sb)
    return before, ex


def skipped_waits(k: Kernel) -> dict[int, int]:
    """Software wait-skip idiom: `s_cbranch_X L_wait ; ... ; s_branch L_done ; L_wait: s_waitcnt ... ; L_done:`.
    Returns {index of the s_branch on the skip path: index of the skipped s_waitcnt}."""
    out = {}
    for b in k.blocks:
        insts = k.block_insts(b)
        if len(insts) == 1 and insts[0].mnem == "s_waitcnt" and b.label and len(b.succs) == 1:
            done = b.succs[0]
            for p in b.preds:
                pb = k.blocks[p]
                last = k.insts[pb.end - 1]
                if not last.is_cond_branch:
                    continue
                # the fall-through path of the conditional branch reaches `done` with an s_branch
                for q in pb.succs:
                    if q == b.id:
                        continue
                    qb = k.blocks[q]
                    ql = k.insts[qb.end - 1]
                    if ql.mnem == "s_branch" and qb.succs == [done] and qb.end - qb.start <= 16:
                        out[ql.idx] = insts[0].idx
    return out


def _joined(ds: list) -> St:
    acc = ds[0]
    for d in ds[1:]:
        acc = acc.join(d)
    return acc


def _pending_any(ds: list, u):
    for d in ds:
        c, kv = d.pending(u)
        if c is not None:
            return c, kv
    return None, None


def _unit_name(u):
    f, i = u
    return {"ldsw": "LDS write", "ldsdma": "LDS (via buffer_load ... lds)", "vmst": "store"}.get(f, f"{f}{i}")


def _producer(k: Kernel, idx: int, u) -> Inst | None:
    """Most recent memory instruction before idx (linear scan) that writes unit u (for messages only)."""
    for j in range(idx - 1, max(-1, idx - 4000), -1):
        a = k.insts[j]
        if any(u in set(r.units()) for r, _ in a.writes) and classify(a)[0] not in (None, "wait"):
            return a
    return None


def check(af, k: Kernel, launch: dict | None = None) -> list[Finding]:
    out: list[Finding] = []
    before_d, ex = solve(k)
    before = [None if d is None else _joined(d) for d in before_d]
    opt = None
    seen = set()
    for inst in k.insts:
        if before_d[inst.idx] is None:
            continue
        st = before[inst.idx]
        kind, _ = classify(inst)
        cur_es = [d.esym for d in before_d[inst.idx]]
        # ---- reads of pending results
        for r, role in inst.reads:
            if r.file not in ("v", "a", "s", "vcc", "m0"):
                continue
            for u in r.units():
                cnt, kv = _pending_any(before_d[inst.idx], u)
                if cnt is None:
                    continue
                key = ("raw", inst.idx, str(r))
                if key in seen:
                    break
                seen.add(key)
                p = _producer(k, inst.idx, u)
                need = {"vm": "vmcnt", "ds": "lgkmcnt", "smem": "lgkmcnt(0)", "flat": "vmcnt+lgkmcnt(0)"}.get(cnt, "")
                hint = f"s_waitcnt {need}" + (f"({kv[0]})" if kv is not None else "") + " before this instruction" \
                    + (f" ({inst.src_loc})" if inst.src_loc else "")
                if opt is None:
                    opt = solve(k, assume_skipped=True)[0]
                skipped_only = opt[inst.idx] is not None and _pending_any(opt[inst.idx], u)[0] is None
                if skipped_only:
                    out.append(mk("WC-SKIPPED-WAIT", k, inst, f"{_unit_name(u)} ({r}) is safe only if a conditionally "
                                  f"skipped s_waitcnt (software wait-skip) was really unnecessary on that path"
                                  + (f" (producer line {p.line})" if p else ""),
                                  "document/verify the invariant that makes the skip safe (e.g. a vmcnt(0) earlier on "
                                  "every path that takes the skip)", counter=cnt))
                    break
                out.append(mk("WC-RAW", k, inst, f"{_unit_name(u)} ({r}) is read while the {cnt} op that writes it "
                              f"may still be in flight" + (f" (line {p.line}: `{p.text.strip()[:60]}`)" if p else "")
                              + (f"; {kv[0]} newer {cnt} op(s) issued since" if kv is not None else ""), hint,
                              counter=cnt, k=kv[0] if kv else None))
                break
        # LDS reads after LDS DMA in flight
        if I.is_ds(inst.mnem) and LDSDMA in st.vm and kind == "ds_read":
            out.append(mk("WC-RAW", k, inst, "DS read while a buffer/global load ... lds into LDS may be in flight",
                          "s_waitcnt vmcnt(0) (and s_barrier if other waves wrote it)", severity="warn"))
        # ---- overwrites of pending load destinations
        for r, role in inst.writes:
            if r.file not in ("v", "a", "s", "vcc", "m0"):
                continue
            for u in r.units():
                cnt, kv = None, None
                for d in before_d[inst.idx]:
                    c2, kv2 = d.pending(u)
                    if c2 is None:
                        continue
                    if kv2 is not None and esym_disjoint(d.esym, kv2[2]):
                        continue           # written lanes are disjoint from the in-flight load's lanes
                    cnt, kv = c2, kv2
                    break
                if cnt is None:
                    continue
                # same in-order counter: the later write lands later -> no WAW hazard
                if (cnt == "vm" and kind in ("vm_load", "vm_store", "flat")) or (cnt == "ds" and kind == "ds_read"):
                    continue
                key = ("waw", inst.idx, str(r))
                if key in seen:
                    break
                seen.add(key)
                out.append(mk("WC-WAW", k, inst, f"{_unit_name(u)} ({r}) is overwritten while a {cnt} op that writes "
                              f"it may still be in flight (the late result can clobber the new value)",
                              "wait for the load first, or load into another register"))
                break
        # ---- SMEM partial waits / barrier
        if kind == "wait":
            w = parse_waitcnt(inst.ops[0].text if inst.ops else "")
            if "lgkm" in w and w["lgkm"] > 0 and any(v == "smem" for v in st.ooo.values()):
                # only a problem if an SMEM result is consumed before a later lgkmcnt(0)
                nxt = before[inst.idx + 1] if inst.idx + 1 < len(k.insts) else None
                out.append(mk("WC-SMEM-PARTIAL", k, inst, f"lgkmcnt({w['lgkm']}) with an SMEM load in flight: SMEM "
                              f"returns out of order, so no SMEM result is guaranteed by this wait",
                              "use lgkmcnt(0) to consume SMEM results"))
        if inst.mnem == "s_barrier" and LDSW in st.ds:
            out.append(mk("WC-BARRIER-LDS", k, inst, "s_barrier while an LDS write may still be in flight: other "
                          "waves can read stale LDS after the barrier", "s_waitcnt lgkmcnt(0) before s_barrier"))
    # ---- EXEC=0 counting reliance (#16) + loose / redundant waits
    out += _wait_quality(k, before, ex)
    return out


def _wait_quality(k: Kernel, before, ex) -> list[Finding]:
    """For each s_waitcnt: is it a no-op, could N be larger without a race, and does it rely on loads issued under
    a restricted EXEC (pitfall #16)."""
    out = []
    loops = _loop_insts(k)
    for inst in k.insts:
        if inst.mnem != "s_waitcnt" or before[inst.idx] is None:
            continue
        st = before[inst.idx]
        w = parse_waitcnt(inst.ops[0].text if inst.ops else "")
        for cnt, n in w.items():
            if cnt == "exp":
                continue
            pend = st.vm if cnt == "vm" else st.ds
            has_ooo = cnt == "lgkm" and bool(st.ooo)
            if not pend and not has_ooo:
                out.append(mk("WC-REDUNDANT", k, inst, f"{cnt}cnt({n}) waits for nothing (no {cnt} op in flight on "
                              f"any path)"))
                continue
            # retired by this wait
            retired = {u: v for u, v in pend.items() if v[0] >= n}
            if cnt == "lgkm" and n == 0 and has_ooo:
                retired.update({u: (0, 0, None) for u in st.ooo})
            if not retired:
                out.append(mk("WC-REDUNDANT", k, inst, f"{cnt}cnt({n}) retires nothing ({len(pend)} unit(s) in flight, "
                              f"all newer than the wait allows)"))
                continue
            cap = 63 if cnt == "vm" else 15
            loosest = _loosest(k, inst, cnt, n, cap, before, ex)
            if loosest is not None and loosest > n:
                in_loop = inst.idx in loops
                out.append(mk("WC-LOOSE", k, inst, (f"{cnt}cnt({n}) is not needed: a later s_waitcnt covers every use"
                                                    if loosest > cap else f"{cnt}cnt({n}) could be {cnt}cnt({loosest})")
                              + (" inside a loop" if in_loop else ""),
                              "relax the wait to overlap more memory latency (pitfalls #8/#26)",
                              severity="warn" if in_loop else "info", loosest=loosest))
            # #16: does a needed retired unit rely on events issued under a restricted EXEC?
            if cnt == "vm" and n > 0:
                need_units = _needed_units(k, inst, set(retired), "vm")
                rel = [u for u in need_units if retired.get(u, (0, 0, None))[1] < n <= retired.get(u, (0, 0, None))[0]]
                if rel:
                    rel = sorted(rel, key=lambda u: (str(u[0]), u[1] if isinstance(u[1], int) else -1))  # stable text
                    out.append(mk("WC-EXEC0-COUNT", k, inst, f"vmcnt({n}) guarantees {', '.join(_unit_name(u) for u in rel[:3])}"
                                  f" only by counting loads issued while EXEC was restricted (they still count on "
                                  f"gfx942: ISA §4.3, GPU E7b)"))
    return out


def _loop_insts(k: Kernel) -> set[int]:
    s = set()
    for b in k.blocks:
        for t in b.succs:
            if t <= b.id:
                s.update(range(k.blocks[t].start, b.end))
    return s


def _needed_units(k: Kernel, w: Inst, units: set, cnt: str) -> set:
    """Units from `units` that are read/overwritten after w before being retired again by a later wait (approximate:
    forward search until the next s_waitcnt on that counter or the end of each path, max 4000 insts)."""
    needed = set()
    if not units or not k.blocks:
        return needed
    seen = set()
    stack = [w.idx + 1]
    steps = 0
    while stack and steps < 20000:
        i = stack.pop()
        steps += 1
        if i >= len(k.insts) or i in seen:
            continue
        seen.add(i)
        inst = k.insts[i]
        for r, _ in inst.reads + inst.writes:
            for u in r.units():
                if u in units:
                    needed.add(u)
        if inst.mnem == "s_waitcnt" and ({"vm": "vm", "ds": "lgkm"}.get(cnt, cnt) in parse_waitcnt(
                inst.ops[0].text if inst.ops else "")):
            continue
        b = k.blocks[k.block_of[i]]
        if i + 1 < b.end:
            stack.append(i + 1)
        else:
            for s in b.succs:
                stack.append(k.blocks[s].start)
    return needed


def _loosest(k: Kernel, w: Inst, cnt: str, n: int, cap: int, before, ex) -> int | None:
    """Largest N' >= n such that replacing this wait's counter value by N' creates no WC-RAW/WC-WAW (what-if forward
    analysis on the units the original wait retired). cap+1 means the counter wait could be dropped."""
    st = before[w.idx]
    pend = st.vm if cnt == "vm" else st.ds
    best = n
    for cand in list(range(n + 1, min(cap, n + 8) + 1)) + [cap + 1]:
        extra = {u: v for u, v in pend.items() if n <= v[0] < cand}
        if cnt == "lgkm" and n == 0 and st.ooo and cand > 0:
            return best if best > n else None     # loosening would un-retire SMEM results: keep 0
        if not extra:
            best = cand
            continue
        if _whatif_race(k, w, cnt, extra, ex):
            break
        best = cand
    return best if best > n else None


def _whatif_race(k: Kernel, w: Inst, cnt: str, extra: dict, ex) -> bool:
    """Forward-propagate only `extra` units (pending on counter cnt) from after w; True if any is touched while
    still pending. Joins/loops by worklist with min-k states."""
    if not k.blocks:
        return False
    start = w.idx + 1
    if start >= len(k.insts):
        return False
    bi = k.block_of[start]
    states = {start: dict(extra)}
    work = [start]
    visits = {}
    while work:
        i = work.pop()
        st = states[i]
        visits[i] = visits.get(i, 0) + 1
        if visits[i] > 50:
            continue
        b = k.blocks[k.block_of[i]]
        j = i
        while j < b.end and st:
            inst = k.insts[j]
            kind, units = classify(inst)
            if (inst.mnem == "s_barrier" and LDSW in st) or (kind == "ds_read" and LDSDMA in st) or (
                    VMST in st and is_ordering_point(inst)):
                return True     # barrier publishes LDS writes / DS reads consume LDS-DMA data / store ordering
            for r, _ in inst.reads + inst.writes:
                for u in r.units():
                    if u in st:
                        if (cnt == "vm" and kind in ("vm_load", "vm_store", "flat") and any(
                                u in set(rr.units()) for rr, _ in inst.writes)):
                            continue
                        return True
            if kind == "wait":
                wv = parse_waitcnt(inst.ops[0].text if inst.ops else "")
                key = "vm" if cnt == "vm" else "lgkm"
                if key in wv:
                    st = {u: v for u, v in st.items() if v[0] < wv[key]}
            elif (cnt == "vm" and kind in ("vm_load", "vm_store", "vm_lds", "flat")) or (
                    cnt == "ds" and kind in ("ds_read", "ds_write")):
                st = {u: (v[0] + 1,) + tuple(v[1:]) for u, v in st.items() if v[0] + 1 < (VM_CAP if cnt == "vm" else DS_CAP)}
            for r, _ in inst.writes:   # overwritten by a non-racing write: no longer the load's value
                for u in r.units():
                    st.pop(u, None)
            j += 1
        if not st or j < b.end:
            continue
        for s in b.succs:
            sj = k.blocks[s].start
            old = states.get(sj)
            if old is None:
                new = dict(st)
            else:
                new = dict(old)
                for u, v in st.items():
                    new[u] = (min(new[u][0], v[0]),) + tuple(v[1:]) if u in new else v
            if old is None or new != old:
                states[sj] = new
                work.append(sj)
    return False
