"""The failure signature table (``signatures.json``) and the classifier.

``classify(text)`` returns every matching signature in priority order (lowest ``priority`` first); the first is
the primary one, whose action the repair planner runs. ``excerpt`` cuts the lines around a match, which is what
the report, ``patches.json`` and the agent prompt carry as evidence.
"""

from __future__ import annotations

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TABLE = os.path.join(HERE, "signatures.json")
OWNERS = ("config", "harness", "environment")
ACTIONS = ("raise_synth_ref_timeout", "infer_prefix", "determinism_ladder", "reduce_memory", "retry",
           "code_repair", "give_up")


class Signature:
    def __init__(self, rec):
        self.rec = dict(rec)
        self.id = rec["id"]
        self.owner = rec.get("owner", "harness")
        self.priority = int(rec.get("priority", 1000))
        self.action = dict(rec.get("action") or {"type": "code_repair"})
        self.max_attempts = int(rec.get("max_attempts", 1))
        self.escalate = rec.get("escalate", "give_up")
        self.description = rec.get("description", "")
        self.patterns = [re.compile(p, re.M) for p in rec.get("evidence") or []]

    def search(self, text):
        """The first match of any evidence pattern (earliest position), or None."""
        best = None
        for p in self.patterns:
            m = p.search(text)
            if m and (best is None or m.start() < best.start()):
                best = m
        return best

    def as_dict(self):
        return {"id": self.id, "owner": self.owner, "action": self.action.get("type"),
                "max_attempts": self.max_attempts, "escalate": self.escalate}


class Table:
    def __init__(self, path=DEFAULT_TABLE):
        self.path = os.path.abspath(path)
        with open(self.path) as fh:
            data = json.load(fh)
        self.data = data
        self.signatures = sorted((Signature(r) for r in data.get("signatures") or []), key=lambda s: s.priority)
        self.fallback = Signature(dict(data.get("fallback") or {"id": "unclassified", "owner": "harness"},
                                       evidence=[]))
        self.check()

    def check(self):
        ids = [s.id for s in self.signatures] + [self.fallback.id]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{self.path}: duplicate signature ids {ids}")
        for s in self.signatures + [self.fallback]:
            if s.owner not in OWNERS:
                raise ValueError(f"{self.path}: signature {s.id}: owner {s.owner!r} not in {OWNERS}")
            if s.action.get("type") not in ACTIONS:
                raise ValueError(f"{self.path}: signature {s.id}: action {s.action.get('type')!r} not in {ACTIONS}")
            if s.escalate not in ("give_up", "code_repair"):
                raise ValueError(f"{self.path}: signature {s.id}: escalate {s.escalate!r}")
            if s is not self.fallback and not s.patterns:
                raise ValueError(f"{self.path}: signature {s.id} has no evidence regex")

    def get(self, sid):
        for s in self.signatures + [self.fallback]:
            if s.id == sid:
                return s
        raise KeyError(sid)

    def classify(self, text):
        """``[(Signature, match)]`` of every signature whose evidence occurs in ``text``, priority order."""
        out = []
        for s in self.signatures:
            m = s.search(text or "")
            if m:
                out.append((s, m))
        return out

    def primary(self, text):
        """``(Signature, excerpt)``: the first match, or the fallback with the text's last lines."""
        hits = self.classify(text)
        if hits:
            s, m = hits[0]
            return s, excerpt(text, m)
        return self.fallback, tail_lines(text, 30)


def excerpt(text, m, before=4, after=8, limit=3000):
    """The lines around match ``m`` (``before`` lines above, ``after`` below), at most ``limit`` chars."""
    start = text.rfind("\n", 0, m.start())
    for _ in range(before):
        if start <= 0:
            start = 0
            break
        start = text.rfind("\n", 0, start)
    start = max(start, 0)
    end = m.end()
    for _ in range(after + 1):
        nxt = text.find("\n", end + 1)
        if nxt < 0:
            end = len(text)
            break
        end = nxt
    out = text[start:end].strip("\n")
    return out if len(out) <= limit else out[:limit // 2] + "\n[...]\n" + out[-limit // 2:]


def tail_lines(text, n=30, limit=3000):
    out = "\n".join((text or "").rstrip("\n").splitlines()[-n:])
    return out[-limit:]


# ---------------------------------------------------------------------------
# values read from the evidence
# ---------------------------------------------------------------------------

_NOISE_JSON = re.compile(r"^BASELINE_NOISE: (\{.*\})\s*$", re.M)
_NOISE_TEXT = re.compile(r"BASELINE_NOISE max_rel_err (\S+) is not well below tol (\S+?)[:;,\s]")
_NOISE_VERIFY = re.compile(r"native run-to-run noise (\S+) > ")
_NOISE_PREFLIGHT = re.compile(r"^FREEZE_PREFLIGHT: (\{.*\})\s*$", re.M)


def _preflight_noise(m):
    """A failed capture preflight's determinism figure (freeze_preflight.verdict): the same metric as BASELINE_NOISE
    (max_rel_err of two native processes on byte-identical inputs) when such steps exist, else the outputs' max_rel_err
    over steps whose inputs already differed. None for another check (weights / build)."""
    d = json.loads(m.group(1)) or {}
    if d.get("check") != "determinism":
        return None
    for k in ("max_rel_err_identical_inputs", "max_rel_err_differing_inputs"):
        v = d.get(k)
        if isinstance(v, (int, float)) and v > 0:
            return v
    return d.get("max_rel_err_identical_inputs")


def baseline_noise(text):
    """The last BASELINE_NOISE ``max_rel_err`` in ``text`` (float), or None. Reads the harness's
    ``BASELINE_NOISE: {json}`` line, the freeze smoke verdict, the verify error and a failed capture preflight's
    determinism figure (``FREEZE_PREFLIGHT: {json}``, check determinism: the ladder rungs that stop before the smoke
    still record a number); the latest in the text wins."""
    val = None
    pos = -1
    for rx, conv in ((_NOISE_JSON, lambda m: (json.loads(m.group(1)) or {}).get("max_rel_err")),
                     (_NOISE_TEXT, lambda m: float(m.group(1))),
                     (_NOISE_VERIFY, lambda m: float(m.group(1))),
                     (_NOISE_PREFLIGHT, _preflight_noise)):
        for m in rx.finditer(text or ""):
            try:
                v = conv(m)
            except (ValueError, TypeError):
                continue
            if isinstance(v, (int, float)) and m.start() > pos:
                val, pos = float(v), m.start()
    return val


_LIMIT_RES = (re.compile(r"SYNTH_REF_TIMEOUT:.*?\blimit\D{0,4}(\d+(?:\.\d+)?)"),
              re.compile(r"pool synth_ref: .* exceeded (\d+(?:\.\d+)?)s"),
              re.compile(r"SYNTH_REF_TIMEOUT:.*?exceeded (\d+(?:\.\d+)?)\s*s"))
_ELAPSED_RE = re.compile(r"SYNTH_REF_TIMEOUT:.*?\belapsed\D{0,4}(\d+(?:\.\d+)?)")


def synth_ref_limit(text):
    """``(limit_s, elapsed_s)`` the synth_ref timeout message names (None where it says nothing)."""
    limit = elapsed = None
    for rx in _LIMIT_RES:
        ms = list(rx.finditer(text or ""))
        if ms:
            limit = float(ms[-1].group(1))
            break
    ms = list(_ELAPSED_RE.finditer(text or ""))
    if ms:
        elapsed = float(ms[-1].group(1))
    return limit, elapsed
