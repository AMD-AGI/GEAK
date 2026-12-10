"""Serve-flag list operations (``--flag value``, ``--flag=value`` and boolean ``--flag`` / ``--no-flag``).

A token after a flag is its value when it does not start with ``-`` (so a negative number is not a value; serve
flags take none). ``--no-X`` and ``--X`` are one switch: setting either removes the other.
"""

from __future__ import annotations


def _name(tok):
    return tok.split("=", 1)[0]


def _base(name):
    return "--" + name[5:] if name.startswith("--no-") else name


def _same_switch(a, b):
    return _base(a) == _base(b)


def split(flags):
    """``[(name, value-or-None, tokens)]`` of a serve-flag token list."""
    out, i = [], 0
    flags = [str(t) for t in flags]
    while i < len(flags):
        tok = flags[i]
        if tok.startswith("-") and "=" in tok:
            name, val = tok.split("=", 1)
            out.append((name, val, [tok]))
            i += 1
        elif tok.startswith("-") and i + 1 < len(flags) and not flags[i + 1].startswith("-"):
            out.append((tok, flags[i + 1], [tok, flags[i + 1]]))
            i += 2
        else:
            out.append((tok if tok.startswith("-") else tok, None, [tok]))
            i += 1
    return out


def get(flags, name):
    """The value of ``name`` (``True`` for a boolean flag that is present, None when absent)."""
    for n, v, _ in split(flags):
        if n == name:
            return True if v is None else v
    return None


def drop(flags, name):
    """``flags`` without ``name`` (and its value)."""
    return [t for n, _, toks in split(flags) if n != name for t in toks]


def set_flag(flags, name, value=None):
    """``flags`` with ``name`` set to ``value`` (None = boolean switch). Replaces it in place when present (and
    removes the opposite ``--no-`` form), else appends."""
    out, placed = [], False
    new = [name] if value is None else [name, str(value)]
    for n, _, toks in split(flags):
        if n == name or (n.startswith("-") and _same_switch(n, name) and n != name):
            if not placed:
                out += new
                placed = True
            continue
        out += toks
    if not placed:
        out += new
    return out


def parse_flag_spec(spec):
    """``"--flag"`` / ``"--flag=value"`` / ``"--flag value"`` -> ``(name, value-or-None)``."""
    spec = spec.strip()
    if "=" in spec:
        n, v = spec.split("=", 1)
        return n.strip(), v.strip()
    parts = spec.split(None, 1)
    return parts[0], (parts[1].strip() if len(parts) > 1 else None)


def apply_ops(flags, drops=(), sets=()):
    """Apply drop names then ``(name, value)`` sets, in order."""
    out = list(flags)
    for d in drops:
        out = drop(out, d)
    for n, v in sets:
        out = set_flag(out, n, v)
    return out
