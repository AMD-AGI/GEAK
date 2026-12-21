# superasm_check — compiler-style static checks for superasm (ROCm Super Assembler) / gfx942 assembly
"""Standard-library reader for the YAML subset of AMDGPU code-object metadata (``.amdgpu_metadata`` blocks and the
``llvm-readelf --notes`` dump): block mappings, block sequences (``- key: value`` items), flow sequences of scalars
(``[ 256, 1, 1 ]``) and plain / quoted scalars resolved like PyYAML's ``safe_load`` (YAML 1.1: ``yes``/``on``/``y``
are not booleans there, but ``yes``/``no``/``on``/``off``/``true``/``false`` are; ``~``/``null`` are None).
Anything outside the subset raises ``ValueError``; callers treat metadata as optional.
"""
from __future__ import annotations

import re

_BOOL = {"yes": True, "true": True, "on": True, "no": False, "false": False, "off": False}
# PyYAML's YAML 1.1 resolver patterns (sexagesimal forms omitted)
_INT = re.compile(r"^(?:[-+]?0b[0-1_]+|[-+]?0[0-7_]+|[-+]?(?:0|[1-9][0-9_]*)|[-+]?0x[0-9a-fA-F_]+)$")
_FLOAT = re.compile(r"^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?|\.[0-9][0-9_]*(?:[eE][-+][0-9]+)?)$")


def scalar(tok: str):
    t = tok.strip()
    if len(t) >= 2 and t[0] == t[-1] == "'":
        return t[1:-1].replace("''", "'")
    if len(t) >= 2 and t[0] == t[-1] == '"':
        return bytes(t[1:-1], "utf-8").decode("unicode_escape")
    if t in ("", "~", "null", "Null", "NULL"):
        return None
    if t.lower() in _BOOL and t in (t.lower(), t.capitalize(), t.upper()):
        return _BOOL[t.lower()]
    if _INT.match(t):
        s = t.replace("_", "")
        sign = -1 if s.startswith("-") else 1
        s = s.lstrip("+-")
        if s.startswith("0b"):
            return sign * int(s[2:], 2)
        if s.startswith("0x"):
            return sign * int(s[2:], 16)
        if len(s) > 1 and s.startswith("0"):
            return sign * int(s, 8)
        return sign * int(s)
    if _FLOAT.match(t):
        return float(t.replace("_", ""))
    if t in (".inf", ".Inf", ".INF", "+.inf"):
        return float("inf")
    if t in ("-.inf", "-.Inf", "-.INF"):
        return float("-inf")
    if t in (".nan", ".NaN", ".NAN"):
        return float("nan")
    return t


def _value(tok: str):
    t = tok.strip()
    if t.startswith("[") and t.endswith("]"):
        inner = t[1:-1].strip()
        return [scalar(x) for x in _split_flow(inner)] if inner else []
    if t.startswith(("{", "&", "*", "!", "|", ">")):
        raise ValueError(f"unsupported YAML construct: {t[:30]}")
    return scalar(t)


def _split_flow(s: str) -> list[str]:
    out, cur, q = [], "", None
    for c in s:
        if q:
            cur += c
            if c == q:
                q = None
        elif c in "'\"":
            q = c
            cur += c
        elif c == ",":
            out.append(cur)
            cur = ""
        elif c in "[]{}":
            raise ValueError("nested flow collections are not supported")
        else:
            cur += c
    out.append(cur)
    return [x for x in (y.strip() for y in out)]


def _strip_comment(line: str) -> str:
    q = None
    for i, c in enumerate(line):
        if q:
            if c == q:
                q = None
        elif c in "'\"":
            q = c
        elif c == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i].rstrip()
    return line.rstrip()


def _split_key(s: str) -> tuple[str, str] | None:
    """'key: rest' -> (key, rest); None when s is not a mapping entry."""
    q = None
    for i, c in enumerate(s):
        if q:
            if c == q:
                q = None
            continue
        if c in "'\"" and i == 0:
            q = c
            continue
        if c == ":" and (i + 1 == len(s) or s[i + 1] in " \t"):
            k = s[:i].strip()
            return (scalar(k) if k[:1] in "'\"" else k), s[i + 1:].strip()
    return None


def safe_load(text: str):
    lines = []
    for raw in text.replace("\t", " ").splitlines():
        l = _strip_comment(raw)
        if not l.strip() or l.strip() in ("---", "..."):
            continue
        lines.append((len(l) - len(l.lstrip(" ")), l.strip()))
    if not lines:
        return None
    pos = [0]

    def parse_block(indent: int):
        ind, content = lines[pos[0]]
        if content.startswith("- ") or content == "-":
            return parse_seq(ind)
        return parse_map(ind)

    def parse_map(indent: int, first: tuple[str, str] | None = None) -> dict:
        out: dict = {}
        if first is not None:
            k, rest = first
            out[k] = rest_value(rest, indent)
        while pos[0] < len(lines):
            ind, content = lines[pos[0]]
            if ind < indent or (ind == indent and content.startswith("- ")):
                break
            if ind > indent:
                raise ValueError(f"bad indentation: {content[:40]}")
            kv = _split_key(content)
            if kv is None:
                raise ValueError(f"expected 'key: value': {content[:40]}")
            pos[0] += 1
            out[kv[0]] = rest_value(kv[1], indent)
        return out

    def rest_value(rest: str, indent: int):
        if rest:
            return _value(rest)
        if pos[0] < len(lines):
            ind, content = lines[pos[0]]
            if ind > indent or (ind == indent and content.startswith("- ")):
                return parse_block(ind)
        return None

    def parse_seq(indent: int) -> list:
        out = []
        while pos[0] < len(lines):
            ind, content = lines[pos[0]]
            if ind != indent or not (content.startswith("- ") or content == "-"):
                if ind > indent:
                    raise ValueError(f"bad indentation: {content[:40]}")
                break
            item = content[1:].strip()
            pos[0] += 1
            if not item:
                out.append(rest_value("", indent))
                continue
            kv = _split_key(item)
            if kv is None:
                out.append(_value(item))
                continue
            # "- key: value" opens a mapping whose further keys sit at the item's content column
            col = indent + (len(content) - len(content[1:].lstrip(" ")))
            out.append(parse_map(col, kv))
        return out

    v = parse_block(lines[0][0])
    if pos[0] != len(lines):
        raise ValueError(f"trailing content: {lines[pos[0]][1][:40]}")
    return v
