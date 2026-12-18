"""Hot-window extraction + splice-back.

Keep the model editing a SMALL contiguous slice of a large ``.s`` -- never the whole
file. A window is selected by kernel + instruction-text anchors (``begin``/``end``),
or the whole kernel body. ``splice`` reinserts the (edited) window into the exact
surrounding context, so the result is a full, reassemblable ``.s``. Pairs with
patchloop/rebuildloop (which then run G0/G3/G4 on the full .s) and with llm_assist
(whose prompt then carries only the window).

This is the scalability lever for large asm: the LLM's input/output stays O(window),
independent of the kernel's total size; correctness is still enforced by the gates.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_KD_SECTION = re.compile(r"^\s*\.section\s+\.rodata")


@dataclass
class Window:
    kernel: str | None
    pre: list[str]
    body: list[str]
    post: list[str]
    begin: str | None = None
    end: str | None = None

    @property
    def total(self) -> int:
        return len(self.pre) + len(self.body) + len(self.post)

    def info(self) -> dict:
        return {"kernel": self.kernel, "body_lines": len(self.body),
                "total_lines": self.total, "begin": self.begin, "end": self.end}


def _kernel_span(lines: list[str], kernel: str) -> tuple[int, int]:
    """[start, end) line range of ``kernel``'s .text body (label .. KD .section)."""
    label = kernel + ":"

    def bare(line: str) -> str:
        # Compiler-emitted assembly annotates labels ("k: ; @k"); disassembly
        # recovered by co2s does not.
        return line.split(";", 1)[0].split("//", 1)[0].strip()

    start = next((i + 1 for i, l in enumerate(lines) if bare(l) == label), None)
    if start is None:
        raise ValueError(f"kernel label {kernel!r} not found")
    end = len(lines)
    size_directive = re.compile(r"^\s*\.size\s+" + re.escape(kernel) + r"\s*,")
    for j in range(start, len(lines)):
        # Multi-kernel compiler assembly continues with the next function, so
        # the body also ends at the function-end label / .size directive.
        if (_KD_SECTION.match(lines[j]) or lines[j].startswith(".Lfunc_end")
                or size_directive.match(lines[j])):
            end = j
            break
    return start, end


def extract(s_text: str, *, kernel: str | None = None,
            begin: str | None = None, end: str | None = None) -> Window:
    """Extract a window. Scope to ``kernel`` body if given; within that, take the
    inclusive instruction range [first line containing ``begin`` .. first line
    containing ``end``]. With no anchors, the window is the whole kernel body."""
    lines = s_text.split("\n")
    lo, hi = _kernel_span(lines, kernel) if kernel else (0, len(lines))
    if begin is None and end is None:
        return Window(kernel, lines[:lo], lines[lo:hi], lines[hi:])
    i0 = next((i for i in range(lo, hi) if begin and begin in lines[i]), None)
    if i0 is None:
        raise ValueError(f"begin anchor not found in scope: {begin!r}")
    i1 = next((i for i in range(i0, hi) if end and end in lines[i]), None)
    if i1 is None:
        raise ValueError(f"end anchor not found after begin: {end!r}")
    return Window(kernel, lines[:i0], lines[i0:i1 + 1], lines[i1 + 1:], begin, end)


def splice(w: Window, new_body) -> str:
    """Reinsert ``new_body`` (str or list of lines) into the window's context,
    returning the full .s. Round-trip: ``splice(extract(s,...), w.body) == s``."""
    if isinstance(new_body, str):
        new_body = new_body.split("\n")
    return "\n".join(list(w.pre) + list(new_body) + list(w.post))


def make_window_transform(editor, *, kernel: str | None = None,
                          begin: str | None = None, end: str | None = None,
                          log=None):
    """Build a patchloop/rebuildloop ``transform_fn`` that extracts a window, calls
    ``editor(window_text) -> new_window_text`` (the model only ever sees the window),
    and splices the result back into the full .s."""
    say = log or (lambda m: None)

    def _tf(s_text: str) -> str:
        w = extract(s_text, kernel=kernel, begin=begin, end=end)
        say(f"hotwindow: window = {len(w.body)} / {w.total} lines"
            + (f" (kernel {kernel})" if kernel else ""))
        out = editor("\n".join(w.body))
        if out is None:
            return s_text
        return splice(w, out)

    return _tf
