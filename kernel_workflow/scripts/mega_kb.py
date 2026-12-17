#!/usr/bin/env python3
"""Stored versions for mode=mega, cleaned before they enter the experience store.

mode=mega keeps verified versions of an operator in the lane's experience store (on disk, and in the shared KB Store
when a token is present), one entry per launch count. Before a deliverable is stored, `clean` drops the branches a
knob's default decides (dev arms, dead ends) from its kernel sources, keeping knobs the case's build sets, and keeps
a file only if its preprocessed text is unchanged on the host and device passes; any other file stays as it was.

    mega_kb.py clean --case DIR --gfx G --patch P --out FILE

Prints one JSON line: {written, reason, out, pruned: {file: [lines before, lines after]}}; nothing is written when no
file could be pruned. stdlib only (cpp to verify).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys



# ---- dead-knob pruning: branches decided by a knob's default are dropped, knobs the build sets are kept ----
def defaults(lines, keep):
    d = {}
    for i, l in enumerate(lines):
        m = re.match(r'\s*#\s*ifndef\s+(\w+)\s*$', l)
        if m and i + 1 < len(lines):
            m2 = re.match(r'\s*#\s*define\s+' + m.group(1) + r'\s+(-?\d+)\b', lines[i + 1])
            if m2 and m.group(1) not in keep:
                d[m.group(1)] = int(m2.group(1))
    return d

def evaluate(expr, d):
    e = re.sub(r'//.*|/\*.*?\*/', '', expr).strip()
    e = re.sub(r'defined\s*\(\s*(\w+)\s*\)|defined\s+(\w+)', lambda m: '1' if (m.group(1) or m.group(2)) in d else 'UNK', e)
    def name(m):
        w = m.group(0)
        return str(d[w]) if w in d else ('UNK' if not w.isdigit() else w)
    e = re.sub(r'\b[A-Za-z_]\w*\b', name, e)
    if 'UNK' in e:
        return None
    e = e.replace('&&', ' and ').replace('||', ' or ')
    e = re.sub(r'!(?!=)', ' not ', e)
    try:
        return bool(eval(e, {'__builtins__': {}}))
    except Exception:
        return None

def prune(lines, d):
    out, stack = [], []          # frame: {mode: 'keep'|'resolved', taken: bool, emit: bool, parent_emit}
    emit = lambda: all(f['emit'] for f in stack)
    for l in lines:
        m = re.match(r'\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)', l)
        if not m:
            if emit(): out.append(l)
            continue
        kw, rest = m.group(1), m.group(2)
        if kw in ('if', 'ifdef', 'ifndef'):
            if kw == 'ifdef': v = True if rest.split()[0] in d else None
            elif kw == 'ifndef': v = None   # include guards / default blocks: keep
            else: v = evaluate(rest, d)
            if v is None:
                if emit(): out.append(l)
                stack.append({'mode': 'keep', 'emit': True, 'taken': False})
            else:
                stack.append({'mode': 'resolved', 'emit': v, 'taken': v})
        elif kw == 'elif':
            f = stack[-1]
            if f['mode'] == 'keep':
                if emit_parent(stack): out.append(l)
                continue
            v = evaluate(rest, d)
            if f['taken']: f['emit'] = False
            elif v is None:   # undecidable elif in a resolved chain: turn the rest into an #if chain
                f.update(mode='keep', emit=True); out.append(l.replace('elif', 'if', 1)) if emit_parent(stack) else None
            else: f['emit'] = v; f['taken'] = v
        elif kw == 'else':
            f = stack[-1]
            if f['mode'] == 'keep':
                if emit_parent(stack): out.append(l)
            else: f['emit'] = not f['taken']; f['taken'] = True
        else:
            f = stack.pop()
            if f['mode'] == 'keep' and emit(): out.append(l)
    return out

def emit_parent(stack):
    return all(f['emit'] for f in stack[:-1])



SRC = ('.hip', '.cu', '.cuh', '.h', '.hpp', '.cpp', '.cc')


def build_defines(tree):
    """Knobs the case's build may set: NAME=value strings in its Python build code (kept, never pruned)."""
    keep = set()
    for root, dirs, files in os.walk(tree):
        dirs[:] = [d for d in dirs if d != '.git']
        for f in files:
            if f.endswith('.py'):
                keep |= set(re.findall(r'[\"\',\s\[]-?D?([A-Z][A-Z0-9_]{1,})=', open(os.path.join(root, f)).read()))
    return keep


def preprocess(path, defs, gfx):
    """The file's own preprocessing with #include lines removed (they are identical on both sides and only define
    what the pruner leaves alone), on both the host and the device pass. None when cpp is unavailable or fails."""
    cpp = shutil.which('cpp')
    if not cpp:
        return None
    import tempfile
    src = ''.join(l for l in open(path) if not re.match(r'\s*#\s*include\b', l))
    outs = []
    for dev in ([], ['-D__HIP_DEVICE_COMPILE__=1']):
        with tempfile.NamedTemporaryFile('w', suffix='.c', delete=False) as f:
            f.write(src)
        r = subprocess.run([cpp, '-P', '-w', *dev, *[f'-D{x}' for x in defs], f.name], capture_output=True, text=True)
        os.remove(f.name)
        if r.returncode != 0:
            return None
        outs.append('\n'.join(l for l in r.stdout.split('\n') if l.strip()))
    return outs


def clean_patch(case_dir, patch, gfx):
    """Apply the patch to a copy of the files it touches and of the case's Python build code (which sets the knobs to
    keep), drop dead-knob branches from the kernel sources it touches, and keep each file only if its preprocessed
    code is unchanged on the host and device passes, with and without the build's own defines."""
    import tempfile
    b = tempfile.mkdtemp()
    git = lambda *x: subprocess.run(['git', *x], cwd=b, capture_output=True, text=True, check=True)
    paths = {p for pair in re.findall(r'^diff --git a/(\S+) b/(\S+)$', open(patch).read(), re.M) for p in pair}
    for root, dirs, files in os.walk(case_dir):
        dirs[:] = [d for d in dirs if d != '.git']
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), case_dir)
            if rel in paths or f.endswith('.py'):
                os.makedirs(os.path.dirname(os.path.join(b, rel)), exist_ok=True)
                shutil.copy2(os.path.join(root, f), os.path.join(b, rel))
    git('init', '-q')
    git('add', '-A')
    git('-c', 'user.name=kb', '-c', 'user.email=kb@local', 'commit', '-q', '--allow-empty', '-m', 'stock')
    git('apply', os.path.abspath(patch))
    keep, report = build_defines(b), {}
    for rel in sorted(paths):
        p = os.path.join(b, rel)
        if not rel.endswith(SRC) or not os.path.isfile(p):
            continue
        lines = open(p).read().split('\n')
        out = prune(lines, defaults(lines, keep))
        if len(out) == len(lines):
            continue
        q = p + '.pruned'
        open(q, 'w').write('\n'.join(out))
        sets = [[]] + [[f'{k}=1' for k in sorted(keep)]]
        if all(preprocess(p, s_, gfx) is not None and preprocess(p, s_, gfx) == preprocess(q, s_, gfx) for s_ in sets):
            shutil.move(q, p)
            report[rel] = [len(lines), len(out)]
        else:
            os.remove(q)
    git('add', '-A')
    diff = git('diff', '--cached', '--binary', 'HEAD').stdout
    shutil.rmtree(b, ignore_errors=True)
    return diff, report


def cmd_clean(a):
    try:
        diff, pruned = clean_patch(a.case, a.patch, a.gfx)
    except (subprocess.CalledProcessError, OSError) as e:
        return {'written': False, 'reason': f'error: {str(e)[:200]}'}
    if not pruned:
        return {'written': False, 'reason': 'nothing_pruned'}
    with open(a.out, 'w') as f:
        f.write(diff)
    return {'written': True, 'reason': 'ok', 'out': a.out, 'pruned': pruned}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('clean', help='drop dead-knob branches from a patch, verified by preprocessed equality')
    for k in ('--case', '--gfx', '--patch', '--out'):
        c.add_argument(k, required=True)
    a = ap.parse_args()
    print(json.dumps({'clean': cmd_clean}[a.cmd](a), separators=(',', ':')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
