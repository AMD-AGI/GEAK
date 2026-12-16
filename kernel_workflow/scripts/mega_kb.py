#!/usr/bin/env python3
"""Offline knowledge for mode=mega: verified code, addressed by the operator's signature.

An entry is one verified version of a multi-rank operator at one launch count (a rung of the fusion ladder):

    <root>/<gfx>/<op>/<signature slug>/<n>L/patch.diff     the deliverable diff against the case's stock tree
                                             /report.md      optional: what the version is (read only by a lane that ports it)
                                             /meta.json      {signature, model, launches, speedup, max_error, source, ...}

The signature is the operator, not the task's name: op (attn | moe) + shape (hidden, heads / experts, inter, top-k, dtype
flags, context) + split (tp<n> | ep<n>). A case states it in meta.json `case`, e.g.
`mega_moe_ep8:h=4096,inter=1536,E=128,topk=8,fp8_blockscale`. Two uses:

    exact    same op, shape and split, same gfx: the patch is a seed lane, applied and verified in the run;
    related  same op, shape and gfx at another split (e.g. EP8 -> EP4): listed to the lead, never applied (a lane may
             port it); other shapes (other models) only with --related-any.

    mega_kb.py index    --root R --out FILE      (the repo's kb_index.json: what exists, where, how fast)
    mega_kb.py sig      --case DIR
    mega_kb.py resolve  --root R --case DIR --gfx G --out DIR [--related-only] [--top 3]
    mega_kb.py promote  --root R --case DIR --gfx G --patch P --launches N --speedup X [--report F] [--max-error E]
                        [--source TEXT]
Curation (promote, by hand or in CI): one entry per rung that earns its bytes -- the fusion target (1L) always, a
multi-launch rung only when it is clearly faster (>3%) than the 1L entry; --clean drops branches decided by a knob's
default (dev arms, dead ends), keeping knobs the case's build sets, and keeps a file only if its preprocessed text is
unchanged on host and device passes. Each prints one JSON line. stdlib only (cpp for --clean).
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



def parse_case(case, meta=None):
    """`mega_<op>[_ep|_tp<n>]:k=v,...,flag` (+ meta tp/ep) -> {op, shape, split}."""
    meta = meta or {}
    head, _, body = str(case or '').partition(':')
    m = re.match(r'(?:mega_)?(attn|moe)(?:_(ep|tp)(\d+))?$', head.strip())
    if not m:
        return None
    op = m.group(1)
    shape, split = {}, None
    for tok in [t.strip() for t in body.split(',') if t.strip()]:
        k, eq, v = tok.partition('=')
        if k in ('tp', 'ep'):
            split = f'{k}{v}'
        else:
            shape[k] = v if eq else True
    if m.group(2):
        split = f'{m.group(2)}{m.group(3)}'
    for k in ('tp', 'ep'):
        if not split and meta.get(k):
            split = f'{k}{meta[k]}'
    return {'op': op, 'shape': shape, 'split': split or ''}


def case_signature(case_dir):
    p = os.path.join(case_dir, 'meta.json')
    if not os.path.isfile(p):
        return None, {}
    meta = json.load(open(p))
    sig = parse_case(meta.get('case'), meta)
    return sig, meta


def slug(sig):
    shape = '_'.join(f'{k}{v}' if v is not True else k for k, v in sorted(sig['shape'].items()))
    return re.sub(r'[^A-Za-z0-9._-]', '_', f"{shape}__{sig['split']}")


def entries(root, gfx, op):
    base = os.path.join(root, gfx, op)
    if not os.path.isdir(base):
        return
    for s in sorted(os.listdir(base)):
        for rung in sorted(os.listdir(os.path.join(base, s))):
            d = os.path.join(base, s, rung)
            mp, pp = os.path.join(d, 'meta.json'), os.path.join(d, 'patch.diff')
            if os.path.isfile(mp) and os.path.isfile(pp) and os.path.getsize(pp):
                e = json.load(open(mp))
                e['dir'], e['patch'] = d, pp
                yield e


def closeness(a, b):
    """Higher is closer: same shape (other split) > same model family keys > same op."""
    if a['shape'] == b['shape']:
        return 3
    common = [k for k in a['shape'] if k in b['shape'] and a['shape'][k] == b['shape'][k]]
    return 1 + (len(common) >= max(1, len(a['shape']) // 2))


def cmd_sig(a):
    sig, meta = case_signature(a.case)
    return {'signature': sig, 'slug': slug(sig) if sig else '', 'model': meta.get('model', '')}


def cmd_resolve(a):
    parts = a.parts if a.parts and os.path.isfile(os.path.join(a.parts, 'README.md')) else ''
    facts = a.facts if a.facts and os.path.isfile(a.facts) else ''
    sig, _ = case_signature(a.case)
    if not sig or a.parts_only:
        return {'reason': 'parts_only' if sig else 'no_signature', 'exact': [], 'related': [], 'parts': parts,
                'facts': facts}
    exact, related = [], []
    for e in entries(a.root, a.gfx, sig['op']):
        if e.get('signature') == sig:
            exact.append(e)
        else:
            e['closeness'] = closeness(sig, e['signature'])
            if not a.no_related and (a.related_any or e['closeness'] == 3):   # same shape, another split
                related.append(e)
    exact.sort(key=lambda e: -float(e.get('speedup', 0)))
    # Related: per other case, its fastest version and its fewest-launch version; closest cases first.
    by_case = {}
    for e in related:
        by_case.setdefault(slug(e['signature']), []).append(e)
    picked = []
    for es in sorted(by_case.values(), key=lambda es: (-es[0]['closeness'], -max(float(x['speedup']) for x in es))):
        fast = max(es, key=lambda x: float(x['speedup']))
        few = min(es, key=lambda x: (int(x['launches']), -float(x['speedup'])))
        picked += [fast] + ([few] if few is not fast else [])
    picked = picked[:a.top]
    out_rel = []
    for i, e in enumerate(picked):
        d = os.path.join(a.out, 'related', f'r{i + 1}_{e["launches"]}L')
        os.makedirs(d, exist_ok=True)
        for f in ('patch.diff', 'report.md', 'meta.json'):
            if os.path.isfile(os.path.join(e['dir'], f)):
                shutil.copy(os.path.join(e['dir'], f), os.path.join(d, f))
        out_rel.append({'id': f'r{i + 1}', 'dir': d, 'model': e.get('model', ''), 'signature': e['signature'],
                        'launches': int(e['launches']), 'speedup': float(e['speedup'])})
    return {'reason': 'ok', 'signature': sig,
            'exact': [{'rung': int(e['launches']), 'speedup': float(e['speedup']), 'patch': e['patch'],
                       'model': e.get('model', ''), 'dir': e['dir']} for e in ([] if a.related_only else exact)],
            'related': out_rel, 'parts': parts, 'facts': facts}


def cmd_promote(a):
    sig, meta = case_signature(a.case)
    if not sig:
        return {'reason': 'no_signature', 'written': False}
    d = os.path.join(a.root, a.gfx, sig['op'], slug(sig), f'{a.launches}L')
    old = os.path.join(d, 'meta.json')
    if os.path.isfile(old) and float(json.load(open(old)).get('speedup', 0)) >= a.speedup:
        return {'reason': 'not_better', 'written': False, 'dir': d}
    os.makedirs(d, exist_ok=True)
    patch, pruned = (clean_patch(a.case, a.patch, a.gfx) if a.clean else (open(a.patch).read(), {}))
    open(os.path.join(d, 'patch.diff'), 'w').write(patch)
    if a.report and os.path.isfile(a.report):
        shutil.copy(a.report, os.path.join(d, 'report.md'))
    m = {'signature': sig, 'model': meta.get('model', ''), 'case': meta.get('case', ''), 'gfx': a.gfx,
         'launches': a.launches, 'speedup': a.speedup, 'max_error': a.max_error, 'source': a.source,
         'pruned': pruned}
    json.dump(m, open(old, 'w'), indent=1, sort_keys=True)
    return {'reason': 'ok', 'written': True, 'dir': d, 'pruned': pruned}


SRC = ('.hip', '.cu', '.cuh', '.h', '.hpp', '.cpp', '.cc')


def build_defines(tree):
    """Knobs the case's build may set: NAME=value strings in its Python build code (kept, never pruned)."""
    keep = set()
    for root, _, files in os.walk(os.path.join(tree, 'kernel_src')):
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
    """Apply the patch to a copy of the case, drop dead-knob branches from its kernel sources, and keep each file
    only if its preprocessed device code is unchanged with and without the build's own defines."""
    import tempfile
    t = tempfile.mkdtemp()
    shutil.copytree(case_dir, os.path.join(t, 'a'))
    shutil.copytree(case_dir, os.path.join(t, 'b'))
    git = lambda *x, cwd: subprocess.run(['git', *x], cwd=cwd, capture_output=True, text=True, check=True)
    for side in ('a', 'b'):
        git('init', '-q', cwd=os.path.join(t, side))
        git('add', '-A', cwd=os.path.join(t, side))
        git('-c', 'user.name=kb', '-c', 'user.email=kb@local', 'commit', '-qm', 'stock', cwd=os.path.join(t, side))
    git('apply', os.path.abspath(patch), cwd=os.path.join(t, 'b'))
    b = os.path.join(t, 'b')
    keep, report = build_defines(b), {}
    for root, _, files in os.walk(os.path.join(b, 'kernel_src')):
        for f in files:
            if not f.endswith(SRC):
                continue
            p = os.path.join(root, f)
            lines = open(p).read().split('\n')
            out = prune(lines, defaults(lines, keep))
            if len(out) == len(lines):
                continue
            q = p + '.pruned'
            open(q, 'w').write('\n'.join(out))
            sets = [[]] + [[f'{k}=1' for k in sorted(keep)]]
            same = all(preprocess(p, s_, gfx) is not None and preprocess(p, s_, gfx) == preprocess(q, s_, gfx) for s_ in sets)
            if same:
                shutil.move(q, p)
                report[os.path.relpath(p, b)] = [len(lines), len(out)]
            else:
                os.remove(q)
    git('add', '-A', cwd=b)
    diff = git('diff', '--cached', '--binary', 'HEAD', cwd=b).stdout
    shutil.rmtree(t, ignore_errors=True)
    return diff, report


def cmd_index(a):
    """One line per stored version (signature, rung, result, patch digest): what exists and where, no prose."""
    import hashlib
    rows = []
    for gfx in sorted(os.listdir(a.root)) if os.path.isdir(a.root) else []:
        for op in ('attn', 'moe'):
            for e in entries(a.root, gfx, op):
                rows.append({'gfx': gfx, 'op': op, 'signature': slug(e['signature']), 'model': e.get('model', ''),
                             'launches': int(e['launches']), 'speedup': float(e['speedup']),
                             'sha256': hashlib.sha256(open(e['patch'], 'rb').read()).hexdigest()[:16],
                             'source': e.get('source', '')})
    json.dump(rows, open(a.out, 'w'), indent=1, sort_keys=True)
    return {'reason': 'ok', 'entries': len(rows), 'out': a.out}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sig')
    s.add_argument('--case', required=True)
    r = sub.add_parser('resolve')
    for k in ('--root', '--case', '--gfx', '--out'):
        r.add_argument(k, required=True)
    r.add_argument('--related-only', action='store_true')
    r.add_argument('--no-related', action='store_true', help='exact versions and parts only (the mode=mega default)')
    r.add_argument('--related-any', action='store_true',
                   help='also list other shapes (other models); off by default: on Qwen3-30B TP2 two runs given '
                        'Qwen3-32B TP4 code ended 0.15-0.17x below cold runs, while EP8 -> EP4 of one model gained +0.23x')
    r.add_argument('--top', type=int, default=3)
    r.add_argument('--parts', default='', help='verified device parts for this gfx (listed when it has a README.md)')
    r.add_argument('--parts-only', action='store_true', help='list the parts only (no exact or related versions)')
    r.add_argument('--facts', default='', help='verified facts about this gfx (one file, listed when it exists)')
    x = sub.add_parser('index')
    x.add_argument('--root', required=True)
    x.add_argument('--out', required=True)
    p = sub.add_parser('promote')
    for k in ('--root', '--case', '--gfx', '--patch'):
        p.add_argument(k, required=True)
    p.add_argument('--launches', type=int, required=True)
    p.add_argument('--speedup', type=float, required=True)
    p.add_argument('--report', default='')
    p.add_argument('--max-error', type=float, default=None)
    p.add_argument('--source', default='')
    p.add_argument('--clean', action='store_true', help='drop dead-knob branches, verified by preprocessed equality')
    a = ap.parse_args()
    res = {'sig': cmd_sig, 'resolve': cmd_resolve, 'promote': cmd_promote, 'index': cmd_index}[a.cmd](a)
    print(json.dumps(res, separators=(',', ':')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
