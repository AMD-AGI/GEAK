#!/usr/bin/env python3
"""The knowledge a mode=mega run may read, filtered by code to its GPU (a prompt filter was not followed: attn TP4
12-10, the lead read a gfx950 card and steered both one-launch lanes away from grid barriers on gfx942).

Writes one short markdown list: verified designs of OTHER operators in the experience store (--store, best entry
per operator and launch count; which one, if any, is close enough to start from is the reader's call, not a rule
here: same block at another shape or split is often the best start), the learned cards of a mega_* class measured on
--gfx, and the multi-GPU fusion method cards whose `gens` include --gfx. Paths plus one line each.

  mega_cards.py --gfx gfx942 --out <md> [--store <kb_artifacts>] [--kernel <this operator>] [--learned <dir>] [--cards <dir>]
               [--cards-out <md>]   (cards in their own file: mode=mega hands them only to a stuck lane)
"""
import argparse, glob, os, re, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kb import read_card  # noqa: E402


def gens(path):
    head = open(path, errors='ignore').read(1500)
    m = re.search(r'^gens:\s*\[([^\]]*)\]', head, re.M)
    t = re.search(r'^title:\s*(.+)$', head, re.M)
    return ([g.strip() for g in m.group(1).split(',')] if m else []), (t.group(1).strip() if t else os.path.basename(path))


def yaml_fields(path):
    """The few meta.yaml fields this list needs (flat keys; speedup under metric:, case names under case_names:)."""
    m, cases, in_cases = {}, [], False
    for line in open(path, errors='ignore'):
        k = re.match(r'^(\w+):\s*(.*)$', line)
        if k:
            in_cases = False
            if k.group(2):
                m[k.group(1)] = k.group(2).strip().strip("'")
        sp = re.match(r'^\s+speedup:\s*([0-9.]+)', line)
        if sp:
            m['speedup'] = float(sp.group(1))
        if re.match(r'^\s+case_names:', line):
            in_cases = True
        elif in_cases and re.match(r'^\s+-\s', line):
            cases.append(line.strip()[2:])
    m['cases'] = ', '.join(cases)
    m.setdefault('speedup', 0.0)
    return m


def main():
    a = argparse.ArgumentParser()
    for k in ('gfx', 'learned', 'cards', 'out', 'store', 'kernel', 'cards_out'):
        a.add_argument('--' + k.replace('_', '-'), default='')
    a = a.parse_args()
    out = [f'# Knowledge measured on {a.gfx} (filtered by code; optional, open a card when it bears on your step)', '']
    best = {}
    for meta in glob.glob(os.path.join(a.store or '/nonexistent', a.gfx, '*', '*', '*', 'meta.yaml')):
        m = yaml_fields(meta)
        if m.get('language') != 'mega' or m.get('kernel_name') in ('', a.kernel) or m.get('lifecycle') == 'retired':
            continue
        key = (m['kernel_name'], m.get('direction', ''))
        if key not in best or m['speedup'] > best[key]['speedup']:
            best[key] = {**m, 'dir': os.path.dirname(meta)}
    rows = []
    for k, v in sorted(best.items()):   # copied next to the list, so the run reads only its own directory
        d = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'designs', f'{k[0]}__{k[1] or "x"}')
        os.makedirs(d, exist_ok=True)
        for f in ('patch.diff', 'report.md'):
            if os.path.isfile(os.path.join(v['dir'], f)):
                shutil.copy2(os.path.join(v['dir'], f), d)
        rows.append(f"- {k[0]} · {k[1] or '?'} · {v['speedup']:.3f}x over its own stock ({v.get('cases', '')}): "
                    f"`{d}/patch.diff` (report `{d}/report.md`)")
    out += ['## Verified designs of other operators (adapt them; shapes, splits and rank counts may differ)', '']
    out += (rows or ['- none']) + ['']
    if a.cards_out:   # the prose goes to its own file, handed to a lane only when it is stuck
        open(a.out, 'w').write('\n'.join(out))
        out = [f'# Cards measured on {a.gfx} (you are stuck: check whether one names your problem; measure before you rely '
               'on it)', '']
    rows = []
    if a.learned and os.path.isdir(a.learned):
        for f in sorted(os.listdir(a.learned)):
            c = read_card(os.path.join(a.learned, f)) if f.endswith('.md') and not f.startswith(('_', 'INDEX', 'README')) else None
            m = c and c['meta']
            plat = m and (m.get('platforms') if isinstance(m.get('platforms'), list) else [m.get('platforms')])
            if m and str(m.get('kernel_class', '')).startswith('mega') and a.gfx in (plat or []) \
                    and str(m.get('lifecycle', 'active')) == 'active':
                rows.append(f"- `{os.path.join(a.learned, f)}` [{m.get('kernel_class')} · {m.get('regime', '')}] "
                            f"{m.get('description', '')}")
    out += ['## Learned cards (earlier runs)', ''] + (rows or ['- none for this GPU']) + ['']
    rows = []
    if a.cards and os.path.isdir(a.cards):
        for f in sorted(os.listdir(a.cards)):
            if f.endswith('.md') and f != 'README.md':
                g, title = gens(os.path.join(a.cards, f))
                if a.gfx in g:
                    rows.append(f'- `{os.path.join(a.cards, f)}` {title}')
    out += ['## Method cards', ''] + (rows or ['- none for this GPU']) + ['']
    open(a.cards_out or a.out, 'w').write('\n'.join(out))
    print(len(out))


if __name__ == '__main__':
    main()
