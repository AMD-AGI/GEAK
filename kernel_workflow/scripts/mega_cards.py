#!/usr/bin/env python3
"""The knowledge a mode=mega run may read, filtered by code to its GPU (a prompt filter was not followed: attn TP4
12-10, the lead read a gfx950 card and steered both one-launch lanes away from grid barriers on gfx942).

Writes one short markdown list: the learned cards of a mega_* class measured on --gfx, then the multi-GPU fusion
method cards whose `gens` include --gfx. Paths only plus one line each; the cards are opened when useful.

  mega_cards.py --gfx gfx942 --learned <knowledge/learned> --cards <perf_knowledge/.../multi_gpu_fusion> --out <md>
"""
import argparse, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kb import read_card  # noqa: E402


def gens(path):
    head = open(path, errors='ignore').read(1500)
    m = re.search(r'^gens:\s*\[([^\]]*)\]', head, re.M)
    t = re.search(r'^title:\s*(.+)$', head, re.M)
    return ([g.strip() for g in m.group(1).split(',')] if m else []), (t.group(1).strip() if t else os.path.basename(path))


def main():
    a = argparse.ArgumentParser()
    for k in ('gfx', 'learned', 'cards', 'out'):
        a.add_argument('--' + k, default='')
    a = a.parse_args()
    out = [f'# Knowledge measured on {a.gfx} (filtered by code; optional, open a card when it bears on your step)', '']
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
    open(a.out, 'w').write('\n'.join(out))
    print(len(out))


if __name__ == '__main__':
    main()
