#!/usr/bin/env python3
"""Cross-run memory for mode=mega: what one Claude Code session cannot keep, kept by code.

Store layout (one directory, shared by runs; every write under an flock):
  method/                         optional, read-only material (e.g. a fusion skill)
  <workload>/workload.json        {"family": "moe", "about": "one line"}
  <workload>/FACTS.md             measured facts and dead ends, curated at the end of each run (bounded)
  <workload>/designs/<name>/      the editable paths of one verified version + meta.json (+ README.md)
  <workload>/components/          optional, curated by hand: verified smaller pieces (dispatch, GEMM, sync helpers)
  <workload>/history.jsonl        every commit and every eviction, never read by runs

Rules (code, not prompts):
  - only verified versions enter (the caller passes the fixed-script final measurement);
  - per launch count only the fastest version is kept, and a version stays only while it is faster than every
    version with fewer launches (the cross-run fusion ladder); the rest is evicted to history.jsonl;
  - recall copies the whole store into the run and writes INDEX.md / TOP.md from meta.json, this workload first;
  - with --seed-into, recall also turns this workload's versions into git trees a run can verify and fork from.

  recall --store S --workload W --out DIR [--seed-into LANES --canonical TREE --paths a,b]   -> JSON {seeds: [...]}
  commit --store S --workload W --tree T --rev R --paths a,b --launches N --score X [--per-case J] [--run ID]
         [--note TEXT] [--facts FILE] [--family F] [--about TEXT]                             -> JSON {kept, evicted}
"""
import argparse, fcntl, json, os, shutil, subprocess, sys, time

FACTS_MAX_LINES = 200


def lock(store):
    os.makedirs(store, exist_ok=True)
    f = open(os.path.join(store, '.lock'), 'w')
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def designs(store, w):
    d = os.path.join(store, w, 'designs')
    out = []
    for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        try:
            m = json.load(open(os.path.join(d, n, 'meta.json')))
            out.append({**m, 'name': n, 'dir': os.path.join(d, n)})
        except (OSError, ValueError):
            pass
    return sorted(out, key=lambda m: (m['launches'], -m['score']))


def workloads(store):
    return sorted(w for w in os.listdir(store) if os.path.isfile(os.path.join(store, w, 'workload.json')))


def winfo(store, w):
    try:
        return json.load(open(os.path.join(store, w, 'workload.json')))
    except (OSError, ValueError):
        return {}


def line(m):
    return f"`{m['name']}/` — {m['launches']} launch(es), {m['score']:.3f}x at the target size" + (f"; {m['note']}" if m.get('note') else '')


def extras(root, w):
    """Facts and verified components (smaller reusable pieces, each with its own README/INDEX) of one workload."""
    out = [f'- facts: `{w}/FACTS.md`'] if os.path.exists(os.path.join(root, w, 'FACTS.md')) else []
    if os.path.isdir(os.path.join(root, w, 'components')):
        out.append(f'- components (verified pieces, not whole versions): `{w}/components/` (its INDEX.md)')
    return out + ['']


def recall(a):
    with lock(a.store):
        if os.path.exists(a.out):
            shutil.rmtree(a.out)
        shutil.copytree(a.store, a.out, ignore=shutil.ignore_patterns('.lock', 'history.jsonl'))
    own = designs(a.out, a.workload)
    fam = winfo(a.out, a.workload).get('family') or a.family
    others = [w for w in workloads(a.out) if w != a.workload]
    others.sort(key=lambda w: winfo(a.out, w).get('family') != fam)   # same family first
    idx = ['# Memory from earlier runs', '',
           'Verified versions (each correct under its own unit test, numbers measured by a fixed script against that',
           "operator's stock path) and measured facts. Nothing here is required; measure everything yourself.", '']
    if own:
        idx += [f'## THIS operator ({a.workload}) — start from these if they help', '']
        idx += [f'- `{a.workload}/designs/' + line(m)[1:] for m in own]
        idx += extras(a.out, a.workload)
    for w in others:
        i = winfo(a.out, w)
        idx += [f"## {w} ({i.get('family', '?')}): {i.get('about', '')}", '']
        idx += [f'- `{w}/designs/' + line(m)[1:] for m in designs(a.out, w)]
        idx += extras(a.out, w)
    if os.path.isdir(os.path.join(a.out, 'method')):
        idx += ['## Method', '', '- `method/` — fusion and in-fusion optimization distilled across operators (start at its SKILL.md or README).', '']
    open(os.path.join(a.out, 'INDEX.md'), 'w').write('\n'.join(x for x in idx if x is not None) + '\n')
    # TOP: one place to start. This operator's most fused and fastest versions; else the most fused of the closest workload.
    top = own[:1] + sorted(own, key=lambda m: -m['score'])[:1] if own else []
    src = a.workload
    if not top:
        for w in others:
            ds = designs(a.out, w)
            if ds:
                top, src = ds[:1], w
                break
    t = ['# Where to start (optional)', '']
    if top and src == a.workload:
        t += [f'Earlier verified versions of THIS operator; you may start from one (its README, then the code):']
    elif top:
        t += [f'No earlier version of this operator. The closest verified design ({src}, a DIFFERENT shape/split/operator); take mechanisms, not math:']
    t += [f'- `{src}/designs/' + line(m)[1:] for m in {m['name']: m for m in top}.values()]
    t += ['', 'Everything else: `INDEX.md`.']
    open(os.path.join(a.out, 'TOP.md'), 'w').write('\n'.join(t) + '\n')
    seeds = []
    if a.seed_into and own:
        paths = [p for p in (a.paths or '').split(',') if p]
        for m in own:
            tree = os.path.join(a.seed_into, f"mem_{m['launches']}l" + ('' if sum(x['launches'] == m['launches'] for x in own) == 1 else '_' + m['name'][:12]))
            if os.path.exists(tree):
                shutil.rmtree(tree)
            subprocess.run(['git', 'clone', '-q', a.canonical, tree], check=True)
            for p in paths:
                src_p, dst = os.path.join(m['dir'], 'tree', p), os.path.join(tree, p)
                if os.path.exists(src_p):
                    shutil.rmtree(dst, ignore_errors=True) if os.path.isdir(dst) else None
                    (shutil.copytree if os.path.isdir(src_p) else shutil.copy2)(src_p, dst)
            subprocess.run(['git', '-C', tree, 'add', '-A'] + paths, check=True)
            subprocess.run(['git', '-C', tree, '-c', 'user.name=mega', '-c', 'user.email=mega@local', 'commit', '-q', '--allow-empty',
                            '-m', f"memory: {m['name']} ({m['launches']} launches, {m['score']:.3f}x earlier)"], check=True)
            head = subprocess.run(['git', '-C', tree, 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True).stdout.strip()
            seeds.append({'id': os.path.basename(tree), 'tree': tree, 'head': head, 'launches': m['launches'], 'score': m['score'], 'name': m['name']})
    print(json.dumps({'workload': a.workload, 'own': len(own), 'seeds': seeds}))


def commit(a):
    paths = [p for p in a.paths.split(',') if p]
    with lock(a.store):
        wd = os.path.join(a.store, a.workload)
        os.makedirs(os.path.join(wd, 'designs'), exist_ok=True)
        info = winfo(a.store, a.workload)
        info.update({k: v for k, v in (('family', a.family), ('about', a.about)) if v})
        json.dump(info, open(os.path.join(wd, 'workload.json'), 'w'))
        hist = open(os.path.join(wd, 'history.jsonl'), 'a')
        rec = {'t': int(time.time()), 'run': a.run, 'launches': a.launches, 'score': a.score,
               'per_case': json.loads(a.per_case or '[]'), 'note': (a.note or '')[:300], 'rev': a.rev}
        cur = designs(a.store, a.workload)
        same = [m for m in cur if m['launches'] == a.launches]
        fewer = [m for m in cur if m['launches'] < a.launches]
        kept, evicted = None, []
        if (not same or a.score > max(m['score'] for m in same)) and not any(m['score'] >= a.score for m in fewer):
            name = f"{a.launches}l_{a.run or rec['t']}"[:60]
            d = os.path.join(wd, 'designs', name)
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(os.path.join(d, 'tree'))
            arc = subprocess.run(['git', '-C', a.tree, 'archive', a.rev, '--'] + paths, check=True, capture_output=True).stdout
            subprocess.run(['tar', '-x', '-C', os.path.join(d, 'tree')], input=arc, check=True)
            json.dump({k: rec[k] for k in ('launches', 'score', 'per_case', 'run', 'note', 't')}, open(os.path.join(d, 'meta.json'), 'w'))
            if a.note:
                open(os.path.join(d, 'README.md'), 'w').write(f"# {a.launches} launch(es), {a.score:.3f}x (run {a.run})\n\n{a.note}\n")
            kept = name
            hist.write(json.dumps({**rec, 'event': 'kept', 'name': name}) + '\n')
            for m in designs(a.store, a.workload):   # evict: slower on the same rung, or not faster than a more fused one
                if m['name'] == name:
                    continue
                if (m['launches'] == a.launches) or (m['launches'] > a.launches and m['score'] <= a.score):
                    shutil.rmtree(m['dir'])
                    evicted.append(m['name'])
                    hist.write(json.dumps({'t': rec['t'], 'event': 'evicted', 'name': m['name'], 'by': name}) + '\n')
        else:
            hist.write(json.dumps({**rec, 'event': 'not kept'}) + '\n')
        if a.facts and os.path.isfile(a.facts):
            lines = open(a.facts).read().splitlines()[:FACTS_MAX_LINES]
            if len(lines) >= 3:
                open(os.path.join(wd, 'FACTS.md'), 'w').write('\n'.join(lines) + '\n')
    print(json.dumps({'kept': kept, 'evicted': evicted}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest='cmd', required=True)
    r = s.add_parser('recall')
    for k in ('store', 'workload', 'out'):
        r.add_argument('--' + k, required=True)
    for k in ('seed-into', 'canonical', 'paths', 'family'):
        r.add_argument('--' + k, default='')
    c = s.add_parser('commit')
    for k in ('store', 'workload', 'tree', 'rev', 'paths'):
        c.add_argument('--' + k, required=True)
    c.add_argument('--launches', type=int, required=True)
    c.add_argument('--score', type=float, required=True)
    for k in ('per-case', 'run', 'note', 'facts', 'family', 'about'):
        c.add_argument('--' + k, default='')
    a = p.parse_args()
    (recall if a.cmd == 'recall' else commit)(a)
