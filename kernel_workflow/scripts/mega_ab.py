#!/usr/bin/env python3
"""Deterministic A/B for mode=mega's finalist: the task's own UT, no agent in the measurement path.

Run from the frozen baseline directory, inside ONE GPU lease (gpu_lock.sh wraps this whole script):

    cd <baseline> && bash gpu_lock.sh <spec> python3 mega_ab.py --cand-tree T --cand-head H \
        --perf 'python3 scripts/task_runner.py performance' --correct 'python3 scripts/task_runner.py correctness' \
        --pairs 8 --nulls 4 --scratch DIR

It checks out the candidate head into a scratch clone (with --base-rev/--only: the base plus the head's changes
under the editable paths, i.e. exactly the deliverable, plus files the head adds next to an editable file; other
changed files are listed, not measured), runs the correctness command there (exit code 0 = pass),
then alternates base/cand performance runs in ABBA order plus base/base null pairs, parses every timing line of
the UT's own output with --regex (default: the region UT's 'Perf: <ms> ms (<case>)'), and prints one JSON line
followed by 'SUM <n>', a checksum of that line the lane recomputes, so a transcription can not alter a number.

With --err NAME=REGEX (repeatable; REGEX has the named groups 'case' and 'err') the correctness command also runs on
the base, and every output's error against the task's reference is read from both arms' output ('accuracy': one row
{case, output, base, cand} per case and output; the larger value when a case prints several lines). --pairs 0
--nulls 0 runs this check alone (verify's correctness step).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys


def run(cmd, cwd, timeout):
    p = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def times(out, rx):
    named = {'ms', 'case'} <= set(rx.groupindex)
    t = {}
    for m in rx.finditer(out):
        t[m.group('case') if named else m.group(2)] = float(m.group('ms') if named else m.group(1))
    return t


def errs(out, rxs):
    got = {}
    for name, rx in rxs:
        for m in rx.finditer(out):
            k = (m.group('case'), name)
            got[k] = max(got.get(k, 0.0), float(m.group('err')))
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cand-tree', required=True)
    ap.add_argument('--cand-head', required=True)
    ap.add_argument('--perf', required=True)
    ap.add_argument('--correct', default='')
    ap.add_argument('--regex', default=r'^Perf: ([0-9.]+) ms \((\S+)\)',
                    help="one timing line: groups (ms, case), or named groups 'ms' and 'case' in any order")
    ap.add_argument('--pairs', type=int, default=8)
    ap.add_argument('--nulls', type=int, default=4)
    ap.add_argument('--scratch', required=True)
    ap.add_argument('--timeout', type=int, default=1800)
    ap.add_argument('--base-rev', default='', help='commit the candidate grew from (the canonical tree head)')
    ap.add_argument('--only', default='', help='comma pathspecs of the deliverable (editable files); the rest stays at --base-rev')
    ap.add_argument('--err', action='append', default=[], help="NAME=REGEX with groups 'case' and 'err' (repeatable)")
    a = ap.parse_args()
    err_rx = [(e.split('=', 1)[0], re.compile(e.split('=', 1)[1], re.M)) for e in a.err]
    base = os.getcwd()
    rx = re.compile(a.regex, re.M)
    shutil.rmtree(a.scratch, ignore_errors=True)
    os.makedirs(os.path.dirname(a.scratch.rstrip('/')) or '.', exist_ok=True)
    subprocess.run(['git', 'clone', '-q', a.cand_tree, a.scratch], check=True)
    subprocess.run(['git', '-C', a.scratch, 'checkout', '-q', a.cand_head], check=True)
    head = subprocess.run(['git', '-C', a.scratch, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    outside = []
    if a.only and a.base_rev:   # measure the deliverable: base-rev plus the head's changes under the editable paths only
        only = [x.rstrip('/') for x in a.only.split(',') if x]
        dirs = {os.path.dirname(o) for o in only} - {''}   # a new module beside an editable file is part of the deliverable
        under = lambda f, ps: any(f == p or f.startswith(p + '/') for p in ps)
        keep = []
        for ln in subprocess.run(['git', '-C', a.scratch, 'diff', '--no-renames', '--name-status', a.base_rev, head],
                                 capture_output=True, text=True, check=True).stdout.splitlines():
            st, f = ln.split('\t', 1)
            (keep if under(f, only) or (st == 'A' and under(f, dirs)) else outside).append(f)
        d = subprocess.run(['git', '-C', a.scratch, 'diff', '--no-renames', '--binary', a.base_rev, head, '--', *keep],
                           capture_output=True, check=True).stdout if keep else b''
        subprocess.run(['git', '-C', a.scratch, 'checkout', '-q', a.base_rev], check=True)
        if d:
            subprocess.run(['git', '-C', a.scratch, 'apply', '--index', '-'], input=d, check=True)
    res = {'cand_head': head, 'outside_deliverable': outside[:50], 'correctness': 'none', 'pairs': [], 'null_pairs': [], 'launches': [],
           'graph_replay': 'none', 'errors': [], 'accuracy': []}
    if a.correct:
        rc, out = run(a.correct, a.scratch, a.timeout)
        res['correctness'] = 'pass' if rc == 0 else 'fail'
        if rc != 0:
            res['errors'].append(out[-2000:])
        if err_rx:
            cand = errs(out, err_rx)
            brc, bout = run(a.correct, base, a.timeout)
            base_e = errs(bout, err_rx)
            if brc != 0:
                res['errors'].append('base correctness: ' + bout[-1000:])
            res['accuracy'] = [{'case': c, 'output': n, 'base': base_e.get((c, n)), 'cand': v}
                               for (c, n), v in sorted(cand.items())]
    if res['correctness'] != 'fail':
        for i in range(a.pairs):
            order = [('base', base), ('cand', a.scratch)]
            if i % 2:
                order.reverse()
            got = {}
            for arm, d in order:
                rc, out = run(a.perf, d, a.timeout)
                got[arm] = times(out, rx) if rc == 0 else {}
                if rc != 0:
                    res['errors'].append(f'{arm} pair {i}: rc={rc} ' + out[-500:])
            for case, b in got['base'].items():
                if case in got['cand']:
                    res['pairs'].append({'case': case, 'base_ms': b, 'cand_ms': got['cand'][case], 'pair': i})
        for i in range(a.nulls):
            x = [times(run(a.perf, base, a.timeout)[1], rx) for _ in range(2)]
            for case, v in x[0].items():
                if case in x[1]:
                    res['null_pairs'].append({'case': case, 'a_ms': v, 'b_ms': x[1][case], 'pair': i})
    line = json.dumps(res, ensure_ascii=True, separators=(',', ':'))
    print(line)
    print('SUM %d' % (sum(ord(c) for c in line) % 1000000007))
    return 0


if __name__ == '__main__':
    sys.exit(main())
