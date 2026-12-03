#!/usr/bin/env python3
"""Deterministic A/B for mode=mega's finalist: the task's own UT, no agent in the measurement path.

Run from the frozen baseline directory, inside ONE GPU lease (gpu_lock.sh wraps this whole script):

    cd <baseline> && bash gpu_lock.sh <spec> python3 mega_ab.py --cand-tree T --cand-head H \
        --perf 'python3 scripts/task_runner.py performance' --correct 'python3 scripts/task_runner.py correctness' \
        --pairs 8 --nulls 4 --scratch DIR

It checks out the candidate head into a scratch clone, runs the correctness command there (exit code 0 = pass),
then alternates base/cand performance runs in ABBA order plus base/base null pairs, parses every timing line of
the UT's own output with --regex (default: the region UT's 'Perf: <ms> ms (<case>)'), and prints one JSON line
followed by 'SUM <n>', a checksum of that line the lane recomputes, so a transcription can not alter a number.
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
    t = {}
    for m in rx.finditer(out):
        t[m.group(2)] = float(m.group(1))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cand-tree', required=True)
    ap.add_argument('--cand-head', required=True)
    ap.add_argument('--perf', required=True)
    ap.add_argument('--correct', default='')
    ap.add_argument('--regex', default=r'^Perf: ([0-9.]+) ms \((\S+)\)')
    ap.add_argument('--pairs', type=int, default=8)
    ap.add_argument('--nulls', type=int, default=4)
    ap.add_argument('--scratch', required=True)
    ap.add_argument('--timeout', type=int, default=1800)
    a = ap.parse_args()
    base = os.getcwd()
    rx = re.compile(a.regex, re.M)
    shutil.rmtree(a.scratch, ignore_errors=True)
    os.makedirs(os.path.dirname(a.scratch.rstrip('/')) or '.', exist_ok=True)
    subprocess.run(['git', 'clone', '-q', a.cand_tree, a.scratch], check=True)
    subprocess.run(['git', '-C', a.scratch, 'checkout', '-q', a.cand_head], check=True)
    head = subprocess.run(['git', '-C', a.scratch, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    res = {'cand_head': head, 'correctness': 'none', 'pairs': [], 'null_pairs': [], 'launches': [],
           'graph_replay': 'none', 'errors': []}
    if a.correct:
        rc, out = run(a.correct, a.scratch, a.timeout)
        res['correctness'] = 'pass' if rc == 0 else 'fail'
        if rc != 0:
            res['errors'].append(out[-2000:])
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
