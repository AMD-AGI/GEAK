#!/usr/bin/env python3
"""Run one command on N whole GPUs leased from this node, or list who holds the cards.

    gpu_run.py [-n N] [--gpus 0,1,...] [--wait SEC] [--owner TEXT] -- <command...>
    gpu_run.py status

Cards are numbered and locked as gpu_cards.py does. The command sees only its cards and its
whole process tree is drained before they are returned. Usage rules: GPU.md beside this file.
"""
import argparse
import ctypes
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_cards as C

NONE_FREE = 75


def mounted(devices):
    """Cards whose render node is present here, in the order ROCr numbers them."""
    return [card for card, path in enumerate(devices) if path and os.path.exists(path)]


def reachable(devices):
    """Mounted cards, narrowed by any visibility mask this process inherited."""
    cards = mounted(devices)
    hip = os.environ.get('HIP_VISIBLE_DEVICES', os.environ.get('CUDA_VISIBLE_DEVICES'))
    for mask in (os.environ.get('ROCR_VISIBLE_DEVICES'), hip):
        if mask is None:
            continue
        ids = [x.strip() for x in mask.split(',') if x.strip()]
        if not all(x.isdigit() for x in ids):
            raise SystemExit('gpu_run: resolve the inherited mask %r to indices first' % mask)
        cards = [cards[int(x)] for x in ids if int(x) < len(cards)]
    return cards


def load(node):
    dev = C.SYS_DRM / node / 'device'
    try:
        return '%s%% %dMB' % ((dev / 'gpu_busy_percent').read_text().strip(),
                              int((dev / 'mem_info_vram_used').read_text()) >> 20)
    except (OSError, ValueError):
        return '-'


def status(devices):
    here = set(mounted(devices))
    for card, path in enumerate(devices):
        node = os.path.basename(path) if path else '-'
        info = C.holder(card, C.lock_dir())
        who = 'free' if info is None else ' '.join('%s=%s' % kv for kv in sorted(info.items())) or 'held'
        print('%-3d %-11s %-4s %-12s %s' % (card, node, 'here' if card in here else '-', load(node), who))
    return 0


def topology():
    try:
        return C.render_devices()
    except OSError as exc:
        raise SystemExit('gpu_run: no ROCm KFD topology here (%s)' % exc)


def run(a):
    devices = topology()
    pool = reachable(devices)
    if a.gpus is not None:
        wanted = [int(x) for x in a.gpus.split(',') if x.strip()]
        if not set(wanted) <= set(pool):
            raise SystemExit('gpu_run: cards %s are not all reachable here: %s' % (wanted, pool))
        pool = wanted
    if not 0 < a.n <= len(pool):
        raise SystemExit('gpu_run: %d card(s) requested, reachable here: %s' % (a.n, pool))
    lock_dir = C.lock_dir()
    inherited = os.environ.get('GEAK_GPU_LOCKED_SET')
    if inherited:   # the outer lease owns these cards; serialize only among its own commands
        lock_dir = os.path.join(lock_dir, 'within-' + inherited.replace(',', '_'))
    deadline, told = time.monotonic() + a.wait, False
    while True:
        cards, fds = C.try_lease(pool, a.n, lock_dir, lambda card: C.idle(os.path.basename(devices[card])))
        if fds:
            break
        if time.monotonic() >= deadline:
            print('gpu_run: no %d free card(s) among %s within %ds' % (a.n, pool, a.wait), file=sys.stderr)
            return NONE_FREE
        if not told:
            print('gpu_run: waiting for %d free card(s) among %s' % (a.n, pool), file=sys.stderr)
            told = True
        time.sleep(1)
    C.note(cards, lock_dir, owner=a.owner or os.getcwd(), pid=os.getpid(), command=' '.join(a.command)[:200])
    order, logical = mounted(devices), ','.join(str(i) for i in range(len(cards)))
    env = dict(os.environ, ROCR_VISIBLE_DEVICES=','.join(str(order.index(c)) for c in cards),
               HIP_VISIBLE_DEVICES=logical, CUDA_VISIBLE_DEVICES=logical, GPU_IDS=logical,
               GEAK_GPU_LOCKED_SET=','.join(map(str, cards)))
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise SystemExit('gpu_run: a Linux subreaper is required to drain the command')
    child = subprocess.Popen(a.command, env=env)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, lambda signum, _frame: child.send_signal(signum))
    rc = child.wait()
    C.drain_children()
    return rc if rc >= 0 else 128 - rc


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv == ['status']:
        return status(topology())
    ap = argparse.ArgumentParser(usage=__doc__.split('\n\n')[1])
    ap.add_argument('-n', type=int, default=1, help='cards for this command (default 1)')
    ap.add_argument('--gpus', help='card numbers it may take (default: all reachable here)')
    ap.add_argument('--wait', type=int, default=1200, help='seconds to wait for free cards')
    ap.add_argument('--owner', help='who holds the cards, for status (default: cwd)')
    ap.add_argument('command', nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    a.command = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not a.command:
        ap.error('a command is required')
    return run(a)


if __name__ == '__main__':
    sys.exit(main())
