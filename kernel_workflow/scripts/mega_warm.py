#!/usr/bin/env python3
"""Warm measurement for mode=mega: keep a task's multi-rank UT initialised and re-time kernel_src on request.

A kf-style UT (scripts/task_runner.py with worker(), rank_<mode>(rank, ms) and kernel_src/ on sys.path) pays
~18-33 s per run to spawn the ranks and initialise communication; the timing itself is ~1-2 s. This keeps the
ranks alive, and on each request drops every module loaded from kernel_src/, re-imports region, and runs the UT's
own rank_performance / rank_correctness. The numbers steer an author; the lane's verify still runs the UT itself.

    serve:  python3 mega_warm.py serve --tree LANE_TREE --dir LANE_TREE/.warm &      (no GPU lease held)
    run:    bash gpu_lock.sh GPU python3 mega_warm.py run --dir LANE_TREE/.warm --mode performance [--ms 64]
    stop:   python3 mega_warm.py stop --dir LANE_TREE/.warm

`run` prints the UT's own lines (`Perf: <ms> ms (<case>)`, `Correctness: PASS|FAIL`). If kernel_src keeps
process-wide state that cannot be rebuilt (a fixed-size symmetric heap, a ctypes .so at a reused path), restart
the server after such a change; when in doubt, confirm with the UT.
"""
import argparse
import importlib.util
import json
import os
import sys
import time

# Before anything imports torch: a trailing ':' in PYTHONPATH puts '' (the cwd) on the path, and a task tree's own
# unittest.py then shadows the stdlib module (seen on authors' runs, 12-06). Spawned ranks inherit the cleaned env.
_CWD = os.path.realpath(os.getcwd())   # an empty PYTHONPATH entry arrives as the absolute cwd, not ''
sys.path[:] = [p for p in sys.path if p not in ('', '.') and os.path.realpath(p) != _CWD]
os.environ['PYTHONPATH'] = ':'.join(p for p in os.environ.get('PYTHONPATH', '').split(':') if p)


def _ut(tree):
    import unittest.mock  # noqa: F401  the task's own unittest.py on sys.path would shadow the stdlib one
    import torch  # noqa: F401
    import torch.distributed  # noqa: F401
    import torch.multiprocessing  # noqa: F401
    sys.argv = [os.path.join(tree, 'scripts', 'task_runner.py')]
    spec = importlib.util.spec_from_file_location('task_runner', sys.argv[0])
    tr = importlib.util.module_from_spec(spec)
    sys.modules['task_runner'] = tr
    spec.loader.exec_module(tr)
    return tr


def _drop_kernel_src(tree):
    import shutil
    ks = os.path.realpath(os.path.join(tree, 'kernel_src'))
    sys.dont_write_bytecode = True   # a .pyc with the same mtime second and size would shadow an edit
    for root, dirs, _ in os.walk(ks):
        if '__pycache__' in dirs:
            shutil.rmtree(os.path.join(root, '__pycache__'), ignore_errors=True)
    importlib.invalidate_caches()
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, '__file__', None)
        if f and os.path.realpath(f).startswith(ks + os.sep):
            del sys.modules[name]


def _serve_loop(tr, tree, d, rank, orig):
    import torch.distributed as dist
    seen = 0
    while True:
        req = None
        if rank == 0:
            while req is None:
                names = sorted(n for n in os.listdir(d) if n.startswith('req-') and n.endswith('.json'))
                if names:
                    p = os.path.join(d, names[0])
                    try:
                        req = json.load(open(p))
                        req['_id'] = names[0][4:-5]
                    except Exception:
                        time.sleep(0.05)
                        continue
                    os.remove(p)
                else:
                    time.sleep(0.05)
        box = [req]
        dist.broadcast_object_list(box, src=0, group=tr._cpu_group())
        req = box[0]
        if req.get('mode') == 'stop':
            return
        t0, out, err = time.time(), None, None
        try:
            # Let the NCCL watchdog retire the previous request's work events before the UT captures a graph: a
            # query on an event recorded before capture aborts the rank (hipErrorCapturedEvent, seen 12-06).
            import torch
            torch.cuda.synchronize()
            time.sleep(1.0)
            _drop_kernel_src(tree)
            out = orig[req['mode']](rank, [int(m) for m in req['ms']])
        except Exception as e:  # reported to the client; the server keeps running
            err = f'{type(e).__name__}: {str(e)[-1500:]}'
        seen += 1
        if rank == 0:
            res = {'mode': req['mode'], 'result': out, 'error': err, 'seconds': round(time.time() - t0, 2), 'served': seen}
            tmp = os.path.join(d, f".res-{req['_id']}.json")
            json.dump(res, open(tmp, 'w'), default=str)
            os.replace(tmp, os.path.join(d, f"res-{req['_id']}.json"))


def _die_with_parent():
    # A rank that outlives its server holds every card's memory and blocks every lease (MoE v9, 12-06).
    try:
        import ctypes
        import signal
        ctypes.CDLL('libc.so.6', use_errno=True).prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG
    except Exception:
        pass


def _child(rank, tree, d, init):
    _die_with_parent()
    os.chdir('/')   # never under a lane tree: gpu_lease reaps reparented processes whose cwd is under its reap root
    tr = _ut(tree)
    orig = {'performance': tr.rank_performance, 'correctness': tr.rank_correctness}   # before the patch below
    tr.rank_performance = lambda r, ms: _serve_loop(tr, tree, d, r, orig)  # worker() initialises, then calls this
    tr.worker(rank, init, 'performance', [], os.path.join(d, '.unused.json'))


def serve(a):
    import socket
    import torch.multiprocessing as mp
    tree = os.path.realpath(a.tree)
    d = os.path.realpath(a.dir)
    os.makedirs(d, exist_ok=True)
    # No chdir into the tree, and no '' on the path (a trailing ':' in PYTHONPATH adds it): the task's own
    # unittest.py would shadow the stdlib module in this process and in every spawned rank.
    sys.path[:] = [p for p in sys.path if p not in ('', '.') and os.path.realpath(p) != _CWD]
    os.environ['PYTHONPATH'] = ':'.join(p for p in os.environ.get('PYTHONPATH', '').split(':') if p)
    os.chdir('/')
    g = os.environ.get('TASK_GPUS') or os.environ.get('HIP_VISIBLE_DEVICES', '')
    if not g:
        sys.exit('set TASK_GPUS to the GPU ids the task UT uses (e.g. TASK_GPUS=0,1,2,3,4,5,6,7)')
    os.environ['HIP_VISIBLE_DEVICES'] = g
    for k in ('CUDA_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES'):
        os.environ.pop(k, None)
    tr = _ut(tree)
    n = int(getattr(tr, 'TP', 0) or getattr(tr, 'EP', 0) or len(g.split(',')))
    with socket.socket() as sk:
        sk.bind(('127.0.0.1', 0))
        port = sk.getsockname()[1]
    json.dump({'pid': os.getpid(), 'tree': tree, 'ranks': n, 'ms': list(getattr(tr, 'M_LIST', []))},
              open(os.path.join(d, 'server.json'), 'w'))
    # Register on each card so gpu_lock/gpu_lease judge it by busy% (it computes only inside a client's lease).
    wd = os.path.join(os.environ.get('KERNEL_EXTRACT_LOCK_DIR', '/tmp/team_gpu_locks'), 'warm')
    os.makedirs(wd, exist_ok=True)
    reg = [os.path.join(wd, f'gpu{x.strip()}.{os.getpid()}') for x in g.split(',') if x.strip()]
    for r in reg:
        open(r, 'w').write(tree)
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))   # run the finally below: unregister, the ranks follow
    try:
        # Start the ranks only when the first request arrives: that client holds the GPU lease, so the spawn,
        # the communication set-up and the first warm-up never run outside a lease (MoE v9, 12-06: servers
        # starting outside leases put -99% null pairs into another lane's calibration).
        while not any(x.startswith('req-') for x in os.listdir(d)):
            time.sleep(0.1)
        mp.spawn(_child, args=(tree, d, f'tcp://127.0.0.1:{port}'), nprocs=n, join=True)
    finally:
        for r in reg + [os.path.join(d, 'server.json')]:
            if os.path.exists(r):
                os.remove(r)
    print('server stopped')


def run(a):
    d = os.path.realpath(a.dir)
    if not os.path.exists(os.path.join(d, 'server.json')):
        sys.exit('no warm server in ' + d + ' (start one with `serve`)')
    rid = f'{time.time():.6f}'.replace('.', '')
    ms = [int(x) for x in a.ms.split(',')] if a.ms else None
    req = {'mode': a.mode, 'ms': ms}
    if ms is None:
        req['ms'] = json.load(open(os.path.join(d, 'server.json'))).get('ms') or []
    tmp = os.path.join(d, f'.req-{rid}.json')
    json.dump(req, open(tmp, 'w'))
    os.replace(tmp, os.path.join(d, f'req-{rid}.json'))
    if a.mode == 'stop':
        return
    p = os.path.join(d, f'res-{rid}.json')
    t0 = time.time()
    while not os.path.exists(p):
        if time.time() - t0 > a.timeout:
            sys.exit('warm server did not answer; restart it or use the UT')
        time.sleep(0.05)
    res = json.load(open(p))
    os.remove(p)
    if res.get('error'):
        print('WARM ERROR', res['error'])
        sys.exit(1)
    r = res.get('result') or {}
    if a.mode == 'performance':
        for c in r.get('test_cases', []):
            print(f"Perf: {c['execution_time_ms']:.4f} ms ({c['test_case_id']})")
    else:
        print('Correctness:', 'PASS' if (r.get('ok', r.get('status')) in (True, 'ok', 'PASS', 'pass')) else json.dumps(r)[:2000])
    print(f"[warm] {res['seconds']} s, request {res['served']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('serve'); s.add_argument('--tree', required=True); s.add_argument('--dir', required=True)
    r = sub.add_parser('run'); r.add_argument('--dir', required=True); r.add_argument('--mode', default='performance',
                                                                                    choices=['performance', 'correctness'])
    r.add_argument('--ms', default=''); r.add_argument('--timeout', type=float, default=1800)
    t = sub.add_parser('stop'); t.add_argument('--dir', required=True)
    a = ap.parse_args()
    if a.cmd == 'serve':
        serve(a)
    elif a.cmd == 'stop':
        a.mode, a.ms, a.timeout = 'stop', '', 0
        run(a)
    else:
        run(a)


if __name__ == '__main__':
    main()
