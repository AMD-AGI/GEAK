"""scripts/mega_memory.py: only the fastest version per launch count is kept, and only while it beats every more fused
one; recall writes this operator first and turns its versions into git trees a run can verify and fork from."""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
MEM = os.path.join(HERE, '..', 'mega_memory.py')


def sh(*a, cwd=None):
    return subprocess.run(list(a), cwd=cwd, check=True, capture_output=True, text=True).stdout


def repo(tmp, name, body):
    d = tmp / name
    (d / 'kernel_src').mkdir(parents=True)
    (d / 'kernel_src' / 'region.py').write_text(body)
    (d / 'unittest.py').write_text('judge')
    sh('git', 'init', '-q', cwd=d)
    sh('git', 'add', '-A', cwd=d)
    sh('git', '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'v', cwd=d)
    return d


def commit(store, tree, n, score, run, w='moe_ep8', **kw):
    extra = sum(([f'--{k}', str(v)] for k, v in kw.items()), [])
    out = sh(sys.executable, MEM, 'commit', '--store', str(store), '--workload', w, '--tree', str(tree), '--rev', 'HEAD',
             '--paths', 'kernel_src', '--launches', str(n), '--score', str(score), '--run', run, *extra)
    return json.loads(out)


def kept(store, w='moe_ep8'):
    d = store / w / 'designs'
    return sorted(os.listdir(d)) if d.exists() else []


def test_keep_and_evict(tmp_path):
    s = tmp_path / 'store'
    t = repo(tmp_path, 't', 'v1')
    assert commit(s, t, 3, 1.60, 'r1', family='moe', about='EP8 MoE layer')['kept'] == '3l_r1'
    assert commit(s, t, 1, 1.39, 'r2')['kept'] == '1l_r2'
    assert commit(s, t, 1, 1.30, 'r3')['kept'] is None                 # slower on its rung
    assert commit(s, t, 5, 1.50, 'r4')['kept'] is None                 # not faster than a more fused version
    r = commit(s, t, 1, 1.52, 'r5')
    assert r == {'kept': '1l_r5', 'evicted': ['1l_r2']}
    r = commit(s, t, 1, 1.65, 'r6')                                    # a 1-launch version faster than the 3-launch one
    assert r['kept'] == '1l_r6' and set(r['evicted']) == {'1l_r5', '3l_r1'}
    assert kept(s) == ['1l_r6']
    assert (s / 'moe_ep8' / 'designs' / '1l_r6' / 'tree' / 'kernel_src' / 'region.py').read_text() == 'v1'
    assert not (s / 'moe_ep8' / 'designs' / '1l_r6' / 'tree' / 'unittest.py').exists()   # only the editable paths
    h = [json.loads(x)['event'] for x in (s / 'moe_ep8' / 'history.jsonl').read_text().splitlines()]
    assert h.count('kept') == 4 and h.count('not kept') == 2 and h.count('evicted') == 3


def test_facts_bounded(tmp_path):
    s = tmp_path / 'store'
    t = repo(tmp_path, 't', 'v1')
    f = tmp_path / 'f.md'
    f.write_text('\n'.join(f'fact {i}' for i in range(500)))
    commit(s, t, 2, 1.2, 'r1', facts=f)
    assert len((s / 'moe_ep8' / 'FACTS.md').read_text().splitlines()) == 200


def test_recall_index_top_and_seeds(tmp_path):
    s = tmp_path / 'store'
    commit(s, repo(tmp_path, 'a', 'moe3'), 3, 1.60, 'r1', family='moe', about='EP8 MoE')
    commit(s, repo(tmp_path, 'b', 'moe1'), 1, 1.52, 'r2', note='one persistent kernel')
    commit(s, repo(tmp_path, 'c', 'attn1'), 1, 1.18, 'r3', w='attn_tp2', family='attn', about='TP2 attention')
    (s / 'method').mkdir()
    (s / 'method' / 'SKILL.md').write_text('m')
    canon = repo(tmp_path, 'canon', 'stock')
    out, lanes = tmp_path / 'run' / 'archive', tmp_path / 'run' / 'lanes'
    r = json.loads(sh(sys.executable, MEM, 'recall', '--store', str(s), '--workload', 'moe_ep8', '--out', str(out),
                      '--seed-into', str(lanes), '--canonical', str(canon), '--paths', 'kernel_src/region.py,kernel_src').splitlines()[-1])
    idx, top = (out / 'INDEX.md').read_text(), (out / 'TOP.md').read_text()
    assert idx.index('THIS operator (moe_ep8)') < idx.index('attn_tp2') and 'method/' in idx and 'one persistent kernel' in idx
    assert 'THIS operator' in top and '1l_r2' in top and '3l_r1' in top
    assert [x['id'] for x in r['seeds']] == ['mem_1l', 'mem_3l']
    for x, body in zip(r['seeds'], ['moe1', 'moe3']):
        assert (lanes / x['id'] / 'kernel_src' / 'region.py').read_text() == body
        assert sh('git', '-C', x['tree'], 'rev-parse', 'HEAD').strip() == x['head']
        assert sh('git', '-C', x['tree'], 'status', '--porcelain') == ''
    # a workload with no versions yet: TOP points at the closest other design, no seeds
    r2 = json.loads(sh(sys.executable, MEM, 'recall', '--store', str(s), '--workload', 'moe_ep4', '--family', 'moe',
                       '--out', str(tmp_path / 'run2'), '--seed-into', str(tmp_path / 'l2'), '--canonical', str(canon),
                       '--paths', 'kernel_src').splitlines()[-1])
    top2 = (tmp_path / 'run2' / 'TOP.md').read_text()
    assert r2['seeds'] == [] and 'DIFFERENT' in top2 and 'moe_ep8' in top2
