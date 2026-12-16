"""mega_kb.py: signature from a case, promote best per rung, exact vs related resolve, and the shipped tree applies."""
import json
import os
import subprocess
import sys

KB = os.path.join(os.path.dirname(__file__), '..', 'mega_kb.py')
TREE = os.path.join(os.path.dirname(__file__), '..', '..', 'knowledge', 'mega', 'kb')


def run(*a):
    return json.loads(subprocess.run([sys.executable, KB, *a], capture_output=True, text=True, check=True).stdout)


def case(tmp, name, spec, **kw):
    d = tmp / name
    d.mkdir()
    (d / 'meta.json').write_text(json.dumps({'case': spec, 'model': name, **kw}))
    return str(d)


def test_signature_and_resolve(tmp_path):
    ep8 = case(tmp_path, 'moe8', 'mega_moe_ep8:h=4096,inter=1536,E=128,topk=8,fp8_blockscale')
    ep4 = case(tmp_path, 'moe4', 'mega_moe_ep4:h=4096,inter=1536,E=128,topk=8,fp8_blockscale')
    tp2 = case(tmp_path, 'attn', 'mega_attn:h=4096,hq=32,hkv=4,d=128,ctx=4096', tp=2)
    assert run('sig', '--case', tp2)['signature'] == {'op': 'attn', 'split': 'tp2', 'shape': {
        'h': '4096', 'hq': '32', 'hkv': '4', 'd': '128', 'ctx': '4096'}}
    root, p = str(tmp_path / 'kb'), tmp_path / 'p.diff'
    p.write_text('diff --git a/x b/x\n')
    assert run('promote', '--root', root, '--case', ep8, '--gfx', 'gfx942', '--patch', str(p), '--launches', '1',
               '--speedup', '1.5')['written']
    assert not run('promote', '--root', root, '--case', ep8, '--gfx', 'gfx942', '--patch', str(p), '--launches', '1',
                   '--speedup', '1.4')['written'], 'a slower version does not replace the rung'
    same = run('resolve', '--root', root, '--case', ep8, '--gfx', 'gfx942', '--out', str(tmp_path / 'o1'))
    assert [e['rung'] for e in same['exact']] == [1] and same['related'] == []
    other = run('resolve', '--root', root, '--case', ep4, '--gfx', 'gfx942', '--out', str(tmp_path / 'o2'))
    assert other['exact'] == [] and other['related'][0]['signature']['split'] == 'ep8'
    assert os.path.isfile(os.path.join(other['related'][0]['dir'], 'patch.diff'))
    assert run('resolve', '--root', root, '--case', ep4, '--gfx', 'gfx942', '--out', str(tmp_path / 'o2b'),
               '--no-related')['related'] == [], 'the default (--no-related) lists no other split'
    assert run('resolve', '--root', root, '--case', tp2, '--gfx', 'gfx942', '--out', str(tmp_path / 'o3'))['related'] == []
    m30 = case(tmp_path, 'moe30', 'mega_moe_ep8:h=2048,inter=768,E=128,topk=8,fp8_blockscale')
    assert run('resolve', '--root', root, '--case', m30, '--gfx', 'gfx942', '--out', str(tmp_path / 'o5'))['related'] == [], \
        'another model (other shape) is not listed by default'
    assert run('resolve', '--root', root, '--case', m30, '--gfx', 'gfx942', '--out', str(tmp_path / 'o6'),
               '--related-any')['related'], 'it is with --related-any'
    assert run('resolve', '--root', root, '--case', ep8, '--gfx', 'gfx950', '--out', str(tmp_path / 'o4'))['exact'] == []
    facts = tmp_path / 'gfx942.md'
    facts.write_text('- [k] fact\n')
    assert run('resolve', '--root', root, '--case', ep8, '--gfx', 'gfx942', '--out', str(tmp_path / 'o7'),
               '--facts', str(facts))['facts'] == str(facts), 'an existing facts file is listed'
    assert run('resolve', '--root', root, '--case', ep8, '--gfx', 'gfx942', '--out', str(tmp_path / 'o8'),
               '--facts', str(tmp_path / 'none.md'))['facts'] == '', 'a missing one is not'


def test_shipped_index_is_well_formed():
    rows = json.load(open(os.path.join(os.path.dirname(TREE), 'kb_index.json')))
    assert rows and all(r['op'] in ('attn', 'moe') and r['model'] and r['speedup'] > 1 and r['launches'] >= 1
                        and len(r['sha256']) == 16 and r['signature'] for r in rows)


def test_prune_keeps_build_knobs_and_preprocessing(tmp_path):
    sys.path.insert(0, os.path.dirname(KB))
    import mega_kb as m
    src = ['#ifndef XK', '#define XK 0', '#endif', '#ifndef SS2', '#define SS2 0', '#endif',
           '#if XK', 'dead();', '#else', 'live();', '#endif', '#if SS2', 'two();', '#endif', '#if defined(__HIP__)', 'h();', '#endif']
    out = m.prune(src, m.defaults(src, {'SS2'}))
    assert 'dead();' not in out and 'live();' in out and '#if SS2' in out and '#if defined(__HIP__)' in out
    a, b = tmp_path / 'a.hip', tmp_path / 'b.hip'
    a.write_text('\n'.join(src))
    b.write_text('\n'.join(out))
    if m.preprocess(str(a), [], 'gfx942') is not None:
        for defs in ([], ['SS2=1']):
            assert m.preprocess(str(a), defs, 'gfx942') == m.preprocess(str(b), defs, 'gfx942')
        b.write_text('\n'.join(out).replace('live();', 'other();'))
        assert m.preprocess(str(a), [], 'gfx942') != m.preprocess(str(b), [], 'gfx942')
