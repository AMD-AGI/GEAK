"""mega_kb.py: a stored version drops dead-knob branches only where the preprocessed code shows nothing else changed."""
import json
import os
import shutil
import subprocess
import sys

KB = os.path.join(os.path.dirname(__file__), '..', 'mega_kb.py')


def run(*a):
    return json.loads(subprocess.run([sys.executable, KB, *a], capture_output=True, text=True, check=True).stdout)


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


def test_clean_a_patch_on_a_case(tmp_path):
    case = tmp_path / 'case'
    (case / 'kernel_src').mkdir(parents=True)
    (case / 'kernel_src' / 'k.hip').write_text('void k() { base(); }\n')
    (case / 'kernel_src' / 'build.py').write_text('FLAGS = ["-DSS2=1"]\n')
    git = lambda *x, cwd=case: subprocess.run(['git', *x], cwd=cwd, check=True, capture_output=True)
    git('init', '-q'), git('add', '-A'), git('-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'stock')
    work = tmp_path / 'work'
    shutil.copytree(case, work)
    (work / 'kernel_src' / 'k.hip').write_text('\n'.join([
        '#ifndef XK', '#define XK 0', '#endif', '#ifndef SS2', '#define SS2 0', '#endif', 'void k() {',
        '#if XK', '  dev_arm();', '#else', '  fast();', '#endif', '#if SS2', '  two();', '#endif', '}', '']))
    patch = tmp_path / 'p.diff'
    patch.write_bytes(subprocess.run(['git', 'diff'], cwd=work, check=True, capture_output=True).stdout)
    out = tmp_path / 'p.clean.diff'
    r = run('clean', '--case', str(case), '--gfx', 'gfx942', '--patch', str(patch), '--out', str(out))
    if shutil.which('cpp') is None:
        assert not r['written'] and not out.exists(), 'without cpp nothing can be shown equal, so nothing is pruned'
        return
    assert r['written'] and r['pruned'] == {'kernel_src/k.hip': [17, 13]}
    text = out.read_text()
    assert 'dev_arm' not in text and 'fast();' in text and '#if SS2' in text, 'the knob the build sets is kept'
    assert subprocess.run(['git', 'apply', '--check', str(out)], cwd=case).returncode == 0, 'the cleaned patch applies'
    plain = tmp_path / 'plain.diff'
    plain.write_text('diff --git a/kernel_src/build.py b/kernel_src/build.py\n--- a/kernel_src/build.py\n'
                     '+++ b/kernel_src/build.py\n@@ -1 +1 @@\n-FLAGS = ["-DSS2=1"]\n+FLAGS = ["-DSS2=1", "-O3"]\n')
    r2 = run('clean', '--case', str(case), '--gfx', 'gfx942', '--patch', str(plain), '--out', str(tmp_path / 'x.diff'))
    assert not r2['written'] and r2['reason'] == 'nothing_pruned'
