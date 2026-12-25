"""mega_ab.py end to end on a tiny git task: the deliverable only is measured, and --brief is short and exact."""
import json
import os
import subprocess
import sys

AB = os.path.join(os.path.dirname(__file__), '..', 'mega_ab.py')
PERF = 'python3 -c "import pathlib; print(\'Perf: %s ms (m64)\' % pathlib.Path(\'k/ms.txt\').read_text().strip())"'


def git(d, *a):
    subprocess.run(['git', '-C', d, '-c', 'user.name=t', '-c', 'user.email=t@t', *a], check=True, capture_output=True)


def task(tmp):
    base = str(tmp / 'base')
    os.makedirs(base + '/k')
    open(base + '/k/ms.txt', 'w').write('2.0\n')
    open(base + '/note.txt', 'w').write('x\n')
    git(base, 'init', '-q')
    git(base, 'add', '-A')
    git(base, 'commit', '-qm', 'base')
    lane = str(tmp / 'lane')
    subprocess.run(['git', 'clone', '-q', base, lane], check=True)
    open(lane + '/k/ms.txt', 'w').write('1.0\n')
    open(lane + '/note.txt', 'w').write('dev file\n')
    git(lane, 'commit', '-qam', 'faster')
    rev = subprocess.run(['git', '-C', base, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    return base, lane, rev


def run(base, lane, rev, tmp, *extra):
    return subprocess.run([sys.executable, AB, '--cand-tree', lane, '--cand-head', 'HEAD', '--perf', PERF,
                           '--correct', 'true', '--pairs', '2', '--nulls', '1', '--scratch', str(tmp / 's'),
                           '--base-rev', rev, '--only', 'k/ms.txt', *extra],
                          cwd=base, capture_output=True, text=True, check=True).stdout


def test_json_measures_the_deliverable(tmp_path):
    base, lane, rev = task(tmp_path)
    lines = run(base, lane, rev, tmp_path).strip().split('\n')
    res = json.loads(lines[0])
    assert lines[1] == 'SUM %d' % (sum(ord(c) for c in lines[0]) % 1000000007)
    assert res['correctness'] == 'pass' and res['outside_deliverable'] == ['note.txt']
    assert [p['base_ms'] / p['cand_ms'] for p in res['pairs']] == [2.0, 2.0] and len(res['null_pairs']) == 1


def test_brief_is_a_few_lines(tmp_path):
    base, lane, rev = task(tmp_path)
    out = run(base, lane, rev, tmp_path, '--brief').strip().split('\n')
    assert out[0].endswith('correctness pass')
    assert out[1] == 'not measured (outside the deliverable): note.txt'
    assert out[2] == 'm64: 2.0000x over 2 pairs (min 2.0000)' and len(out) == 3


def test_launches_are_counted_on_both_trees(tmp_path):
    base, lane, rev = task(tmp_path)
    count = ('python3 -c "import pathlib; n = 13 if pathlib.Path(\'k/ms.txt\').read_text().startswith(\'2\') else 1; '
             'print(\'rank 0 M=64: %d kernels\' % n); print(\'rank 1 M=64: %d kernels\' % (n - 1))"')
    out = run(base, lane, rev, tmp_path, '--launch', count, '--brief').strip().split('\n')
    assert 'launches 64: cand 1 base 13' in out


def test_strict_failure_fails_the_head(tmp_path):
    base, lane, rev = task(tmp_path)
    strict = 'python3 -c "import pathlib, sys; sys.exit(pathlib.Path(\'k/ms.txt\').read_text().startswith(\'1\'))"'
    out = run(base, lane, rev, tmp_path, '--strict', strict, '--brief').strip().split('\n')
    assert out[0].endswith('correctness fail  strict fail') and not any(' over ' in x for x in out)


def test_task_commands_run_under_bash(tmp_path):
    base, lane, rev = task(tmp_path)
    env = tmp_path / 'env.sh'
    env.write_text('export MEGA_AB_ENV=1\n')
    perf = f'source {env} && [ "$MEGA_AB_ENV" = 1 ] && ' + PERF
    out = subprocess.run([sys.executable, AB, '--cand-tree', lane, '--cand-head', 'HEAD', '--perf', perf,
                          '--correct', f'source {env} && true', '--pairs', '2', '--nulls', '1',
                          '--scratch', str(tmp_path / 's'), '--base-rev', rev, '--only', 'k/ms.txt'],
                         cwd=base, capture_output=True, text=True, check=True).stdout
    res = json.loads(out.strip().split('\n')[0])
    assert res['correctness'] == 'pass' and not res['errors'] and len(res['pairs']) == 2, res
