"""scripts/mega_cards.py: a mode=mega run sees only the mega cards and method cards measured on its GPU."""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
WF = os.path.join(HERE, '..', '..')


def listing(gfx, tmp_path):
    out = tmp_path / f'{gfx}.md'
    subprocess.run([sys.executable, os.path.join(WF, 'scripts', 'mega_cards.py'), '--gfx', gfx, '--out', str(out),
                    '--learned', os.path.join(WF, 'knowledge', 'learned'),
                    '--cards', os.path.join(WF, '..', 'perf_knowledge', 'optimization', 'multi_gpu_fusion')], check=True)
    return out.read_text()


def test_filtered_by_gpu(tmp_path):
    a, b = listing('gfx942', tmp_path), listing('gfx950', tmp_path)
    barrier950 = 'in-a-one-launch-block-every-grid-barrier-is-a-regression'
    fences942 = 'on-mi300x-a-grid-barrier-costs-its-fences-not-its-sync'
    assert fences942 in a and barrier950 not in a
    assert barrier950 in b and fences942 not in b
    assert 'mega-moe-gfx950' not in a and 'when_to_fuse.md' in a      # method cards tagged with both GPUs stay
    assert 'mega_moe' in a and '-method-' not in a                     # only mega_* learned cards


def test_other_operators_designs_are_listed_and_copied(tmp_path):
    store = tmp_path / 'kb'
    for name, direction, sp in [('op_a', 'mega-1-launch', 1.4), ('op_a', 'mega-1-launch', 1.2), ('op_b', 'mega-3-launch', 1.6),
                                ('me', 'mega-1-launch', 1.5)]:
        d = store / 'gfx942' / 'cls' / f'{name}__mega__gfx942' / f'e{sp}'
        d.mkdir(parents=True)
        (d / 'meta.yaml').write_text(f'language: mega\nkernel_name: {name}\ndirection: {direction}\nmetric:\n  speedup: {sp}\n')
        (d / 'patch.diff').write_text(f'{name} {sp}')
    out = tmp_path / 'run' / 'knowledge.md'
    out.parent.mkdir()
    subprocess.run([sys.executable, os.path.join(WF, 'scripts', 'mega_cards.py'), '--gfx', 'gfx942', '--out', str(out),
                    '--store', str(store), '--kernel', 'me'], check=True)
    text = out.read_text()
    assert 'op_a · mega-1-launch · 1.400x' in text and '1.200x' not in text and 'op_b · mega-3-launch' in text
    assert 'me · ' not in text                                   # this operator's own versions are seed lanes instead
    assert (tmp_path / 'run' / 'designs' / 'op_a__mega-1-launch' / 'patch.diff').read_text() == 'op_a 1.4'
    assert str(store) not in text                                # the run reads only its own directory


def test_cards_go_to_their_own_file(tmp_path):
    out, cards = tmp_path / 'knowledge.md', tmp_path / 'cards.md'
    subprocess.run([sys.executable, os.path.join(WF, 'scripts', 'mega_cards.py'), '--gfx', 'gfx942', '--out', str(out),
                    '--cards-out', str(cards), '--learned', os.path.join(WF, 'knowledge', 'learned'),
                    '--cards', os.path.join(WF, '..', 'perf_knowledge', 'optimization', 'multi_gpu_fusion')], check=True)
    assert 'Verified designs' in out.read_text() and 'Learned cards' not in out.read_text()
    assert 'Learned cards' in cards.read_text() and 'when_to_fuse.md' in cards.read_text()
