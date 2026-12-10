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
