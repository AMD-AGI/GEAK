"""Put the IR backend and the asm backend it imports (co2s, realcap) on sys.path.

ir_preprocess.sh / ir_verify.sh export the same PYTHONPATH; this lets
``pytest kernel_workflow/ir/backend/tests`` run from any directory.
"""
import os
import sys

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ASM_BACKEND = os.path.join(os.path.dirname(os.path.dirname(_BACKEND)), "asm", "backend")
for _path in (_ASM_BACKEND, _BACKEND):
    if _path not in sys.path:
        sys.path.insert(0, _path)
