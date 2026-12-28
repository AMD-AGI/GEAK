#!/usr/bin/env bash
# All native task methods use the optimize slot's single UT reader. A frozen layer task's unittest.py runs
# mk_ut/rank_exec.py, which prints `CORRECTNESS: PASS` and `GEAK_GEOMEAN_SPEEDUP <x>` (space form, U-R1).
exec bash "$(dirname "${BASH_SOURCE[0]}")/../measure.sh"
