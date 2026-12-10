# Region UT input (mode=mega, `region_ut`)

A caller (KernelFusion, the e2e kernel track) passes its UT task dir as it is: the operator, its baseline, its
cases and its own correctness and timing. The UT is fixed by the caller. Read it; never edit, wrap or weaken it.

Read what the dir states (README, meta/config files, the runner, its `--help`), and run nothing that needs a GPU.
Return:

- `task`: one paragraph a lane author can work from, in the UT's own words and numbers:
  - the operator and what one call computes;
  - the exact command(s) that run correctness and timing from the task dir, and the GPU count they need;
  - the editable files (the UT's candidate/bind list) and the files that must not change;
  - every case, its tolerance and how the UT reports pass/fail and time per case (the exact output line);
  - any environment the UT sets up itself (paths, env vars) that a candidate run must keep.
- `target_guards`: the case(s) to speed up: the UT's declared target, else its heaviest decode-size case.
- `regression_floor_by_guard`: every other timed case at 0.98 unless the UT states another floor.

If the dir does not say something, write that it does not; do not guess a number. Benchmark then runs the UT on
the baseline and stops Setup when the description does not match what the UT does.
