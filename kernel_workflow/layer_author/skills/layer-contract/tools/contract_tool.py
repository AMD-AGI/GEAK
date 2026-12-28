#!/usr/bin/env python3
"""contract_tool.py -- the architect's Contract tools (method, unpinned). The verdict is never here.

  inspect        --task T                       what the capture holds (steps, boundaries, weights, regime)
  draft          --task T [--out C] ...         recipe + backend-table draft of stages.json / ref_stages.py
  identify       ...                            run-local re-identification of what the draft could not map
  native-sources --contract C                   lint native_sources.json
  fit-params     --task T --contract C ...      fit the template stages' op_params from the capture (V2)
  stage-io-cost  --task T --contract C          wall seconds of every STAGE_IO inputs + ref (record)
  check-refs     --task T --contract C          the method copy of check-refs (advisory self-check, CPU)
  dry            --work W --task T [--gpu-ids]  the JUDGE's computation on your live files:
                                                python3 -B LA/judge/cold_verify.py dry contract (never a verdict)

calibrate / finish are the judge's (``cold_verify.py dry|verify contract``): refused here. Every subcommand but
``dry`` runs ``contract_stage.py`` (OLD contract_stage, ported for the Module A task layout) of this directory; use
the task SNAPSHOT (<task>/verdict/ut.snapshot) as --task. Exit codes are those of the delegated command.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LA = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))      # tools -> layer-contract -> skills -> layer_author
COLD_VERIFY = os.path.join(LA, "judge", "cold_verify.py")
DELEGATED = ("inspect", "draft", "identify", "native-sources", "fit-params", "stage-io-cost", "check-refs")
REFUSED = {"calibrate": "calibrate is the judge's (tol_rule.calibrate inside cold_verify)",
           "finish": "finish is the judge's (contract_finish inside cold_verify)",
           "running-jobs": "no job markers: the cold verify ignores process state",
           "budget": "budget hints are retired (S-8)"}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd in REFUSED:
        print(f"contract_tool: {cmd} refused: {REFUSED[cmd]}; self-check with `contract_tool.py dry --work W --task T`")
        return 2
    if cmd == "dry":
        return subprocess.call([sys.executable, "-B", COLD_VERIFY, "dry", "contract"] + rest,
                               env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    if cmd not in DELEGATED:
        print(f"contract_tool: unknown subcommand {cmd!r}; one of {', '.join(DELEGATED + ('dry',))}")
        return 2
    return subprocess.call([sys.executable, "-B", os.path.join(HERE, "contract_stage.py"), cmd] + rest,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


if __name__ == "__main__":
    sys.exit(main())
