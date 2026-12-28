# fit-params (layer-contract §5)

Folded from OLD `roles/layer_architect.md` §3a and the `contract_fit.py` docstring. Run-local: it writes only the
contract dir (`stages.json` `template.op_params` + `template.fit` record + `note`, `fit_params.json`,
`table_delta.json`), never `knowledge/`.

    python3 -B $CONTRACT_TOOLS/contract_tool.py fit-params --task $TASK/verdict/ut.snapshot --contract $W/contract \
        [--stages <ids>] [--all] [--hints <dir>] [--ar-probe <json>] [--dry-run] > $W/contract/fit_params.log 2>&1

(`contract_fit.py` has no command line of its own; `contract_tool.py fit-params --help` lists every flag.)

When to run (`FIT_PARAMS`):
- `auto` (default): after a check-refs over all steps; fits only the template stages a covering check fails on (or no
  check passes for), plus an `@allreduce.round` whose all-reduce evidence decisively names the other rounding. A
  stage whose checks pass keeps its op_params even under a version mismatch (`skipped_refs_pass`, a warning).
  After a fitted stage changed, the covering checks of each skipped stage re-run once (`recheck`).
- `all` (`--all`): every template stage, also the passing ones.
- `off`: never; check table-derived op_params against the source yourself.

Per template stage it evaluates the template's declared `CANDIDATES` (plus the table's and the current value) with
check-refs' own capture, checks, tol, steps and ranks; selects bit-exact first, then the smallest err / tol, ties to
the table; a final check-refs must pass, else `stages.json` is restored byte for byte (`CONTRACT_FIT: FAIL`: read
`fit_params.json` `problems` and fix the reference). Per stage outcome: `confirmed`, `changed`, `unbound` (your
reference reads none of its switches: bind them through `_OP`), `not_observable`, `reference_not_runnable`,
`no_check`, `uncovered`, `skipped_refs_pass`.

All-reduce evidence: check-refs records per all-reduce stage how many captured elements equal the truncated vs the
round-to-nearest-even sum. It is decisive only when the reference bias it implies is near zero under exactly one
rounding (`implied_bias`); otherwise it is `inconclusive` (`bias-confounded`) and changes nothing. The summation order
(`allreduce.order`) is fitted only from a run-provided probe (`--ar-probe`), never guessed.

`UNCOVERED`: no template switch reproduces the stage within tol on this framework version. Never widen a tol, drop a
case or pick steps. Read the source and either give `op_params` directly (reason in `note`) or drop the request with
`template_skip: "fit fails: <what>"`, model the behaviour in your reference, and run fit-params once more. Hints
(`--hints`, opt-in): earlier runs' table deltas as extra candidates, judged by the same rule; never under
`knowledge/`.
