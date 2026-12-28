# GEAK as a Hyperloom branch

This package declares GEAK to Hyperloom's multi-branch mode (MB). Install it into the
environment that runs Hyperloom, then name a GEAK checkout as a branch's agent source:

```bash
pip install ./interface/integrations/hyperloom
```

`geak_hyperloom/adapter.py` maps MB's `AgentSpec` onto the config
[interface/config.schema.json](../../config.schema.json) defines, and the checkout
validates it before MB starts anything.

| From MB | In the GEAK config |
| --- | --- |
| `root`, `deadline` | `component.root`, `component.deadline` |
| `plan`, `knowledge` | `component.plan`, `component.notes` |
| `served_args`, `served_envs` | `server_flags`, `server_env`, written to the session's `launch.json` |
| `client`, `metric_file`, `metric_field` | `measurement.bench_command`, `measurement.bench_read` |

MB imports one worktree per snapshot, so `packages/1` is not selected. GEAK refuses to
publish a candidate after `aiter`, `mori` or `amd_kernels` changed where the image installs it.

MB's dossier pass is refused: GEAK writes no map. Give the session a map made elsewhere, or
let the adapter generate one from the root's profile.

`tests/` needs Hyperloom importable and is skipped without it.
