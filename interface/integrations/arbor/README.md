# GEAK in an Arbor Worker

Arbor reads the `arbor` block of [geak_usage.md](../../geak_usage.md), writes a task
file, `arbor.engine_task/1`, and runs the declared command in the Worker's slot.
[run.py](run.py) turns that file into the GEAK config beside it and starts the Adapter. It
imports nothing of Arbor's, and Arbor never reads the config.

In the campaign config, `engine.root` is this checkout and `engine.manifest` is
`interface/geak_usage.md`. `engine.env` takes the names the declaration lists:

| Name | What it sets |
| --- | --- |
| `cli` | The path of the `claude` executable in the slot |
| `env_file` | The path, in the slot, of a file with other credentials for the agent, used instead of the ones below |
| `model` | The model Brain runs on |
| `runner` | Another runner of `geakx/runners/` in place of `claude` |

Brain reaches its model with the credentials Arbor's own agents use: the declaration lists the variables
(`agent_env`), and Arbor gives the slot the ones it has, by name. Nothing has to be prepared. An agent that is logged
in through a file (`~/.claude/.credentials.json`) has no such variable: mount the file in the slot, or set `env_file`.

Check a task file without starting Brain:

```bash
python3 interface/integrations/arbor/run.py --check --task "$RUN/task.json"
```

## Test

`python -m pytest interface/integrations/arbor` with an Arbor checkout on `PYTHONPATH` runs a whole order: Arbor's worker, this
converter, the Adapter with the stub runner, the snapshot and Arbor's reader. Without Arbor it is skipped.
