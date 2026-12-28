---
geak_usage: 2
arbor:
  task: arbor.engine_task/1
  start: [python3, "{root}/interface/integrations/arbor/run.py", --task, "{task}"]
  check: [python3, "{root}/interface/integrations/arbor/run.py", --check, --task, "{task}"]
  env: {cli: CLAUDE_BIN, env_file: WORKLOAD_AGENT_ENV_FILE, model: WORKLOAD_AGENT_MODEL, runner: WORKLOAD_AGENT_RUNNER}
  agent_env: [ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, ANTHROPIC_BASE_URL, ANTHROPIC_CUSTOM_HEADERS,
    ANTHROPIC_DEFAULT_HAIKU_MODEL, ANTHROPIC_DEFAULT_OPUS_MODEL, ANTHROPIC_DEFAULT_SONNET_MODEL,
    OPENAI_API_KEY, OPENAI_BASE_URL]
  inputs: [guidance, ruler, packages]
  snapshot: component.snapshot/1
  extensions: [packages/1]
---

# Running GEAK inside another host

A host that schedules optimization work can run GEAK as one component. It gives GEAK a
task, a slot and a deadline, and takes back snapshots of admitted candidates. For direct
use with a coding agent, start at [geakx/SKILL.md](../geakx/SKILL.md) instead: nothing here
changes it.

| Part | What it does |
| --- | --- |
| [component.py](component.py) | The Adapter: renders the prompt, runs or resumes Brain, holds the deadline, reports how the run ended |
| [snapshot.py](snapshot.py) | Publishes one admitted candidate; Brain calls it |
| [config.schema.json](config.schema.json) | The Adapter's config, the only input format it reads |
| [integrations/arbor](integrations/arbor/README.md) | Turns Arbor's task file into that config. The front matter above declares it to Arbor |
| [integrations/hyperloom](integrations/hyperloom/README.md) | Maps a Hyperloom branch spec onto that config |

The Adapter runs where the host starts it and never calls Docker.

## Run files

Everything is in the config's `session` directory:

| File | Written by | When |
| --- | --- | --- |
| `prompt.md` | Adapter | Always |
| `focus.md` | Adapter | With directions: the first five, one line each, as an external optimization mode |
| `directions.md` | Adapter | With directions: every one, with its plan, dependencies and sources |
| `baseline.json` | Adapter | Once, before Brain first starts: the launch and the state around the workspace |
| `work/` | Brain | `BRIEF.md`, `STATE.md`, plans, reports, `SUMMARY.md` |
| `runner.log` | Runner | Agent output |
| `keeps/` | `snapshot.py` | One directory per admitted candidate, and `LATEST` |
| `component_exit.json` | Adapter | Before exit 0 |
| `component_refused.json` | Adapter | Before exit 2 |

## Exit codes

| Code | Meaning | What the host does |
| --- | --- | --- |
| 0 | The run ended. `component_exit.json` says why: `done` or `deadline` | Read `keeps/LATEST` |
| 2 | The config or the slot cannot run GEAK. `component_refused.json` lists the reasons | Do not retry |
| other | The run failed | It may start the same command again: Brain resumes from `work/STATE.md` and the deadline stays |

Neither an exit code nor `SUMMARY.md` proves a gain. The host measures each candidate itself.

## Snapshots

```text
keeps/
  LATEST               0002
  0002/
    keep.json          component.snapshot/1: number, previous, root, parent, commit, change, evidence, tables, extensions
    change.patch       workspace: parent -> commit
    served.patch       workspace: root -> commit
    config.json        server_flags, server_env
    tables/<VAR>/      every tuning file the launch names
    packages.json      packages/1, when the host selected it
    packages/<n>.patch package: prepared base -> admitted commit
```

The launch file named by the config is left out of the patches; its content is `config.json`.
Package patches are cumulative, so the latest snapshot is complete by itself. A package
back at its base has no patch. `parent` is the workspace commit of the previous snapshot.

`snapshot.py` refuses, and publishes nothing, when:

- a tree has uncommitted or new untracked files and no admitted commit is named
- the launch replaces a table list the host gave instead of appending to it, or names a missing file
- the launch loads code from a path outside the delivered trees
- the candidate depends on a package the host did not supply, or a guarded tree changed

After a crash the Adapter moves complete but unpublished directories to `keeps/.unpublished/`.
It never promotes them.

## Prompt template

The Adapter fills this block. A line whose value is absent is left out; a section whose
first line has no value is left out with the lines under it.

```prompt
Follow {geak_root}/geakx/SKILL.md. Remain Brain throughout this run.
Work in {work}. Keep BRIEF.md, STATE.md and SUMMARY.md there.
{resume}
TASK        {order}
            {serving}
            {objective}
RESOURCES   {resources}
            Stop by {deadline}. Include E2E verification and delivery in this window.
            Save progress in STATE.md before stopping.
SCOPE       Edit {editable} only.
            Change server flags and environment in {launch}.
            Keep the model, TP, image, workload and quality criteria fixed.
            {constraints}
MEASUREMENT {measurement}
            {measurement_notes}
            Screen ideas with faster tests if useful. Claim an E2E gain only from these.
NOTES       {notes}
PROFILE     {profile}
FINDINGS    {findings}
GUIDANCE    {guidance}
            Read {directions} for plans, dependencies and approved sources.
            Record the mode path in BRIEF.md and the guidance used in each PLAN.md.
DELIVERY    For each candidate admitted by Evaluate, pin its workspace and package commits,
            launch settings and tuning files together. On that state run:
            python3 {geak_root}/interface/snapshot.py --config {config} --change "<what changed>" --evidence <Evaluate report>
            Deliver overlays as reproducible source changes. Never publish unjudged edits.
            Append new tuning files to a table list the host gave; do not replace it.
            {package_delivery}
            {no_packages}
            In {work}/SUMMARY.md, list what you tried, snapshot numbers, evidence and open work.
            Put an image or dependency change under "Not delivered".
            {cite}
```
