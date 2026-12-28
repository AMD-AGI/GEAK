# Backend tables: a cache of one framework version (layer-contract §1, §2)

`knowledge/backends/<fw>/<BACKEND>.json` (`<fw>` = `vllm` | `sglang`) states, per op a framework backend runs, how
deployment facts become a template's `op_params`. Every table was read at ONE framework source commit
(`source.commit`) and is only a cache of that reading: the facts behind it are in the framework source, and the
table must be re-derivable from there for whatever version a task runs. The format, the rule language and `resolve`
are documented in the docstring of `tools/backend_table.py`.

## What a table holds

| key | what |
|---|---|
| `identify` | the layer / module / IR-op class names that select this table (how the draft finds it) |
| `source` | `{repo, commit, read_on}`: the checkout every `source` citation refers to |
| `ops.<op>.native_sources` | the files / symbols that do the work (they go into `native_sources.json`) |
| `ops.<op>.inputs` | the deployment facts the rules read (`how`: where to read each; `default` when not supplied) |
| `ops.<op>.derived`, `op_params` | rules (restricted Python expressions) from inputs to the template's parameters, each naming its `facts` |
| `ops.<op>.out_of_scope` | conditions under which the template does not apply, with the reason |
| `ops.<op>.facts` | each claim with `source` (`<file>:<a>-<b>` in the checkout at `source.commit`) and / or `external` (`<package> <version>:<file>:<a>-<b>`), a `status` (`source_read` < `one_model` < `multi_model`) and how it was `checked` |

## When the task runs another version

The draft compares each table it used with the frozen task's `meta.framework.src_commit`
(`draft_report.json` `version_mismatch`); a mismatched (or unknown) table marks every op_param it derived
`unverified`, and fit-params fits those stages first (`references/fit_params.md`). To see which tables still hold at
the checkout the task actually runs (read only, CPU, writes nothing):

    python3 -B $CONTRACT_TOOLS/backend_table.py recheck --framework <fw> --src <checkout> [--src-commit <sha>] \
        [--old-src <checkout at the tables' commit>] [--table <BACKEND>] [--json]

`<checkout>`: the vLLM repo root, or SGLang's `python/` root (`$FRAMEWORK_SRC`, the task's `source_roots`). Each
citation is re-located against its text at the table's commit (`git show` in the checkout's repository, or
`--old-src`): `ok`, `moved` (same lines, new place: reported), `changed` (the cited lines are gone), `stale` (file /
range missing), `unverifiable` (the old text is not available). A table is `current` only when the checkout is the
table's commit and nothing moved, changed or went stale; otherwise `needs_rederive` (exit 1), with the reasons.
`symbols_missing` is a warning (`native_sources` symbol texts are descriptive).

A table reported `needs_rederive` (or a `version_mismatch` in the draft) means: its rules are a hypothesis for
this version. For every op_param of a template stage that rests on it:
1. Read the facts the rule names at the installed version: open each cited file in the task's framework source
   (`moved`: the new range recheck printed; `changed` / `stale`: find the function / branch the claim is about by
   the `native_sources` symbol and the claim text; never search from `/`). External citations (aiter, triton
   kernels) are re-read in the installed package of that name.
2. Decide the value for this version from that source. Same: keep the table's value. Different (another rounding
   point, scale op, provider priority, tie rule, layout, new branch): give the value in the stage's
   `template.op_params` and say in the stage's `note` which fact changed, with `<file>:<a>-<b>@<commit>` of the
   installed source.
3. Confirm with the native check (§3, `native_check.json`) and fit-params; a fit that changes a table value is
   recorded in `table_delta.json`.

In a run you never edit `knowledge/` (a table, its `source.commit`, its numbers): the run's derivation lives in
`stages.json` (`op_params` + `note`), `run_aliases.json` and `table_delta.json`. Never change a value to make a check
pass without the source line that says so; a value that only fits is a `table_delta`, not a fact.

## Re-deriving a table (maintenance, outside a run)

When a framework version becomes the deployed one, the tables of that framework are re-derived in the GEAK tree
(a commit of its own; nothing here is judged or pinned):
1. `recheck --framework <fw> --src <new checkout>` lists what moved / changed; with `--old-src` when the new
   checkout's repository does not hold the tables' commit.
2. Per table: re-read every `facts[].source` at the new commit; update the citation (`moved` ranges as printed),
   re-state the claim if the code changed, re-read every `inputs[].how` and `out_of_scope` condition, update the
   rule that uses a changed fact (the `facts` list of each rule says which). A new code path (provider, env switch,
   layout) is a new fact + rule, never a silent default. Reset `status` to `source_read` for a claim whose code
   changed (captures confirm it again later) and set `source.commit` / `read_on`.
3. `python3 -B $CONTRACT_TOOLS/backend_table.py check --src <checkout>` (vLLM) / `--src-sglang <python root>`: every
   table valid, every citation inside its file, every template's `REQUIRED` keys covered; then `recheck` at the new
   commit reports the table `current`.
4. `contract_draft.py lint-recipes --framework <fw>` and the template tests
   (`skills/layer-direct/references/op_templates.md`) pass.
Numbers in a table (eps, format max, group size, tiles, rounding switches) change only together with the citation
that states them at the new commit.

## Knowledge derived with the tables (`tools/knowledge_recheck.py`, MKSLIM3-T3)

Three more caches are bound to a framework version; recheck them with the tables (read only, CPU, exit 1 on
`needs_rederive`; `unverified` = nothing failed but evidence is missing, the report says how to obtain it):

    python3 -B $CONTRACT_TOOLS/knowledge_recheck.py deploy-map --framework <fw> --src <checkout> [--old-src D]
    python3 -B $CONTRACT_TOOLS/knowledge_recheck.py recipes    --framework <fw> --src <checkout>
    python3 -B $CONTRACT_TOOLS/knowledge_recheck.py reference-sources --framework <fw> --root FRAMEWORK_SRC=<repo> \
        [--root VLLM_PKG=<pkg dir>] [--root FLYDSL_SRC=..] [--root SGL_AMD_MONO_SRC=..] [--root AITER_PKG=..]

- `knowledge/contract_recipes/deploy_map.json` `tables.<BACKEND>` (where each table input comes from: facts, config,
  env switches, framework defaults): `current` only when the table is, `provenance.tables.<BACKEND>.commit` is the
  table's commit and every env citation (`<file>:<line>@<commit>`) and `absent_source` default still reads the same.
  Re-derive with the table: update the rules of a changed input, then at a checkout OF THE NEW TABLE COMMIT
  `knowledge_recheck.py evidence --framework <fw> --src <checkout> --write` re-cites the env switches (a switch the
  framework does not name stays `unverified`: cite it from the package that reads it); then `lint-recipes`.
- `knowledge/contract_recipes/*.json`: a recipe naming tables inherits their verdict; a version-labelled recipe
  (`written_for`, e.g. the SGLang DeepSeek-V4 `*_sgl.json` set) is `needs_rederive` at any other commit: re-read the
  layer and its boundaries there and write the recipe for that version (a new id + `written_for`, or update this
  one with its tables). Neutral recipes (weight roles / boundaries only) report `neutral`.
- `knowledge/reference_sources.json` (layer-direct `reference_filter.py`): every path must exist under its root and a
  recorded `commit` must be the root's HEAD; a source without one carries `evidence: unverified ...`.
In a run none of these files is edited: a value that differs at the task's version goes into the stage's
`op_params` / `note` with `<file>:<a>-<b>@<commit>`, as above.
