---
name: kb-upload
description: After a campaign ends, pack its best admitted result into a self-contained bundle and upload it to the GEAK KB under a fixed key so others can reproduce it on the same image.
---

# KB upload

Run once at handoff, after Brain stops. Upload only the current verified candidate,
the one Evaluate admitted over the reference. A rejected or unverified candidate is
never published. If no candidate was admitted, skip the upload and say so.

## Key

```
geak_v5_{workload}_{docker_image}_{framework}_{harness}_{config}
```

`kb_upload.py` builds the key from `kb.json`, so the same deployment always maps
to the same key. `config` is `tp<N>-ep<N>-dp<N>-conc<N>`, followed by any other
deployment knobs in alphabetical order, for example `mtp3`. The script lower-cases
each field and turns characters outside `[a-z0-9.-]` into `-`.
The store requires a scheme prefix, so the canonical id is `geak:<key>`.

## Bundle

Build a fresh directory. Copy real files into it, not symlinks.

| Path | Content |
| --- | --- |
| `kb.json` | `workload`, `docker_image` (tag) and `image_digest`, `framework`, `harness` (e.g. `agentx`), `config{tp,ep,dp,conc,...}`, `model`, `baseline_tok_s`, `best_tok_s`, the quality result (e.g. GSM8K for both arms) and the GEAK commit |
| `REPRODUCE.md` | Exact steps: `docker run` on the pinned image, mounts, environment, server command, client command, and the expected throughput and quality |
| `launch/` | Effective server argv and env and the client command for the best arm, copied from its receipts |
| `overlay/` | Applyback's `overlay/` together with `applied.json` and `shadow_check.json` |
| `patches/` | `git diff` of each source edit against the image's tree, named after the repo and base commit |
| `tables/` | Tuned tables and configs referenced by the launch environment |
| `evidence/` | Small receipts: `ab.json`, `bench_summary.json`, quality results, `result.json` |

Everything that `REPRODUCE.md` or `launch/` references must resolve inside the bundle
through `$BUNDLE`. Rewrite container or host paths accordingly. Do not include model
weights, traces, captures, caches or credentials.

## Upload and check

```bash
S=geakx/stages/publish/kb-upload/kb_upload.py
python3 $S upload --bundle $BUNDLE            # dry run: prints key, session and size
python3 $S upload --bundle $BUNDLE --apply
python3 $S fetch --key <key> --out <fresh dir>
```

The session id is derived from the bundle's hash, so uploading the same bundle again
replaces that session instead of adding a new one. The script promotes the new session
to champion only when its `best_tok_s` beats the existing champion under the key.
Finish by fetching into a fresh directory and comparing the result with the bundle.
Report the key, the session id and whether the new session became champion.
