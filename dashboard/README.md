# GEAK upstream contributions

This public dashboard tracks PR contributions by registered GitHub users in
vllm-project/vllm, sgl-project/sglang, sgl-project/sgl-amd-mono, ROCm/aiter, ROCm/FlyDSL, Inferact/amd-kernels
(the staging area for AMD kernels on top of AITER) and AMD-AGI/AKLR.
The main page lists each PR once and shows its primary author and registered co-authors.
The author filter matches either role.
Rows show the model name, kernel gain, model gain, and GitHub's submitted, merged
and updated timestamps in UTC. The merge timestamp appears only for merged PRs.
Registration makes the member's association with this dashboard public. The linked
PR provides the evidence for attributing a particular optimization to GEAK.

## Register your GitHub ID

Click **Register GitHub ID** and comment on the shared issue from your own account.
On a single line, enter just your GitHub login, with or without the leading `@`
(for example, `yueliu14`). [Open the registration issue](https://github.com/AMD-AGI/GEAK/issues/689).

A maintainer confirms team membership by adding a checked line such as
`- [x] @yueliu14` under **Confirmed members** in the issue description. GitHub
Actions rebuilds the dashboard when comments are added, edited or deleted, or when
the maintainer edits the checklist. The login must match the comment author's
GitHub account. Unchecking the entry or deleting the member's matching comments
withdraws that thread registration.

Previously approved individual issues keep their registrations while they carry
the `dashboard-member` label. Registrations in [members.json](members.json) also
carry over. Each account appears once across all registration sources.

## Submit a PR link

Click **Submit PR link**, enter the upstream URL once, and click **Submit PR**.
GitHub opens a new issue with the title and PR link already filled in. Click
**Create** on GitHub to submit it and trigger a scan. A submission issue can be
closed after creation and will still be included in future scans.

You can also comment with a URL in the [shared dashboard issue](https://github.com/AMD-AGI/GEAK/issues/689).
Both paths accept PRs targeting any branch of a tracked repository and deduplicate
the same PR. Expand a row to see its **Target branch**. The usual registered-author,
co-author and PR status rules apply. An authenticated client can submit in one call:

```sh
gh api --method POST repos/AMD-AGI/GEAK/issues/689/comments \
  -f body='https://github.com/AMD-AGI/AKLR/pull/221'
```

## Run locally

From the repository root, run:

```sh
python3 dashboard/scripts/build.py
```

Open `dashboard/dist/index.html` directly, or serve `dashboard/dist/` over HTTP.
The same snapshot is available in `dashboard/dist/data/prs.json`.
Use `--members /path/to/local-roster.json` to preview exactly the accounts in a local JSON array.
Set `GITHUB_TOKEN` when a roster exceeds GitHub's unauthenticated API quota.

## Collection and evidence

The collector checks the tracked repositories' creator listings and, when authenticated,
cross-checks each member's PR index using those repositories' IDs. It searches PR
descriptions for registered users and reads explicit contribution credits from the
description. Use a separate line for each role, for example:

```text
Primary author: @menghongtao
Co-authored-by: @yueliu14
```

The primary author defaults to the GitHub account that opened the PR. When the
description names a different primary author, the expanded row also identifies the
submitter. Co-author credits accept GitHub handles, public profile emails and GitHub
noreply addresses. Credits link to the PR description. Add a public PR URL to
[pr-links.json](pr-links.json) to check its description directly.

GitHub's merge timestamp gives the green Merged state. Open PRs use orange Submitted
or gray Draft according to GitHub's draft flag. Closing an unmerged PR removes it
from the next snapshot. Reopening it restores the corresponding open state.
After a complete scan succeeds, the entire snapshot is replaced.

Expand a row for UTC dates, the original PR link, benchmark highlights, the PR description
and a chronological review timeline. The timeline includes published review decisions,
inline comments and replies, and conversation comments by reviewers. Each record includes
evidence from the title, description and top-level comments by the opener or recorded co-authors.
The extractor recognizes common kernel and model names, inference/training stages,
benchmark sentences and scoped Markdown table rows. Unrecognized fields are shown as
**Not reported**. Missing model-level data is never estimated from a kernel speedup.
The model name comes from an explicit `Model:` line when one exists. Otherwise it is the
model named in the title and opening section. If none is named there, the extractor falls
back to the rest of the description, then to the comments, then to code such as a serve
command. Spellings of one model are merged, and a more specific name replaces its prefix,
so `GLM-5` and `GLM-5.2` show as `GLM-5.2`. Models mentioned only in later sections, such
as other networks checked for correctness, are not listed.
Gain ranges span cases of the same metric in one benchmark table. Expand a PR to see
the cases, metrics and source links. When paired baseline and optimized columns give
the same latency or throughput metric in the same units, the dashboard can calculate
speedup as baseline/optimized for latency or optimized/baseline for throughput.
These values are labeled **calculated speedup**.
The dashboard counts contributions and reports the authors' numbers. It does not run benchmarks.

Authors can make fields unambiguous by including any of these lines in the PR description
or a top-level comment (example format):

```text
Kernel: <operation or symbol>
Model: <model and variant>
Stage: <prefill, decode, training, etc.>
Kernel perf: <baseline → optimized, unit, GPU and workload>
Kernel gain: <relative change and benchmark conditions>
Model kernel: <model → kernel, and the execution path where it is used>
Model perf: <end-to-end throughput or latency, benchmark conditions>
Model gain: <end-to-end relative change and benchmark conditions>
```

## GitHub Pages

Select **GitHub Actions** under **Settings → Pages → Build and deployment**.
Pull requests that change the dashboard build a downloadable Pages artifact for review.
The upstream-dashboard workflow runs when a submission issue is opened or edited,
when the shared dashboard issue or a legacy registration label changes, on dashboard
changes on main, on manual dispatch from main, and at minute 17 of every sixth UTC hour. It reads public GitHub
metadata with the built-in token and publishes the generated site to the repository's
Pages root. Each scan rechecks PR states and reuses unchanged field extractions.
A successful deployment is served at [the GEAK Pages site](https://amd-agi.github.io/GEAK/).
Extractions refresh at least weekly even if the PR timestamp is unchanged.
A failed collection prevents deployment, preserving the last published snapshot.
