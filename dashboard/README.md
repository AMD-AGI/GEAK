# GEAK upstream contributions

This public dashboard tracks PR contributions by registered GitHub users in
vllm-project/vllm, sgl-project/sglang, sgl-project/sgl-amd-mono, lightseekorg/tokenspeed, ROCm/ATOM, ROCm/aiter,
ROCm/FlyDSL, Inferact/amd-kernels (the staging area for AMD kernels on top of AITER) and AMD-AGI/AKLR.
The top of the page shows the overall status, a summary of the last 7 days (PRs submitted or merged,
merged PRs, PRs submitted this week that are still open, and the best end-to-end gain; whole UTC days, so it
matches the date filter from the week's first day), and separate totals for community projects and AKLR.
The main page lists each PR once, largest reported end-to-end uplift first, and shows its primary
author and registered co-authors. PRs without an end-to-end result follow, most recently updated first.
The author filter matches either role. Repository, author and status filters each accept several values.
The status dropdown matches the status cards and defaults to All PRs. The date range is whole UTC days,
inclusive: Merged keeps PRs merged in it, Submitted keeps PRs submitted in it, and All PRs keeps
PRs submitted or merged in it.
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
An LLM reads each PR, so set `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY` (or `ANTHROPIC_AUTH_TOKEN`,
plus `ANTHROPIC_CUSTOM_HEADERS` if the gateway needs them). `DASHBOARD_LLM_MODEL` picks the model.
Pass `--no-llm` to preview without credentials; PRs missing from `--cache` then show no results.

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

Members listed in [geak-mention-required.json](geak-mention-required.json) also do non-GEAK upstream
work, so their PRs count only when the description or a top-level comment by the opener or a recorded
co-author names GEAK (for example `Kernels generated by GEAK.`). A reviewer's mention does not count.
The rule applies when every registered author and co-author of the PR is on that list; a credited
registered member who is not on it counts the PR as before. Private records follow the same rule,
using their description.

GitHub's merge timestamp gives the green Merged state. Open PRs that are ready for review
are orange Submitted. Drafts are not counted: a draft appears once it is marked ready for review.
Closing an unmerged PR removes it from the next snapshot. Reopening it restores it.
After a complete scan succeeds, the entire snapshot is replaced.

## Add a private PR

The collector cannot read PRs in private repositories, such as Inferact's. Describe one in a
record instead: click **Submit PR link**, then **Insert private PR template**, fill it in and
click **Submit PR**. The template is an array: add more records to it to submit several PRs in
one issue (up to GitHub's 65,536-character issue body). GitHub opens a prefilled `[Dashboard PR]`
issue; click **Create**. Records too long to prefill are copied to the clipboard instead, to paste
as the issue body. Each record is checked on its own. Only a
registered member who is a record's author or co-author can submit it, from their own account, or a
maintainer of this repository (GitHub's `OWNER`, `MEMBER` or `COLLABORATOR` association) on the author's
behalf. The author still has to be registered.
To update the record, submit it again or edit the issue body; the latest version of each PR URL
wins. Maintainers can also add records to [private-prs.json](private-prs.json), which override
submitted ones (it is normally empty):

```json
[
  {
    "url": "https://github.com/Inferact/moo/pull/73",
    "title": "PR title",
    "author": "github-login",
    "co_authors": ["github-login"],
    "state": "merged",
    "created_at": "2026-12-01T08:00:00Z",
    "merged_at": "2026-12-05T08:00:00Z",
    "updated_at": "2026-12-05T08:00:00Z",
    "base_branch": "main",
    "description": "PR description in Markdown, including the benchmark results"
  }
]
```

`state` is `merged` or `submitted` (open and ready for review; GitHub's `open` also works). Drafts are not counted; `merged_at` is only for merged PRs.
Times are UTC. `co_authors`, `updated_at` and `models` are optional; `models`, e.g. `["MiniMax-M4"]`,
sets the model names instead of the LLM's reading of the description. `updated_at` defaults to the merge
or submit time. The usual rules apply: a registered author or co-author, and the LLM reads the
description for models, kernels and gains. Everything in the record is published on the public
dashboard, so include only what may be made public. The row links to the PR, which only people
with access to the repository can open, and names that repository after the PR number.
Inferact/moo appears as Inferact/vllm and Inferact/amd-kernels-day0 as vllm(amd-kernels)
(`PRIVATE_REPO_NAMES` in the build script); the links keep the real repository.

Expand a row for UTC dates, the original PR link, benchmark results, the PR description
and a chronological review timeline. The timeline includes published review decisions,
inline comments and replies, and conversation comments by reviewers.

An LLM reads the title, the description and top-level comments by the opener or recorded
co-authors. It records the models, kernels and stages, and every measured kernel-level and
end-to-end result with its metric, relative change, absolute values, benchmark conditions
and a verbatim quote. A result is kept only when the quote's numbers appear in the cited
source. The expanded row shows one tile per metric family the PR reports (token throughput,
interactivity, TPOT, TTFT, latency…), best measurement first, with every measurement listed.
Every result is shown in one direction, larger is better. Kernel results read as a speedup
(`1.28×`, baseline/optimized time). End-to-end results read as a percent gain over baseline
(`13.5%`): optimized/baseline − 1 for throughput or interactivity, baseline/optimized − 1 for
latency, TTFT or TPOT, so a 50% latency cut and a 2× throughput both read as 100%. A regression
shows below `1.00×` or below `0%`. The author's original figure is kept next to each result.
The largest end-to-end gain is the PR's **E2E uplift** and ranks the list.
A PR is read again only when it changes or the model changes.
The dashboard counts contributions and reports the authors' numbers. It does not run benchmarks.

Authors can make fields unambiguous by including any of these lines in the PR description
or a top-level comment. The LLM gives them precedence:

```text
Kernel: <operation or symbol>
Model: <model and variant>
Stage: <prefill, decode, training, etc.>
Kernel gain: <relative change, baseline → optimized, GPU and workload>
Model gain: <end-to-end metric, relative change, baseline → optimized and benchmark conditions>
```

## GitHub Pages

Select **GitHub Actions** under **Settings → Pages → Build and deployment**.
Pull requests that change the dashboard build a downloadable Pages artifact for review.
The upstream-dashboard workflow runs when a submission issue is opened or edited,
when the shared dashboard issue or a legacy registration label changes, on dashboard
changes on main, on manual dispatch from main, and at minute 17 of every sixth UTC hour. It reads public GitHub
metadata with the built-in token, reads new or changed PRs with the LLM through the
`LITELLM_BASE_URL` and `LITELLM_API_KEY` secrets, and publishes the generated site to the
repository's Pages root. Each scan rechecks PR states and reuses unchanged readings.
Set the `DASHBOARD_LLM_MODEL` variable to change the model.
The LiteLLM proxy is only reachable inside AMD's network, so the build job runs on a
self-hosted runner registered to this repository with the single label `geak-dashboard`
(no default labels, so other self-hosted jobs never land on it). Pull requests from forks
build on a GitHub-hosted runner without secrets and with `--no-llm`. Deployment to Pages
runs on a GitHub-hosted runner.
A successful deployment is served at [the GEAK Pages site](https://amd-agi.github.io/GEAK/).
A failed collection prevents deployment, preserving the last published snapshot.
