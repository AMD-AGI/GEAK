#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# publish.sh WIKI_CHECKOUT: validate and publish the prepared knowledge commit(s).
set -euo pipefail
export GIT_TERMINAL_PROMPT=0
cd "${1:?usage: publish.sh WIKI_CHECKOUT}"
cd "$(git rev-parse --show-toplevel)"
branch=$(git symbolic-ref --quiet --short HEAD) || { echo "Pinned lookup is read-only. Open the write branch in a separate checkout." >&2; exit 1; }
upstream=$(git rev-parse --symbolic-full-name '@{upstream}')
[[ $upstream == "refs/remotes/origin/$branch" ]] || { echo "Expected a branch tracking its matching origin branch" >&2; exit 1; }
status=$(git status --porcelain)
[[ -z $status ]] || { echo "Commit the intended Wiki edits before publishing" >&2; exit 1; }
head=$(git rev-parse HEAD)
ref="refs/heads/$branch"
git fetch --quiet --no-tags origin "$ref"
remote=$(git rev-parse FETCH_HEAD)
if git merge-base --is-ancestor "$head" "$remote"; then
    printf 'already present %s %s\n' "$branch" "$head"
    exit 0
fi
git merge-base --is-ancestor "$remote" "$head" || { echo "Concurrent Wiki update. Reconcile with FETCH_HEAD, regenerate and validate." >&2; exit 1; }
git diff --quiet "$remote" "$head" -- . ':(exclude)knowledge/**' ':(exclude)AGENTS.md' || {
    echo "Knowledge publication includes changes outside knowledge/ or AGENTS.md" >&2; exit 1
}
git diff --check "$remote" "$head"
python3 tools/agent/lint.py
git push --porcelain origin "$head:$ref"
printf 'published %s %s\n' "$branch" "$head"
