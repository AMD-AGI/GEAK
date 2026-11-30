#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# lookup.sh NEW_CHECKOUT [LITERAL_QUERY]
set -euo pipefail
export GIT_TERMINAL_PROMPT=0
dest=${1:?usage: lookup.sh NEW_CHECKOUT [LITERAL_QUERY]}
test "$#" -le 2
here=$(cd "$(dirname "$0")" && pwd)
source "$here/source.conf"

# A module call owns its checkout. Git refuses to replace an existing nonempty tree.
git clone --quiet --no-tags --single-branch --branch "$KERNELWIKI_BRANCH" -- "$KERNELWIKI_REPO" "$dest"
cd "$dest"
if [[ -n ${KERNELWIKI_REVISION:-} ]]; then
    rev=$(git rev-parse --verify --end-of-options "${KERNELWIKI_REVISION}^{commit}")
    git merge-base --is-ancestor "$rev" HEAD || { echo "Revision is outside the selected branch" >&2; exit 1; }
    git checkout --quiet --detach "$rev"
fi
test -f AGENTS.md && test -f tools/agent/build_cards.py || { echo "Expected a KernelWiki lean checkout" >&2; exit 1; }
printf 'revision %s\nrouter %s/AGENTS.md\n' "$(git rev-parse HEAD)" "$PWD"
if [[ -n ${2:-} ]]; then
    # A lookup with zero matching pages is still a successful read.
    git grep --no-color -ilF -e "$2" -- AGENTS.md ':(glob)knowledge/**/*.md' || test "$?" -eq 1
fi
