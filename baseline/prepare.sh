#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
git submodule update --init baseline/upstream
if [[ ! -d baseline/runtime/.git ]]; then
    git clone --quiet --local baseline/upstream baseline/runtime
fi
commit=135912a555a8606c01f55843c738cf8062319ed7
[[ "$(git -C baseline/runtime rev-parse HEAD)" = "$commit" ]]
patch="$PWD/baseline/compatibility.patch"
if ! git -C baseline/runtime apply --reverse --check "$patch" 2>/dev/null; then
    git -C baseline/runtime apply --check "$patch"
    git -C baseline/runtime apply "$patch"
fi
