#!/usr/bin/env bash
# A second Mac's clone follows origin/main by itself.
#
# Installed by `scripts/dev/setup_air.sh` as a LaunchAgent that runs every five
# minutes. It never touches work in hand: the clone moves only when it is on
# `main` with nothing changed and can fast-forward; on a feature branch, or
# with edits not committed, it fetches (so `git status` says how far behind)
# and leaves the files alone. It never merges, never rebases, never pushes.
#
# The mini does NOT run this: its checkout is production and follows main
# through `scripts/pipeline/code_sync.py`, which tests the new code first.
#
#   follow_main.sh [REPO]    exit 0 always, one line on stdout saying what it did
set -u

REPO="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO" 2>/dev/null || {
  echo "follow-main: no folder $REPO"
  exit 0
}
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

git fetch --quiet --prune origin 2>/dev/null || {
  echo "$(stamp) fetch failed (offline?)"
  exit 0
}
branch="$(git symbolic-ref --short -q HEAD || true)"
if [ "$branch" != "main" ]; then
  echo "$(stamp) on '${branch:-a detached commit}': fetched, files left alone"
  exit 0
fi
if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
  echo "$(stamp) main has changes not committed: fetched, files left alone"
  exit 0
fi
before="$(git rev-parse HEAD)"
target="$(git rev-parse --verify -q origin/main || true)"
[ -n "$target" ] || {
  echo "$(stamp) origin has no main"
  exit 0
}
if [ "$before" = "$target" ]; then
  echo "$(stamp) up to date at ${before:0:7}"
  exit 0
fi
if ! git merge --ff-only --quiet origin/main 2>/dev/null; then
  echo "$(stamp) main here has commits origin does not: nothing moved (push them, or reset by hand)"
  exit 0
fi
echo "$(stamp) main ${before:0:7} -> ${target:0:7}"
# New dependencies arrive with the code: install them when the list changed.
if ! git diff --quiet "$before" "$target" -- pyproject.toml 2>/dev/null; then
  uv_bin="$(command -v uv || echo /opt/homebrew/bin/uv)"
  if [ -x "$uv_bin" ] && [ -x .venv/bin/python ]; then
    "$uv_bin" pip install --quiet --python .venv/bin/python -e ".[dev,ai]" 2>&1 | tail -2 ||
      echo "$(stamp) dependency install failed: run it by hand"
  fi
fi
exit 0
