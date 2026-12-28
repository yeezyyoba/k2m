#!/usr/bin/env bash
# From finished files to a merged pull request, in one command.
#
#   bash scripts/ship.sh .k2m/ship/my-plan.sh
#
# Tests, commits, pushes, opens the pull request, waits for CI and merges. You run
# it, with your own git identity, so the commits are yours alone.
#
# A plan is a small bash file:
#
#   branch="fix-something"            # created from origin/main if it does not exist
#   title="Fix something"             # of the pull request
#   commits() {
#     commit "fix: the thing" src/k2m/thing.py tests/test_thing.py
#     commit "docs: the thing" docs/thing.md
#   }
#
# It can be run again after a failure: commits that are already made are skipped.
# Opening and merging the pull request needs GitHub's `gh` (brew install gh, then
# gh auth login). Without it, the script stops after the push and prints the link.
set -euo pipefail
cd "$(dirname "$0")/.."

stop() {
  echo "✗ $1" >&2
  exit 1
}
say() { echo "── $1"; }

commit() { # commit "message" file...
  local message=$1
  shift
  git add -- "$@"
  if git diff --cached --quiet; then
    echo "   already committed: $message"
  else
    git commit --quiet -m "$message"
    echo "✓ $message"
  fi
}

[ -f "${1:-}" ] || stop "give the plan to ship, for example: bash scripts/ship.sh .k2m/ship/plan.sh"
branch="" title=""
# shellcheck disable=SC1090
source "$1"
[ -n "$branch" ] && [ -n "$title" ] || stop "$1 must set branch and title"
[ "$branch" != "main" ] || stop "main only changes through pull requests"
git diff --cached --quiet || stop "something is already staged; commit it or run: git reset"

say "branch $branch"
git fetch --quiet origin
if [ "$(git branch --show-current)" != "$branch" ]; then
  if git show-ref --quiet --verify "refs/heads/$branch"; then
    git switch "$branch"
  else
    git switch --no-track -c "$branch" origin/main
  fi
fi

say "tests"
pytest -q --no-cov

say "commits"
commits
left=$(git status --porcelain)
[ -z "$left" ] || stop "these files are in no commit of the plan:"$'\n'"$left"
if git log --format=%B origin/main..HEAD | grep -i "^co-authored-by:" >/dev/null; then
  stop "a commit names a co-author"
fi
git --no-pager log --format='   %h %s (%an)' origin/main..HEAD

say "push"
git push --quiet -u origin "$branch"

if ! command -v gh >/dev/null || ! gh auth status >/dev/null 2>&1; then
  echo "✓ pushed. Open the pull request here, and merge it when CI is green:"
  echo "  https://github.com/yeezyyoba/k2m/compare/main...$branch?expand=1"
  exit 0
fi

say "pull request"
if ! gh pr view "$branch" --json state --jq .state 2>/dev/null | grep OPEN >/dev/null; then
  gh pr create --base main --head "$branch" --title "$title" \
    --body "$(git log --reverse --format='- %s' origin/main..HEAD)"
fi

say "waiting for CI"
for _ in $(seq 30); do # GitHub needs a moment to start the checks
  gh pr checks "$branch" 2>&1 | grep "no checks reported" >/dev/null || break
  sleep 5
done
gh pr checks "$branch" --watch --fail-fast || stop "CI failed; nothing was merged"

say "merge"
gh pr merge "$branch" --merge
git switch --quiet main
git pull --quiet --ff-only
echo "✓ merged: $title"
