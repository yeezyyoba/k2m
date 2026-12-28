#!/usr/bin/env bash
# Release a version: tag the newest `main` and push the tag. GitHub does the rest
# (.github/workflows/release.yml).
#
#   bash scripts/release.sh v1.0.0rc1    # a trial; `pip install k2m` ignores it
#   bash scripts/release.sh v1.0.0
set -euo pipefail
cd "$(dirname "$0")/.."

stop() {
  echo "✗ $1" >&2
  exit 1
}

tag="${1:-}"
[[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(rc[0-9]+)?$ ]] || stop "give a version, such as v1.0.0 or v1.0.0rc1"
[ -z "$(git status --porcelain)" ] || stop "there are uncommitted changes"

git fetch --quiet --tags origin
git rev-parse -q --verify "refs/tags/$tag" >/dev/null && stop "$tag already exists. PyPI never accepts a version twice: use the next one"
commit=$(git rev-parse origin/main)
git show "$commit:CHANGELOG.md" | grep -F "## [$(echo "${tag#v}" | sed 's/rc.*//')]" >/dev/null ||
  stop "CHANGELOG.md on GitHub's main has no section for this version. Merge it first"

echo "Release $tag from the newest commit on main:"
git --no-pager log -1 --format='  %h %s (%an)' "$commit"
echo "Check that CI is green: https://github.com/yeezyyoba/k2m/actions"
echo "A published version can be hidden later, but never replaced."
read -r -p "Publish $tag to PyPI? [y/N] " answer
[ "$answer" = "y" ] || stop "nothing was published"

git tag -a "$tag" -m "k2m ${tag#v}" "$commit"
git push origin "$tag"
echo "✓ GitHub is building and publishing $tag. Follow it here:"
echo "  https://github.com/yeezyyoba/k2m/actions/workflows/release.yml"
