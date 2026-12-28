#!/usr/bin/env bash
# Act like a new user: a fresh install, no PyTorch, no accounts.
#
#   bash scripts/new_user_test.sh path/to/venv/bin
#
# CI runs this on Linux and macOS. It ends where a person has to sign in.
set -euo pipefail

bin=$(cd "$1" && pwd)
work=$(mktemp -d)
export HOME="$work" # no tokens from this computer
unset KAGGLE_USERNAME KAGGLE_KEY KAGGLE_API_TOKEN MODAL_TOKEN_ID MODAL_TOKEN_SECRET || true
cd "$work"

fail() {
  echo "FAILED: $1" >&2
  exit 1
}

if "$bin/python" -c "import torch" 2>/dev/null; then
  fail "PyTorch is installed, so this test proves nothing"
fi

"$bin/k2m" --version
"$bin/k2m" init my-project --yes --username someone --no-check
cd my-project
[ -f train.py ] && [ -f k2m.yaml ] || fail "k2m init did not write the project"
"$bin/k2m" validate
"$bin/k2m" list

# Without accounts, `k2m check` must fail, and say how to fix both of them.
code=0
"$bin/k2m" check >check.txt 2>&1 || code=$?
cat check.txt
[ "$code" -eq 2 ] || fail "k2m check exited with $code, not 2"
grep -q "access_token" check.txt || fail "no help for the Kaggle token"
grep -q "modal setup" check.txt || fail "no help for signing in to Modal"

echo "A new user gets as far as signing in."
