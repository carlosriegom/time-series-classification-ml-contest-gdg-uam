#!/usr/bin/env bash
# Simulate the submission from a clean clone with ONLY requirements.txt installed.
#
#   scripts/submit_check.sh [REPO_URL_OR_PATH]     (default: this repository, committed HEAD)
#
# Uncommitted changes are NOT part of the submission and are not checked.
set -euo pipefail

REPO="$(git rev-parse --show-toplevel)"
SRC="${1:-$REPO}"
PY_VERSION="$(cat "$REPO/.python-version")"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/submit-check.XXXXXX")"
SUB="$TMP/submission"
VENV="$TMP/venv"
fail=0
ok() { echo "OK    $*"; }
bad() { echo "FAIL  $*"; fail=1; }

cd "$REPO"
[ -z "$(git status --porcelain --untracked-files=no)" ] && ok "working tree clean" \
  || echo "WARN  uncommitted changes are not part of the check"
echo "INFO  sha $(git rev-parse --short HEAD)  branch $(git branch --show-current)  tmp $TMP"

git clone --quiet "$SRC" "$SUB"
[ -f "$SUB/model.py" ] && ok "model.py at repo root" || bad "model.py missing at repo root"
big="$(find "$SUB" -path "$SUB/.git" -prune -o -type f -size +100M -print)"
[ -z "$big" ] && ok "no files > 100 MB" || bad "files > 100 MB (need Git LFS): $big"

uv venv --quiet --python "$PY_VERSION" "$VENV"
if [ -x "$VENV/Scripts/python.exe" ]; then VPY="$VENV/Scripts/python.exe"; else VPY="$VENV/bin/python"; fi
uv pip install --quiet --python "$VPY" -r "$SUB/requirements.txt"
ok "fresh venv (Python $PY_VERSION) with only requirements.txt: $(tr '\n' ' ' < "$SUB/requirements.txt")"

forbidden="$("$VPY" - "$SUB" <<'EOF'
import os, runpy, sys
sub = sys.argv[1]
sys.path.insert(0, sub)
os.chdir(sub)
runpy.run_path(os.path.join(sub, "model.py"))["Model"]()
bad = ("sklearn", "pandas", "lightgbm", "torch", "wandb", "matplotlib")
print(",".join(m for m in bad if m in sys.modules))
EOF
)" && { [ -z "$forbidden" ] && ok "Model() builds; no training libraries imported" \
  || bad "inference imports: $forbidden"; } || bad "Model() failed in the clean environment"

abs_paths="$(grep -rnE "[\"'](/Users/|/home/|/content/|[A-Za-z]:\\\\|~/)" --include='*.py' \
  "$SUB/model.py" "$SUB/src" 2>/dev/null || true)"
[ -z "$abs_paths" ] && ok "no absolute paths in model.py / src" || bad "absolute paths: $abs_paths"

if [ -f "$REPO/data/test_demo.npz" ]; then
  if "$VPY" contest/harness.py evaluate --model "$SUB/model.py" \
      --source file:data/test_demo.npz --runs 1 --out "$TMP/results" > "$TMP/harness.log" 2>&1; then
    grep -q "differs from the official version" "$TMP/harness.log" \
      && bad "harness checksum warning" || ok "official harness, no checksum warning"
    "$VPY" scripts/check_harness_results.py "$TMP/results" || fail=1
  else
    bad "harness run failed (see $TMP/harness.log)"
  fi
else
  bad "data/test_demo.npz missing: run make data"
fi

echo
[ "$fail" -eq 0 ] && echo "VERDICT: READY (still run notebooks/colab_eval.ipynb in Colab on this sha)" \
  || echo "VERDICT: NOT READY"
exit "$fail"
