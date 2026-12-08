#!/usr/bin/env bash
# Run tutorial notebooks locally and report pass/fail per notebook.
# Mirrors .github/workflows/tutorial_notebooks.yml.
#
# Usage (from anywhere):
#   scripts/run_tutorials.sh                 # run all notebooks in docs/tutorials
#   scripts/run_tutorials.sh audio spectro   # only notebooks whose name contains an argument
#
# Each notebook is copied into a fresh scratch directory under $OUT_DIR (default: a temp dir)
# and executed there, so downloaded data and outputs never touch the repo and every
# run starts from a clean state. Logs and executed notebooks are kept in $OUT_DIR.
# Env: TIMEOUT (seconds per cell, default 1800), OUT_DIR

set +u
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root" || exit 1

timeout="${TIMEOUT:-1800}"
out_dir="${OUT_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/opso_tutorials.XXXXXX")}"
mkdir -p "$out_dir"

passed=(); failed=()

for nb in docs/tutorials/*.ipynb; do
  name="$(basename "$nb" .ipynb)"
  if [ $# -gt 0 ]; then
    match=0
    for pat in "$@"; do [[ "$name" == *"$pat"* ]] && match=1; done
    [ $match -eq 0 ] && continue
  fi

  log="$out_dir/$name.log"
  echo "=== Running $nb"
  start=$SECONDS
  work="$out_dir/work_$name"; rm -rf "$work"; mkdir -p "$work"
  cp "$nb" "$work/$name.ipynb"
  if uv run --project "$repo_root" jupyter nbconvert --to notebook --execute \
      --ExecutePreprocessor.timeout="$timeout" \
      --ExecutePreprocessor.kernel_name=python3 \
      --output-dir "$out_dir" --output "$name.ipynb" \
      "$work/$name.ipynb" >"$log" 2>&1; then
    passed+=("$name"); echo "    PASSED ($((SECONDS - start))s)"
  else
    failed+=("$name"); echo "    FAILED ($((SECONDS - start))s) -> $log"
    # show the tail of the traceback (the actual exception)
    tail -n 15 "$log" | sed 's/^/    | /'
  fi
done

echo
echo "===== SUMMARY ====="
echo "Passed (${#passed[@]}):"; for n in "${passed[@]}"; do echo "  ✓ $n"; done
echo "Failed (${#failed[@]}):"; for n in "${failed[@]}"; do echo "  ✗ $n  (log: $out_dir/$n.log)"; done
echo "Outputs/logs: $out_dir"

[ ${#failed[@]} -eq 0 ]
