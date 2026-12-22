#!/bin/bash
# The Python tests: every tests/python/test_*.py in its own pytest process, up to P files at a time, with one thread per
# BLAS and OpenMP pool and JAX on the CPU. A process per file keeps what one file leaves behind (JAX's threads, BLAS
# thread pools, imported state) away from the others, and P processes of one thread each fit P cores. `make test` and
# the cluster test jobs run the Python tests through this script only.
#   bash tests/run_python_tests.sh <build folder> <log file> [P, default 8]
# Python is $PYTHON (default python3). Prints "<exit status> <file>: <pytest's last line>" for each file, the failed
# tests, the totals and "RESULT pytest: PASS|FAIL"; the exit status is 0 only if every file passed. A file still running
# after 900 s gets SIGABRT (exit status 124): its log then holds the Python stacks of its processes (faulthandler).
# The log file collects the pytest output of every file.
set -uo pipefail
B=$(cd "${1:?build folder}" && pwd) || exit 1
LOG=${2:?log file}
P=${3:-8}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
W=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/python_tests.XXXXXX") || exit 1
trap 'rm -rf "$W"' EXIT
export QMC_BUILD=$B W PYTHON=${PYTHON:-python3} PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 FLEXIBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
unset OMP_PROC_BIND OMP_PLACES
ulimit -c 0
cd "$ROOT"
FILES=$(ls tests/python/test_*.py)
echo "$FILES" | xargs -P "$P" -I{} sh -c 'f=$(basename {} .py)
  timeout -s ABRT 900 "$PYTHON" -m pytest -q -p no:cacheprovider {} > "$W/$f.log" 2>&1; rc=$?
  if [ $rc -eq 124 ]; then s="stopped after 900 s (stacks in the log)"; else s=$(tail -1 "$W/$f.log"); fi
  echo "$rc $f: $s" >> "$W/files.txt"'
touch "$W/files.txt"
sort -k2 "$W/files.txt"
for f in $FILES; do f=$(basename $f .py); echo "===== $f"; cat "$W/$f.log" 2>/dev/null; done > "$LOG"
bad=$(grep -vc '^0 ' "$W/files.txt")
for f in $(grep -v '^0 ' "$W/files.txt" | sed 's/^[0-9]* \([a-z0-9_]*\):.*/\1/'); do
  grep -E '^(FAILED|ERROR|E  )' "$W/$f.log" | head -8
done
n=$(echo "$FILES" | wc -l)
ran=$(wc -l < "$W/files.txt")
count() { grep -o "[0-9]* $1" "$W/files.txt" | awk '{s+=$1} END {print s+0}'; }
echo "passed $(count passed)  skipped $(count skipped)"
ok=$([ "$bad" -eq 0 ] && [ "$ran" -eq "$n" ] && echo PASS || echo FAIL)
echo "RESULT pytest: $ok ($ran of $n files)  ${SECONDS} s"
[ $ok = PASS ]
