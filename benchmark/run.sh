#!/usr/bin/env bash
set -euo pipefail

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$BENCH_DIR/.." && pwd)"

PYTHON="${PYTHON:-python3}"
ROUNDS="${ROUNDS:-3}"
QUICK=0
NO_COMPILE=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick)
      QUICK=1
      shift
      ;;
    --no-compile)
      NO_COMPILE=1
      shift
      ;;
    --rounds)
      ROUNDS="$2"
      shift 2
      ;;
    -h|--help)
      cat <<'EOF'
Usage: benchmark/run.sh [--quick] [--no-compile] [--rounds N]

Environment variables:
  PYTHON      Python interpreter with ai_edge_litert & numpy (default: python3)
  ROUNDS      Number of rounds for full runs (default: 3; forced to 1 with --quick)
  BENCH_LOCK  Lock file path for flock serialization (default: /tmp/dart_scientific_bench.lock)
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "$QUICK" -eq 1 ]]; then
  ROUNDS=1
  OUT_DIR="${TMPDIR:-/tmp}/litert_benchmark_quick"
  RESULTS_MD="$OUT_DIR/RESULTS.md"
  EXTRA_ARGS+=("--quick")
else
  OUT_DIR="$BENCH_DIR/results"
  RESULTS_MD="$BENCH_DIR/RESULTS.md"
fi

if [[ "$NO_COMPILE" -eq 1 ]]; then
  EXTRA_ARGS+=("--no-compile")
fi

WORKLOADS="$BENCH_DIR/workloads.json"
DART_PKG="$BENCH_DIR/dart"
DART_BUILD_OUT="$DART_PKG/build/litert_bench"
DART_BIN="$DART_BUILD_OUT/bundle/bin/litert_bench"
LOCK_FILE="${BENCH_LOCK:-/tmp/dart_scientific_bench.lock}"

echo "[run.sh] Building AOT Dart benchmark binary..."
(
  cd "$DART_PKG"
  dart pub get >/dev/null
  rm -rf "$DART_BUILD_OUT"
  dart build cli --target=bin/litert_bench.dart --output=build/litert_bench
)

if [[ ! -x "$DART_BIN" ]]; then
  echo "ERROR: Expected AOT binary at $DART_BIN" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/dart-*.json "$OUT_DIR"/python-*.json "$OUT_DIR/machine.json"

echo "[run.sh] Acquiring benchmark lock ($LOCK_FILE)..."
exec 9>"$LOCK_FILE"
flock 9

echo "[run.sh] Recording machine & version metadata..."
"$PYTHON" "$BENCH_DIR/report.py" machine \
  --repo-root "$REPO_ROOT" \
  --out "$OUT_DIR/machine.json"

for ((round = 1; round <= ROUNDS; round++)); do
  echo "[run.sh] === Round $round / $ROUNDS (Dart AOT) ==="
  "$DART_BIN" \
    --workloads "$WORKLOADS" \
    --repo-root "$REPO_ROOT" \
    --out "$OUT_DIR/dart-$round.json" \
    "${EXTRA_ARGS[@]}"

  echo "[run.sh] === Round $round / $ROUNDS (Python) ==="
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$PYTHON" "$BENCH_DIR/python_bench.py" \
      --workloads "$WORKLOADS" \
      --repo-root "$REPO_ROOT" \
      --out "$OUT_DIR/python-$round.json" \
      "${EXTRA_ARGS[@]}"
done

# Release lock before rendering Markdown.
flock -u 9

RENDER_ARGS=(
  render
  --dir "$OUT_DIR"
  --workloads "$WORKLOADS"
  --out "$RESULTS_MD"
)
if [[ -f "$BENCH_DIR/interpretation.md" ]]; then
  RENDER_ARGS+=(--interpretation "$BENCH_DIR/interpretation.md")
fi

echo "[run.sh] Rendering report to $RESULTS_MD..."
"$PYTHON" "$BENCH_DIR/report.py" "${RENDER_ARGS[@]}"

echo "[run.sh] Done! Report: $RESULTS_MD"
