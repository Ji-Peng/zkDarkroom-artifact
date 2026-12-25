#!/usr/bin/env bash
# Top-level reproduction entry point for zkDarkroom.
#
# Modes (select exactly one):
#   --quick            Run kick-the-tires verification via repro/quick.sh
#   --full             Run full benchmarks via repro/full.sh
#   --from-reference   Regenerate results/generated/numbers.tex from results/reference/
#                      and build results/paper-results.pdf if latexmk is on PATH
#   --pdf              Build results/paper-results.pdf from results/generated/numbers.tex
#
# Options for --from-reference:
#   --ref-dir DIR      Reference CSV directory (default: results/reference)
#   --map FILE         TOML mapping file (default: repro/paper_numbers.toml)
#   --gen-dir DIR      Output directory for numbers.tex (default: results/generated)
#   --out FILE         Explicit output TeX file (overrides --gen-dir)
#   --isa TIER         Optional ISA tier filter forwarded to make_paper_numbers.py
#   --strict           Fail if any active key in paper_numbers.toml has no data
#   --no-pdf           Skip building results/paper-results.pdf
#   --dry-run          Print command without executing
#
# Options for --pdf:
#   --dry-run          Print command without executing
#
# For --quick and --full, all remaining options are forwarded unchanged to
# repro/quick.sh or repro/full.sh.
#
# Usage:
#   repro/run_all.sh --quick [quick.sh options...]
#   repro/run_all.sh --full [full.sh options...]
#   repro/run_all.sh --from-reference [--ref-dir DIR] [--out FILE] [--strict] [--no-pdf]
#   repro/run_all.sh --pdf [--dry-run]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODE=""
PASS_ARGS=()
REF_DIR="results/reference"
MAP_FILE="repro/paper_numbers.toml"
GEN_DIR="results/generated"
OUT_FILE=""
ISA_FILTER=""
STRICT=0
DRY_RUN=0
BUILD_PDF=1
REQUIRE_PDF=0

usage() {
  sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

set_mode() {
  if [ -n "$MODE" ] && [ "$MODE" != "$1" ]; then
    echo "run_all.sh: conflicting modes --$MODE and --$1" >&2
    exit 2
  fi
  MODE="$1"
}

build_paper_results_pdf() {
  local required="$1"
  local numbers_file="$REPO_ROOT/results/generated/numbers.tex"
  local latex_dir="$REPO_ROOT/repro/latex"

  if [ "$DRY_RUN" = 1 ]; then
    echo "[dry-run] (cd repro/latex && latexmk -synctex=1 paper-results.tex)"
    return 0
  fi

  if ! command -v latexmk >/dev/null 2>&1; then
    if [ "$required" = 1 ]; then
      echo "run_all.sh --pdf: latexmk not found on PATH" >&2
      return 1
    fi
    echo "run_all.sh: latexmk not found on PATH; skipping results/paper-results.pdf"
    return 0
  fi

  if [ ! -f "$numbers_file" ]; then
    echo "run_all.sh: missing $numbers_file (run repro/run_all.sh --from-reference first)" >&2
    return 1
  fi

  (cd "$latex_dir" && latexmk -synctex=1 paper-results.tex)
  echo "built results/paper-results.pdf"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --quick) set_mode quick; shift ;;
    --full) set_mode full; shift ;;
    --from-reference) set_mode from-reference; shift ;;
    --pdf)
      if [ "$MODE" = "from-reference" ]; then
        BUILD_PDF=1
        REQUIRE_PDF=1
        shift
      elif [ -z "$MODE" ]; then
        set_mode pdf
        shift
      else
        echo "run_all.sh: conflicting modes --$MODE and --pdf" >&2
        exit 2
      fi
      ;;
    --mode)
      case "${2:-}" in
        quick|full|from-reference|pdf) set_mode "$2"; shift 2 ;;
        *) echo "run_all.sh: invalid --mode '${2:-}' (expected quick|full|from-reference|pdf)" >&2; exit 2 ;;
      esac
      ;;
    -h|--help)
      if [ -z "$MODE" ]; then
        usage 0
      fi
      PASS_ARGS+=("$1"); shift
      ;;
    *)
      PASS_ARGS+=("$1"); shift
      ;;
  esac
done

if [ -z "$MODE" ]; then
  echo "run_all.sh: specify one of --quick, --full, --from-reference, or --pdf" >&2
  usage 2
fi

case "$MODE" in
  quick)
    exec bash "$REPO_ROOT/repro/quick.sh" "${PASS_ARGS[@]}"
    ;;
  full)
    exec bash "$REPO_ROOT/repro/full.sh" "${PASS_ARGS[@]}"
    ;;
  pdf)
    i=0
    while [ "$i" -lt "${#PASS_ARGS[@]}" ]; do
      arg="${PASS_ARGS[$i]}"
      case "$arg" in
        --dry-run) DRY_RUN=1; i=$((i + 1)) ;;
        -h|--help) usage 0 ;;
        *) echo "run_all.sh --pdf: unknown argument: $arg" >&2; exit 2 ;;
      esac
    done
    build_paper_results_pdf 1
    ;;
  from-reference)
    i=0
    while [ "$i" -lt "${#PASS_ARGS[@]}" ]; do
      arg="${PASS_ARGS[$i]}"
      case "$arg" in
        --ref-dir) REF_DIR="${PASS_ARGS[$((i + 1))]}"; i=$((i + 2)) ;;
        --map) MAP_FILE="${PASS_ARGS[$((i + 1))]}"; i=$((i + 2)) ;;
        --gen-dir) GEN_DIR="${PASS_ARGS[$((i + 1))]}"; i=$((i + 2)) ;;
        --out) OUT_FILE="${PASS_ARGS[$((i + 1))]}"; i=$((i + 2)) ;;
        --isa) ISA_FILTER="${PASS_ARGS[$((i + 1))]}"; i=$((i + 2)) ;;
        --strict) STRICT=1; i=$((i + 1)) ;;
        --no-pdf) BUILD_PDF=0; i=$((i + 1)) ;;
        --dry-run) DRY_RUN=1; i=$((i + 1)) ;;
        -h|--help) usage 0 ;;
        *) echo "run_all.sh --from-reference: unknown argument: $arg" >&2; exit 2 ;;
      esac
    done
    OUT_FILE="${OUT_FILE:-$GEN_DIR/numbers.tex}"
    SEC_CMD=(python3 -I "$REPO_ROOT/repro/security_params.py"
      --out "$REF_DIR/params.csv")
    CMD=(python3 -I "$REPO_ROOT/repro/make_paper_numbers.py"
      --map "$MAP_FILE"
      --csv-dir "$REF_DIR"
      --out "$OUT_FILE")
    [ -n "$ISA_FILTER" ] && CMD+=(--isa "$ISA_FILTER")
    [ "$STRICT" = 1 ] && CMD+=(--strict)
    if [ "$DRY_RUN" = 1 ]; then
      echo "[dry-run] ${SEC_CMD[*]}"
      echo "[dry-run] ${CMD[*]}"
      if [ "$BUILD_PDF" = 1 ] && [ "$OUT_FILE" = "results/generated/numbers.tex" ]; then
        build_paper_results_pdf "$REQUIRE_PDF"
      fi
      exit 0
    fi
    "${SEC_CMD[@]}"
    "${CMD[@]}"
    if [ "$BUILD_PDF" = 1 ]; then
      if [ "$OUT_FILE" = "results/generated/numbers.tex" ]; then
        build_paper_results_pdf "$REQUIRE_PDF"
      elif [ "$REQUIRE_PDF" = 1 ]; then
        build_paper_results_pdf 1
      fi
    fi
    ;;
esac
