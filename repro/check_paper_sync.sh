#!/usr/bin/env bash
# Verify that a paper's generated numbers.tex matches a fresh regeneration
# from results/reference/ via repro/make_paper_numbers.py.
#
# Usage:
#   repro/check_paper_sync.sh [options] <paper_generated_numbers.tex>
#
# Options:
#   --ref-dir DIR   reference CSV directory (default: results/reference)
#   --map FILE      TOML mapping file (default: repro/paper_numbers.toml)
#   --isa TIER      optional ISA tier filter forwarded to make_paper_numbers.py
#   --strict        fail if any active key in paper_numbers.toml is missing data
#   -h, --help      show this help
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

REF_DIR="results/reference"
MAP_FILE="repro/paper_numbers.toml"
ISA_FILTER=""
STRICT=0
POSITIONAL=()

usage() {
  sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --ref-dir) REF_DIR="$2"; shift 2 ;;
    --map) MAP_FILE="$2"; shift 2 ;;
    --isa) ISA_FILTER="$2"; shift 2 ;;
    --strict) STRICT=1; shift ;;
    -h|--help) usage 0 ;;
    -*) echo "check_paper_sync.sh: unknown option: $1" >&2; usage 2 ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done

if [ "${#POSITIONAL[@]}" -ne 1 ]; then
  echo "check_paper_sync.sh: expected exactly one <paper_generated_numbers.tex> argument" >&2
  usage 2
fi

PAPER_FILE="${POSITIONAL[0]}"
if [ ! -f "$PAPER_FILE" ]; then
  echo "check_paper_sync.sh: file not found: $PAPER_FILE" >&2
  exit 2
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

GEN_FILE="$TMP_DIR/numbers.tex"
CMD=(python3 -I "$REPO_ROOT/repro/make_paper_numbers.py"
  --map "$MAP_FILE"
  --csv-dir "$REF_DIR"
  --out "$GEN_FILE")
[ -n "$ISA_FILTER" ] && CMD+=(--isa "$ISA_FILTER")
[ "$STRICT" = 1 ] && CMD+=(--strict)

"${CMD[@]}"

if diff -u --label "$PAPER_FILE" --label "regenerated($REF_DIR)" "$PAPER_FILE" "$GEN_FILE"; then
  echo "check_paper_sync.sh: PASS ($PAPER_FILE matches regenerated numbers.tex)"
  exit 0
else
  echo "check_paper_sync.sh: FAIL ($PAPER_FILE differs from regenerated numbers.tex)" >&2
  exit 1
fi
