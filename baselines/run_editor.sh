#!/usr/bin/env bash
# Editor-side (prover) baseline runs with repetitions.
#
# Runs <system>/reproduce.sh once per size and repetition (WARM discarded warm-up runs, then REPS
# measured runs) with the camera step disabled, keeps the raw output of every run, and converts the
# RESULT/SKIP lines into the unified CSV with editor_csv.py.
#
# Usage: baselines/run_editor.sh <system> [size ...]
#   system: vimz | hyperveritas | tilesproof | veritas-mode1 | veritas-mode2
# Environment:
#   EDITS     Space-separated edits (system default if empty)
#   REPS      Measured repetitions (default 5)
#   WARM      Warm-up runs discarded (default 1)
#   CORES     Physical cores pinned inside one L3 domain (default 8, two threads each)
#   OUT       CSV file to append to (default results/csv/baselines-editor.csv)
#   RAW       Directory for raw logs (default results/raw/baselines-editor)
#   ISA       ISA label for the CSV (default: avx512 if /proc/cpuinfo lists avx512f, else avx2)
#   BASE_WORK, TCPU, and the per-system knobs documented in <system>/reproduce.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
SYS="${1:?usage: run_editor.sh <system> [size ...]}"
shift
SIZES="${*:-12MP 30MP}"
REPS="${REPS:-5}"
WARM="${WARM:-1}"
CORES="${CORES:-8}"
OUT="${OUT:-$ROOT/results/csv/baselines-editor.csv}"
RAW="${RAW:-$ROOT/results/raw/baselines-editor}"
ISA="${ISA:-$(grep -q avx512f /proc/cpuinfo && echo avx512 || echo avx2)}"
mkdir -p "$RAW" "$(dirname "$OUT")"

CPUS="${CPUS:-$("$ROOT/repro/lib/ccd_pin.sh" --print "$CORES")}"
export CPUS CAMERA_ONLY=0 SKIP_CAMERA=1 HV_SKIP_CAMERA=1
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-$((2 * CORES))}"
case "$SYS" in
  vimz)          [ -n "${EDITS:-}" ] && export VIMZ_EDITS="$EDITS" ;;
  hyperveritas)  [ -n "${EDITS:-}" ] && export HV_EDITS="$EDITS" ;;
  tilesproof)    [ -n "${EDITS:-}" ] && export TILES_EDITS="$EDITS" ;;
  veritas-mode2) [ -n "${EDITS:-}" ] && export VERITAS_EDITS="$EDITS" ;;
  *) ;;
esac
echo "[run_editor] $SYS sizes=[$SIZES] cpus=$CPUS warm=$WARM reps=$REPS host=$(hostname)" >&2

for sz in $SIZES; do
  for ((i = 1 - WARM; i <= REPS; i++)); do
    if [ "$i" -le 0 ]; then tag="w$((i + WARM))"; else tag="$i"; fi
    log="$RAW/${SYS}_${sz}_rep${tag}.log"
    SIZES="$sz" bash "$HERE/$SYS/reproduce.sh" >"$log" 2>&1 || echo "[run_editor] $SYS $sz rep $tag exited with status $?" >&2
    if [ "$i" -ge 1 ]; then
      python3 -I "$HERE/editor_csv.py" --system "$SYS" --isa "$ISA" --cores "$CORES" \
        --threads "$((2 * CORES))" --rep "$i" --out "$OUT" "$log"
    elif ! grep -q '^RESULT' "$log"; then
      # A failed warm-up is recorded once as SKIP rows (no measured run follows).
      python3 -I "$HERE/editor_csv.py" --system "$SYS" --isa "$ISA" --cores "$CORES" \
        --threads "$((2 * CORES))" --rep 0 --out "$OUT" "$log"
    fi
    echo "[run_editor] $SYS $sz rep $tag done" >&2
  done
done
