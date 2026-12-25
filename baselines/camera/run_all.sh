#!/usr/bin/env bash
# Usage: run_all.sh CORE_LIST [SIZE ...]
set -euo pipefail
if [ "$#" -lt 1 ]; then echo "usage: $0 CORE_LIST [SIZE ...]" >&2; exit 2; fi
export CPUS="$1"; shift
python3 - "$CPUS" <<'PY'
import sys
try:
    cpus = set()
    for part in sys.argv[1].split(','):
        ends = [int(x) for x in part.split('-')]
        if len(ends) == 1 and ends[0] >= 0: cpus.add(ends[0])
        elif len(ends) == 2 and 0 <= ends[0] <= ends[1]: cpus.update(range(ends[0], ends[1] + 1))
        else: raise ValueError
    if len(cpus) != 4: raise ValueError
except ValueError:
    sys.exit('CORE_LIST must specify exactly four CPUs')
PY
root="$(cd "$(dirname "$0")/../.." && pwd)"
export SIZES="${*:-12MP 30MP}" CAMERA_ONLY=1 CAM_REPS="${CAM_REPS:-5}" CAM_WARMUP="${CAM_WARMUP:-1}" CAM_PERF="${CAM_PERF:-0}" RAYON_NUM_THREADS=4
logdir="$root/results/raw/camera-baselines"
mkdir -p "$logdir"
logs=()
for system in veritas-mode1 veritas-mode2 hyperveritas tilesproof vimz c2pa-stock; do
  sizes="$SIZES"
  if [ "$system" = hyperveritas ]; then
    sizes=""
    for size in $SIZES; do
      if [ "$size" = 12MP ]; then sizes+=" 8.4MP 16.8MP"; else sizes+=" $size"; fi
    done
  fi
  threads=(4)
  [ "$system" = veritas-mode1 ] && threads=(1 4)
  for thread in "${threads[@]}"; do
    log="$logdir/$system-$thread.log"
    logs+=("$log")
    SIZES="$sizes" CAM_THREADS="$thread" bash "$root/baselines/$system/reproduce.sh" | tee "$log"
  done
done
python3 "$root/baselines/camera/camera_arm_csv.py" "${logs[@]}"
