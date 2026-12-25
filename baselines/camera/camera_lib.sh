# Shared helpers for the camera phase of the baseline reproduce scripts (sourced, not run).
#
# camera_measure runs one camera command CAM_WARMUP + CAM_REPS times, pinned with taskset to
# $CPUS and wrapped in /usr/bin/time -v (plus perf stat when CAM_PERF=1), and prints one line
# per run:
#   CAMRUN,<system>,<edit>,<size>,<run>,<seconds>,<peak_rss_kb>,<cycles>,<instructions>,<task_clock_ms>
# where <run> is w1..wN for warm-up runs and 1..N for measured runs, and <seconds> is the
# binary's own timer for the camera computation (input generation and loading excluded).
# perf counters cover the whole process (including untimed input generation or loading).
# It then sets CAM_RC (0 if every run succeeded), CAM_SEC (median over measured runs),
# CAM_RSS (max peak RSS over all runs, KiB) and CAM_BYTES (commitment bytes, if printed).
# With the defaults (CAM_REPS=1, CAM_WARMUP=0, CAM_PERF=0) it runs the command once, exactly
# as the scripts did before, and the RESULT lines are unchanged.
#
# Usage: camera_measure <system> <edit> <size> <sec_kind> <out> <err> -- <cmd> [args...]
#   sec_kind: "bench" parses BENCH_CAMERA_SEC=<s>; "hv" parses "Commit Time is <s> seconds".

camera_measure() {
  local sys="$1" edit="$2" sz="$3" kind="$4" out="$5" err="$6"
  shift 6
  [ "${1:-}" = "--" ] && shift
  local reps="${CAM_REPS:-1}" warm="${CAM_WARMUP:-0}" perf_on="${CAM_PERF:-0}"
  local i tag sec rss cyc ins tclk rc pf="${err%.err}.perf"
  local secs=()
  CAM_RC=0 CAM_SEC="" CAM_RSS=0 CAM_BYTES=""
  if [ "$perf_on" = "1" ] && ! command -v perf >/dev/null 2>&1; then
    echo "[$sys] NO_PERF: perf not found; running without counters" >&2
    perf_on=0
  fi
  for ((i = 1 - warm; i <= reps; i++)); do
    if [ "$i" -le 0 ]; then tag="w$((i + warm))"; else tag="$i"; fi
    set +e
    if [ "$perf_on" = "1" ]; then
      taskset -c "$CPUS" /usr/bin/time -v perf stat -x, -o "$pf" -e cycles,instructions,task-clock -- "$@" >"$out" 2>"$err"
    else
      taskset -c "$CPUS" /usr/bin/time -v "$@" >"$out" 2>"$err"
    fi
    rc=$?
    set -e
    if [ "$rc" -ne 0 ]; then
      CAM_RC="$rc"
      echo "CAMRUN,$sys,$edit,$sz,$tag,FAILED_rc$rc,NA,NA,NA,NA"
      return 0
    fi
    case "$kind" in
      bench) sec="$(awk -F= '/^BENCH_CAMERA_SEC=/ {print $2; exit}' "$out")" ;;
      hv) sec="$(grep -oE 'Commit Time is [0-9.]+ seconds' "$out" | awk '{print $4; exit}' || true)" ;;
      *) echo "camera_measure: unknown sec_kind $kind" >&2; return 1 ;;
    esac
    rss="$(awk -F': *' '/Maximum resident set size/ {print $2; exit}' "$err")"
    cyc=NA ins=NA tclk=NA
    if [ "$perf_on" = "1" ] && [ -f "$pf" ]; then
      cyc="$(awk -F, '$3 ~ /^cycles/ {print $1; exit}' "$pf")"
      ins="$(awk -F, '$3 ~ /^instructions/ {print $1; exit}' "$pf")"
      tclk="$(awk -F, '$3 ~ /^task-clock/ {print $1; exit}' "$pf")"
    fi
    echo "CAMRUN,$sys,$edit,$sz,$tag,${sec:-NA},${rss:-NA},${cyc:-NA},${ins:-NA},${tclk:-NA}"
    if [ "${rss:-0}" -gt "$CAM_RSS" ] 2>/dev/null; then CAM_RSS="$rss"; fi
    if [ "$i" -ge 1 ]; then secs+=("${sec:-NA}"); fi
  done
  CAM_BYTES="$(awk -F= '/^BENCH_COMMIT_BYTES=/ {print $2; exit}' "$out")"
  CAM_SEC="$(printf '%s\n' "${secs[@]}" | awk '$1 != "NA"' | sort -g | awk '{a[NR]=$1} END {if (NR==0) print "NA"; else if (NR%2) print a[(NR+1)/2]; else printf "%.6f\n", (a[NR/2]+a[NR/2+1])/2}')"
  if [ "$CAM_RSS" = "0" ]; then CAM_RSS=NA; fi
  return 0
}

# Build the native circomlib-Poseidon camera hasher (TilesProof and VIMz) into
# $BASE_WORK/_native_poseidon and set NATIVE_POSEIDON_BIN and NATIVE_POSEIDON_CONSTS.
# Requires node/npm (circomlibjs supplies the round constants) and a Rust toolchain.
ensure_native_poseidon() {
  local src
  src="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../native-poseidon"
  local dst="$BASE_WORK/_native_poseidon"
  mkdir -p "$dst/src"
  # Copy only changed files, so concurrent jobs sharing $dst do not trigger rebuilds.
  local f
  for f in Cargo.toml Cargo.lock src/main.rs dump_constants.mjs selftest.mjs; do
    cmp -s "$src/$f" "$dst/$f" || cp -p "$src/$f" "$dst/$f"
  done
  if [ ! -d "$dst/node_modules/circomlibjs" ]; then
    (cd "$dst" && npm install --no-audit --no-fund --no-save circomlibjs@0.1.7 >/dev/null)
  fi
  NATIVE_POSEIDON_CONSTS="$dst/constants.json"
  if [ ! -s "$NATIVE_POSEIDON_CONSTS" ]; then
    (cd "$dst" && node dump_constants.mjs "$dst/node_modules/circomlibjs" >"$NATIVE_POSEIDON_CONSTS.tmp.$$" && mv "$NATIVE_POSEIDON_CONSTS.tmp.$$" "$NATIVE_POSEIDON_CONSTS")
  fi
  (cd "$dst" && RUSTUP_TOOLCHAIN="${RUST_STABLE:-stable}" cargo build --release --locked -q)
  NATIVE_POSEIDON_BIN="${CARGO_TARGET_DIR:-$dst/target}/release/native-poseidon"
  # Self-test against circomlibjs before any timing.
  local want got
  want="$(cd "$dst" && node selftest.mjs "$dst/node_modules/circomlibjs")"
  got="$("$NATIVE_POSEIDON_BIN" selftest "$NATIVE_POSEIDON_CONSTS" | grep -E '^P(2|16)=')"
  if [ "$want" != "$got" ]; then
    echo "native-poseidon self-test FAILED: circomlibjs [$want] native [$got]" >&2
    return 1
  fi
  echo "native-poseidon self-test passed (Poseidon(2), Poseidon(16) match circomlibjs)" >&2
}
