#!/usr/bin/env bash
# Run the Bayer camera benchmark matrix on pinned cores and print one CSV block per configuration.
#
# Usage: tools/bayer_camera_bench.sh BINARY CPUS [REPS]
#   BINARY  path of the release `bayer_camera_bench` binary
#   CPUS    comma-separated CPU ids for the multi-core runs (the first one is used for 1-core runs)
#   REPS    timed repetitions after one warm-up (default 5)
# Each configuration (12/30 MP, hardware AES on/off, all CPUS / one CPU) runs once under
# `/usr/bin/time -v`; the script prints the benchmark output and the maximum resident set size.
set -euo pipefail
BIN="${1:?binary}"; CPUS="${2:?cpu list}"; REPS="${3:-5}"
N="$(awk -F, '{print NF}' <<<"$CPUS")"; ONE="${CPUS%%,*}"
echo "# host cpu: $(lscpu | awk -F: '/Model name/ {gsub(/^ +/, "", $2); print $2; exit}')"
echo "# governor: $(cat /sys/devices/system/cpu/cpu"$ONE"/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
echo "# binary sha256: $(sha256sum "$BIN" | cut -d' ' -f1)"
for MP in 12 30; do
  for AES in ce noce; do
    for MODE in multi single; do
      if [ "$MODE" = multi ]; then SET="$CPUS"; TH="$N"; else SET="$ONE"; TH=1; fi
      if [ "$AES" = noce ]; then NOCE=1; else NOCE=0; fi
      echo "## mp=$MP aes=$AES threads=$TH cpus=$SET"
      ZKD_NO_AES_CE="$NOCE" CAM_MP="$MP" CAM_THREADS="$TH" BENCH_REPS="$REPS" \
        /usr/bin/time -v taskset -c "$SET" "$BIN" 2>"/tmp/bayer_cam_time.$$" || { cat "/tmp/bayer_cam_time.$$"; exit 1; }
      echo "# max_rss_kb=$(awk -F: '/Maximum resident set size/ {gsub(/ /, "", $2); print $2}' "/tmp/bayer_cam_time.$$")"
    done
  done
done
# Frame-resident signer on the same limbs (whole witness in memory), hardware AES.
for MP in 12 30; do
  for MODE in multi single; do
    if [ "$MODE" = multi ]; then SET="$CPUS"; TH="$N"; else SET="$ONE"; TH=1; fi
    echo "## reference mp=$MP aes=ce threads=$TH cpus=$SET"
    CAM_REF=1 CAM_MP="$MP" CAM_THREADS="$TH" BENCH_REPS="$REPS" taskset -c "$SET" "$BIN" | grep -E '^frame_resident_ref|^commit,'
  done
done
rm -f "/tmp/bayer_cam_time.$$"
