#!/usr/bin/env bash
# Pin a command to n physical cores of as few L3 domains (CCDs) as possible.
#
# Usage: ccd_pin.sh [--smt on|off] [--print] N -- command [args...]
#   N        physical cores (e.g. 1, 2, 4, 8, 16). Cores come from the largest L3 domain of
#            the current affinity first, so N up to the CCD size stays inside one L3 domain
#            (8 on EPYC 9755 / 7763, 4 on EPYC 9355); larger N spans further domains.
#   --smt    on (default): use both hardware threads of every chosen core (2N CPUs);
#            off: one hardware thread per core (N CPUs).
#   --print  only print the chosen CPU list and exit.
# Logs to stderr: chosen cores, CPU list, and the L3 shared_cpu_list of every domain used.
# The command runs under `taskset -c <cpus>`; set RAYON_NUM_THREADS yourself (2N with SMT on).
# Allocate enough CPUs in the job (e.g. `-c 64 --threads-per-core=2`) to contain whole CCDs.
set -euo pipefail

smt=on
print_only=0
while [ $# -gt 0 ]; do
  case "$1" in
    --smt) smt="$2"; shift 2 ;;
    --print) print_only=1; shift ;;
    --) shift; break ;;
    *) n="$1"; shift ;;
  esac
done
[ -n "${n:-}" ] || { echo "ccd_pin.sh: missing core count" >&2; exit 2; }
case "$smt" in on|off) ;; *) echo "ccd_pin.sh: --smt must be on or off" >&2; exit 2;; esac

cpus=$(python3 -I - "$n" "$smt" <<'PY'
import os, sys

def read(c, f):
    try:
        with open(f"/sys/devices/system/cpu/cpu{c}/{f}") as fh:
            return fh.read().strip()
    except OSError:
        # Topology files can be absent (e.g. no L3 entry on some ARM servers, or no
        # physical_package_id): treat the CPU as its own core in one shared domain.
        return str(c) if f.startswith("topology/thread_siblings") or f.endswith("core_id") else "all"

def parse(lst):
    out = []
    for part in lst.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        elif part:
            out.append(int(part))
    return out

n, smt = int(sys.argv[1]), sys.argv[2] == "on"
aff = sorted(os.sched_getaffinity(0))
affs = set(aff)
seen, cores = set(), []
for c in aff:
    key = (read(c, "topology/physical_package_id"), read(c, "topology/core_id"))
    if key not in seen:
        seen.add(key)
        cores.append(c)
domains = {}
for c in cores:
    domains.setdefault(read(c, "cache/index3/shared_cpu_list"), []).append(c)
doms = sorted(domains.items(), key=lambda kv: (-len(kv[1]), kv[1][0]))
picked = [c for _, cs in doms for c in cs][:n]
if len(picked) < n:
    sys.exit(f"ccd_pin.sh: only {len(picked)} cores in the affinity mask, {n} requested")
out = []
for c in picked:
    sib = [s for s in parse(read(c, "topology/thread_siblings_list")) if s in affs]
    out += (sib[:2] if smt else sib[:1]) or [c]
used = sorted({read(c, "cache/index3/shared_cpu_list") for c in picked})
print(f"ccd_pin: cores={n} smt={'on' if smt else 'off'} picked={picked} cpus={out} "
      f"l3_domains={len(used)} l3={used} (allocation: {len(cores)} cores in {len(domains)} domains)",
      file=sys.stderr)
print(",".join(map(str, out)))
PY
)
[ "$print_only" = 1 ] && { echo "$cpus"; exit 0; }
[ $# -gt 0 ] || { echo "ccd_pin.sh: missing command after --" >&2; exit 2; }
exec taskset -c "$cpus" "$@"
