#!/usr/bin/env bash
# Pin a command to N physical cores of as few L3 cache domains (CCDs) as possible.
#
# Usage: ccd_pin.sh [--smt on|off] [--print] N -- command [args...]
#   N        physical cores (e.g. 1, 2, 4, 8, 16). Cores are chosen from the largest
#            L3 cache domain in the current CPU affinity mask first, so N up to one
#            CCD stays inside a single L3 domain; larger N spans additional domains.
#   --smt    on (default): include both hardware threads of each chosen core (2N CPUs);
#            off: one hardware thread per core (N CPUs).
#   --print  print the chosen comma-separated CPU list and exit.
#
# Logs chosen cores, CPU list, and L3 domains to stderr. Runs the command under
# `taskset -c <cpus>`. Caller sets thread-count variables for the workload.
set -euo pipefail

smt=on
print_only=0
while [ $# -gt 0 ]; do
  case "$1" in
    --smt) smt="$2"; shift 2 ;;
    --print) print_only=1; shift ;;
    --) shift; break ;;
    -h|--help)
      sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) n="$1"; shift ;;
  esac
done

[ -n "${n:-}" ] || { echo "ccd_pin.sh: missing core count" >&2; exit 2; }
case "$smt" in
  on|off) ;;
  *) echo "ccd_pin.sh: --smt must be on or off" >&2; exit 2 ;;
esac

cpus=$(python3 -I - "$n" "$smt" <<'PY'
import os
import sys


def read_sysfs(cpu: int, rel: str) -> str:
    try:
        with open(f"/sys/devices/system/cpu/cpu{cpu}/{rel}", encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        # Topology entries may be absent in containers or some ARM platforms:
        # fall back to treating each CPU as its own core in one shared domain.
        if rel.startswith("topology/thread_siblings") or rel.endswith("core_id"):
            return str(cpu)
        return "all"


def parse_cpu_list(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


n = int(sys.argv[1])
smt = sys.argv[2] == "on"
if n <= 0:
    sys.exit("ccd_pin.sh: core count must be positive")

aff = sorted(os.sched_getaffinity(0))
aff_set = set(aff)

seen = set()
cores: list[int] = []
for c in aff:
    key = (read_sysfs(c, "topology/physical_package_id"), read_sysfs(c, "topology/core_id"))
    if key not in seen:
        seen.add(key)
        cores.append(c)

domains: dict[str, list[int]] = {}
for c in cores:
    domains.setdefault(read_sysfs(c, "cache/index3/shared_cpu_list"), []).append(c)

doms = sorted(domains.items(), key=lambda kv: (-len(kv[1]), kv[1][0]))
picked = [c for _, cs in doms for c in cs][:n]
if len(picked) < n:
    sys.exit(f"ccd_pin.sh: only {len(picked)} physical cores in affinity mask, {n} requested")

out: list[int] = []
for c in picked:
    sibs = [s for s in parse_cpu_list(read_sysfs(c, "topology/thread_siblings_list")) if s in aff_set]
    out.extend((sibs[:2] if smt else sibs[:1]) or [c])

used = sorted({read_sysfs(c, "cache/index3/shared_cpu_list") for c in picked})
print(
    f"ccd_pin: cores={n} smt={'on' if smt else 'off'} picked={picked} cpus={out} "
    f"l3_domains={len(used)} l3={used} (available: {len(cores)} cores in {len(domains)} domains)",
    file=sys.stderr,
)
print(",".join(map(str, out)))
PY
)

if [ "$print_only" = 1 ]; then
  echo "$cpus"
  exit 0
fi

[ $# -gt 0 ] || { echo "ccd_pin.sh: missing command after --" >&2; exit 2; }
exec taskset -c "$cpus" "$@"
