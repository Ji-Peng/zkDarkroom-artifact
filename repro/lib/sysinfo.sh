#!/usr/bin/env bash
# Capture anonymized hardware, OS, and toolchain provenance for artifact runs.
#
# Never logs hostname, user name, or absolute/home filesystem paths.
#
# Usage:
#   repro/lib/sysinfo.sh [--tier TIER] [--rustflags FLAGS] [--out FILE]
#   repro/lib/sysinfo.sh --freq LABEL [--out FILE]
#   repro/lib/sysinfo.sh --src-version
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

MODE="full"
TIER="${TIER:-unknown}"
RUSTFLAGS_VAL="${RUSTFLAGS:-}"
OUT_FILE=""
FREQ_LABEL=""

while [ $# -gt 0 ]; do
  case "$1" in
    --tier) TIER="$2"; shift 2 ;;
    --rustflags) RUSTFLAGS_VAL="$2"; shift 2 ;;
    --out) OUT_FILE="$2"; shift 2 ;;
    --freq) MODE="freq"; FREQ_LABEL="$2"; shift 2 ;;
    --src-version) MODE="src-version"; shift ;;
    -h|--help)
      sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "sysinfo.sh: unknown argument: $1" >&2; exit 2 ;;
  esac
done

compute_src_version() {
  python3 -I - "$REPO_ROOT" <<'PY'
import hashlib
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
manifest = root / "repro" / "MANIFEST.sha256"
if manifest.is_file():
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()[:16]
    print(f"manifest-{digest}")
    sys.exit(0)

# Fallback when MANIFEST.sha256 has not been generated yet: hash relative paths and
# contents of workspace manifests and Rust/C/script source files (no git dependency).
h = hashlib.sha256()
candidates = []
for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"):
    p = root / name
    if p.is_file():
        candidates.append(p)
for sub in ("crates", "repro"):
    base = root / sub
    if not base.is_dir():
        continue
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", "target", ".git"))
        for fn in sorted(filenames):
            if fn.endswith((".rs", ".toml", ".c", ".h", ".S", ".sh", ".py")):
                candidates.append(Path(dirpath) / fn)

for p in sorted(set(candidates)):
    rel = p.relative_to(root).as_posix()
    h.update(rel.encode("utf-8"))
    h.update(b"\0")
    h.update(p.read_bytes())
    h.update(b"\0")

print(f"tree-{h.hexdigest()[:16]}")
PY
}

sanitize_flags() {
  python3 -I - "$1" "$REPO_ROOT" <<'PY'
import re
import sys

s, root = sys.argv[1], sys.argv[2]
if root:
    s = s.replace(root, ".")
s = re.sub(r"/(?:home|Users)/[^\s'\":;]+", "<redacted-path>", s)
print(s)
PY
}

freq_snapshot() {
  python3 -I - "$1" <<'PY'
import glob
import sys

label = sys.argv[1]
freqs = []
for path in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")):
    try:
        freqs.append(int(open(path, encoding="utf-8").read().strip()))
    except (OSError, ValueError):
        pass
if freqs:
    freqs.sort()
    med = freqs[len(freqs) // 2]
    print(f"freq_khz[{label}]: min={freqs[0]} median={med} max={freqs[-1]} count={len(freqs)}")
else:
    print(f"freq_khz[{label}]: unavailable")
PY
}

if [ "$MODE" = "src-version" ]; then
  compute_src_version
  exit 0
fi

if [ "$MODE" = "freq" ]; then
  line="$(freq_snapshot "$FREQ_LABEL")"
  if [ -n "$OUT_FILE" ]; then
    mkdir -p "$(dirname "$OUT_FILE")"
    printf '%s\n' "$line" >>"$OUT_FILE"
  else
    printf '%s\n' "$line"
  fi
  exit 0
fi

emit_sysinfo() {
  local src_ver san_flags
  src_ver="$(compute_src_version)"
  san_flags="$(sanitize_flags "$RUSTFLAGS_VAL")"

  echo "# zkDarkroom system provenance (anonymized: no hostname, user, or absolute paths)"
  echo "timestamp_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "isa_tier: ${TIER}"
  echo "src_version: ${src_ver}"
  echo "arch: $(uname -m)"
  echo "kernel: $(uname -r)"
  echo "nproc_online: $(nproc 2>/dev/null || echo unknown)"
  echo "rustflags: ${san_flags:-<default>}"

  if command -v rustc >/dev/null 2>&1; then
    echo "rustc_vV:"
    rustc -vV | sed 's/^/  /'
  else
    echo "rustc_vV: unavailable"
  fi

  python3 -I <<'PY'
import glob
import os
import re
import subprocess


def read_opt(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return ""


# CPU model and flags from lscpu or /proc/cpuinfo (never hostname/machine-id).
model = ""
flags = ""
if os.path.exists("/proc/cpuinfo"):
    text = open("/proc/cpuinfo", encoding="utf-8", errors="replace").read()
    m = re.search(r"^(?:model name|Model name)\s*:\s*(.+)$", text, re.M)
    if m:
        model = m.group(1).strip()
    f = re.search(r"^(?:flags|Features)\s*:\s*(.+)$", text, re.M)
    if f:
        flags = f.group(1).strip()

try:
    out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
    for line in out.splitlines():
        k, _, v = line.partition(":")
        k = k.strip()
        v = v.strip()
        if k == "Model name" and not model:
            model = v
        elif k in ("Thread(s) per core", "Core(s) per socket", "Socket(s)", "L3 cache"):
            print(f"{k.lower().replace(' ', '_').replace('(', '').replace(')', '')}: {v}")
except (OSError, subprocess.CalledProcessError):
    pass

print(f"cpu_model: {model or 'unknown'}")
print(f"cpu_flags: {flags or 'unavailable'}")

# L3 topology domains from sysfs.
domains = sorted({
    read_opt(p)
    for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cache/index3/shared_cpu_list")
    if read_opt(p)
})
print(f"l3_domains: {', '.join(domains) if domains else 'unavailable'}")

# SMT state.
smt_active = read_opt("/sys/devices/system/cpu/smt/active")
smt_ctrl = read_opt("/sys/devices/system/cpu/smt/control")
if smt_active or smt_ctrl:
    print(f"smt: active={smt_active or 'n/a'} control={smt_ctrl or 'n/a'}")
else:
    print("smt: unavailable")

# Governor and boost/turbo state.
govs = sorted({
    read_opt(p)
    for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor")
    if read_opt(p)
})
print(f"scaling_governor: {', '.join(govs) if govs else 'unavailable'}")

boost = read_opt("/sys/devices/system/cpu/cpufreq/boost")
no_turbo = read_opt("/sys/devices/system/cpu/intel_pstate/no_turbo")
print(f"boost: cpufreq_boost={boost or 'n/a'} intel_no_turbo={no_turbo or 'n/a'}")
PY

  freq_snapshot "init"
}

if [ -n "$OUT_FILE" ]; then
  mkdir -p "$(dirname "$OUT_FILE")"
  emit_sysinfo >"$OUT_FILE"
else
  emit_sysinfo
fi
