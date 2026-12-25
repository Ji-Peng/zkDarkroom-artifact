#!/usr/bin/env bash
# Reference cost of an unmodified C2PA camera: SHA-256 over the JPEG file (c2pa.hash.data)
# plus one ECDSA P-256 signature over the claim, both through the system OpenSSL.
#
#
# JPEG sizes are the quality-90 encodings of the synthetic camera frames: 12MP 4000x3000 -> 5,483,319 B;
# 30MP 6000x5000 -> 13,701,097 B. Without python3-cryptography the signature falls back to ctypes on
# the system libcrypto (the same OpenSSL P-256 code).
#
# Rows: c2pa-stock sha256 (crypto extensions as detected by OpenSSL), sha256-noce
# (OPENSSL_armcap=0 on aarch64 / OPENSSL_ia32cap=0 on x86-64, portable code), ecdsa-p256-sign.
#
# Environment knobs:
#   SIZES                            "12MP 30MP" (default)
#   CPUS                             CPU list for taskset (default 0-31)
#   CAM_REPS, CAM_WARMUP, CAM_PERF   repetitions, see baselines/camera/camera_lib.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/camera/camera_lib.sh"

SYSTEM="c2pa-stock"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_WORK="${BASE_WORK:-${TMPDIR:-/tmp}/camera-baselines}"
SIZES="${SIZES:-12MP 30MP}"
CPUS="${CPUS:-0-3}"
LOGDIR="$BASE_WORK/$SYSTEM/.run_logs"
mkdir -p "$LOGDIR"

python3 -c '
try:
    import cryptography
except ImportError:
    import ctypes, ctypes.util, sys
    for name in ("libcrypto.so.3", "libcrypto.so.1.1", ctypes.util.find_library("crypto")):
        if not name:
            continue
        try:
            lib = ctypes.CDLL(name)
            getattr(lib, "EC_KEY_new_by_curve_name")
            sys.exit(0)
        except (OSError, AttributeError):
            pass
    sys.exit(1)
' 2>/dev/null || { echo "SKIP,$SYSTEM,all,all,neither python3 cryptography nor system libcrypto EC_KEY API found"; exit 0; }
case "$(uname -m)" in
  aarch64) NOCE_ENV="OPENSSL_armcap=0" ;;
  *)       NOCE_ENV="OPENSSL_ia32cap=0" ;;
esac

for sz in $SIZES; do
  case "$sz" in
    12MP) BYTES=5483319 ;;
    30MP) BYTES=13701097 ;;
    *) echo "SKIP,$SYSTEM,all,$sz,unsupported size (12MP 30MP)"; continue ;;
  esac
  for edit in sha256 sha256-noce ecdsa-p256-sign; do
    case "$edit" in
      sha256)          cmd=(python3 "$HERE/c2pa_stock.py" "$BYTES" sha256) ;;
      sha256-noce)     cmd=(env "$NOCE_ENV" python3 "$HERE/c2pa_stock.py" "$BYTES" sha256) ;;
      ecdsa-p256-sign) cmd=(python3 "$HERE/c2pa_stock.py" "$BYTES" sign) ;;
    esac
    camera_measure "$SYSTEM" "$edit" "$sz" bench "$LOGDIR/${edit}_${sz}.out" "$LOGDIR/${edit}_${sz}.err" -- "${cmd[@]}"
    if [ "$CAM_RC" -ne 0 ]; then
      echo "SKIP,$SYSTEM,$edit,$sz,failed (rc=$CAM_RC)"
    else
      echo "RESULT,$SYSTEM,$edit,$sz,camera,${CAM_SEC:-NA},${CAM_BYTES:-NA},${CAM_RSS:-NA}"
    fi
  done
done
