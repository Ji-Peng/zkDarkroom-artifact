#!/usr/bin/env bash
# Print the most capable build tier that this host's CPU can run.
#
# Tiers: avx512 (AVX-512 with IFMA, VBMI2, VAES, VPCLMULQDQ, GFNI, VNNI), avx2 (AVX2 plus
# VAES and VPCLMULQDQ), portable (any x86-64 CPU with AVX2, BMI2, ADX), arm (AArch64 with
# the dot-product extension), arm-generic (any other AArch64 CPU). The flag sets of the
# first two tiers are compiled in unconditionally, so a CPU that lacks one of them (for
# example Skylake-X or Cascade Lake servers, which have AVX-512 but no IFMA) must not be
# given that tier.
#
# Usage: repro/lib/detect_tier.sh
set -euo pipefail

arch="$(uname -m)"
if [ "$arch" = aarch64 ] || [ "$arch" = arm64 ]; then
  if grep -qw asimddp /proc/cpuinfo 2>/dev/null; then echo arm; else echo arm-generic; fi
  exit 0
fi

flags="$(grep -m1 '^flags' /proc/cpuinfo 2>/dev/null || true)"
has_all() {
  local f
  for f in "$@"; do
    case " $flags " in *" $f "*) ;; *) return 1 ;; esac
  done
}

if has_all avx512f avx512ifma avx512vbmi avx512_vbmi2 vaes vpclmulqdq gfni avx512_vnni \
    avx512_bitalg avx512_vpopcntdq adx aes sha_ni bmi1 bmi2; then
  echo avx512
elif has_all avx2 bmi1 bmi2 adx aes vaes vpclmulqdq; then
  echo avx2
elif has_all avx2 bmi1 bmi2 adx aes pclmulqdq; then
  echo portable
else
  echo "detect_tier.sh: this x86-64 CPU lacks AVX2/BMI2/ADX, which the build requires" >&2
  exit 1
fi
