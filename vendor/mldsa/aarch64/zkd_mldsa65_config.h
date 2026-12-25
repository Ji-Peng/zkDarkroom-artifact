/*
 * Zkd configuration for vendored mldsa-native (ML-DSA-65, AArch64 NEON).
 *
 * Passed to the compiler via -DMLD_CONFIG_FILE="zkd_mldsa65_config.h".
 */
#ifndef MLD_CONFIG_H
#define MLD_CONFIG_H

/* FIPS 204 ML-DSA-65 parameter set (pk=1952B, sk=4032B, sig=3309B). */
#define MLD_CONFIG_PARAMETER_SET 65

/* Unique namespace prefix so this backend can coexist with vendor/mldsa/ref. */
#define MLD_CONFIG_NAMESPACE_PREFIX zkd_mldsa65_neon

#if defined(MLD_BUILD_INTERNAL)

/* Reject non-AArch64 builds instead of silently falling back to scalar C. */
#define MLD_FORCE_AARCH64

/* Enable native AArch64 NEON arithmetic and FIPS-202 assembly backends. */
#define MLD_CONFIG_USE_NATIVE_BACKEND_ARITH
#define MLD_CONFIG_ARITH_BACKEND_FILE "native/meta.h"

#define MLD_CONFIG_USE_NATIVE_BACKEND_FIPS202
#define MLD_CONFIG_FIPS202_BACKEND_FILE "fips202/native/auto.h"

/* Single-CU build: keep internal C functions and lookup tables TU-local. */
#define MLD_CONFIG_INTERNAL_API_QUALIFIER static

/*
 * Adapt Zkd's void zkd_mldsa_randombytes(uint8_t *, size_t) provided by
 * src/mldsa.rs to mldsa-native's int mld_randombytes(uint8_t *, size_t) hook
 * (0 = success).
 */
#define MLD_CONFIG_CUSTOM_RANDOMBYTES
#if !defined(__ASSEMBLER__)
#include <stddef.h>
#include <stdint.h>

extern void zkd_mldsa_randombytes(uint8_t *out, size_t outlen);

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L
static inline int mld_randombytes(uint8_t *ptr, size_t len)
#elif defined(__GNUC__) || defined(__clang__)
static __inline__ int mld_randombytes(uint8_t *ptr, size_t len)
#else
static int mld_randombytes(uint8_t *ptr, size_t len)
#endif
{
  zkd_mldsa_randombytes(ptr, len);
  return 0;
}
#endif /* !__ASSEMBLER__ */

#endif /* MLD_BUILD_INTERNAL */

#endif /* !MLD_CONFIG_H */
