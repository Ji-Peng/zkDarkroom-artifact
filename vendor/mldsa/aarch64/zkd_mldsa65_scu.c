/*
 * Single compilation unit (SCU) for Zkd's vendored ML-DSA-65 AArch64 NEON backend.
 *
 * Includes only the upstream mldsa-native C sources required for ML-DSA-65
 * with the AArch64 NEON arithmetic and FIPS-202 backends.
 */

#include "src/common.h"

#if !defined(MLD_ARITH_BACKEND_AARCH64)
#error "AArch64 NEON arithmetic backend is not active"
#endif

#if !defined(MLD_USE_NATIVE_FIPS202_X4)
#error "AArch64 native FIPS-202 x4 backend is not active"
#endif

#include "src/ct.c"
#include "src/packing.c"
#include "src/poly.c"
#include "src/poly_kl.c"
#include "src/polyvec.c"
#include "src/polyvec_lazy.c"
#include "src/sign.c"

#include "src/fips202/fips202.c"
#include "src/fips202/fips202x4.c"
#include "src/fips202/keccakf1600.c"

#include "src/native/aarch64/src/aarch64_zetas.c"
#include "src/native/aarch64/src/polyz_unpack_table.c"
#include "src/native/aarch64/src/rej_uniform_eta_table.c"
#include "src/native/aarch64/src/rej_uniform_table.c"

#include "src/fips202/native/aarch64/src/keccakf1600_round_constants.c"
