"""Stock C2PA camera cost: SHA-256 over the JPEG file and one ECDSA P-256 signature.

Usage: python3 c2pa_stock.py <jpeg_bytes> <sha256|sign>
"sign" reports the mean of 200 signatures to smooth timer noise.
The JPEG-sized buffer and the key are prepared outside the timed region. SHA-256 and the
signature use the system OpenSSL (SHA-2 crypto extensions when present; OPENSSL_armcap=0
selects the portable code). Uses python3-cryptography when installed and falls back to
ctypes against system libcrypto otherwise (same OpenSSL P-256 implementation).
"""
import ctypes
import ctypes.util
import hashlib
import os
import sys
import time

NID_X9_62_PRIME256V1 = 415


def _load_libcrypto():
    for name in ("libcrypto.so.3", "libcrypto.so.1.1", ctypes.util.find_library("crypto")):
        if not name:
            continue
        try:
            lib = ctypes.CDLL(name)
            lib.EC_KEY_new_by_curve_name.argtypes = [ctypes.c_int]
            lib.EC_KEY_new_by_curve_name.restype = ctypes.c_void_p
            lib.EC_KEY_generate_key.argtypes = [ctypes.c_void_p]
            lib.EC_KEY_generate_key.restype = ctypes.c_int
            lib.ECDSA_size.argtypes = [ctypes.c_void_p]
            lib.ECDSA_size.restype = ctypes.c_int
            lib.ECDSA_sign.argtypes = [
                ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p,
            ]
            lib.ECDSA_sign.restype = ctypes.c_int
            lib.ECDSA_verify.argtypes = [
                ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.ECDSA_verify.restype = ctypes.c_int
            lib.EC_KEY_free.argtypes = [ctypes.c_void_p]
            lib.EC_KEY_free.restype = None
            return lib
        except (OSError, AttributeError):
            continue
    return None


def _sign_cryptography(digest, iters):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec, utils

    key = ec.generate_private_key(ec.SECP256R1())
    algo = ec.ECDSA(utils.Prehashed(hashes.SHA256()))
    key.sign(hashlib.sha256(b"warm-up").digest(), algo)
    t0 = time.perf_counter()
    for _ in range(iters):
        sig = key.sign(digest, algo)
    sec = (time.perf_counter() - t0) / iters
    key.public_key().verify(sig, digest, algo)
    return sec, len(sig)


def _sign_libcrypto(digest, iters):
    lib = _load_libcrypto()
    if lib is None:
        sys.exit("c2pa_stock.py: neither python3-cryptography nor system libcrypto EC_KEY API is available")
    key = lib.EC_KEY_new_by_curve_name(NID_X9_62_PRIME256V1)
    if not key or lib.EC_KEY_generate_key(key) != 1:
        sys.exit("c2pa_stock.py: EC_KEY_generate_key failed")
    try:
        max_len = lib.ECDSA_size(key)
        sig = ctypes.create_string_buffer(max_len)
        siglen = ctypes.c_uint(0)
        warm = hashlib.sha256(b"warm-up").digest()
        if lib.ECDSA_sign(0, warm, len(warm), sig, ctypes.byref(siglen), key) != 1:
            sys.exit("c2pa_stock.py: warm-up ECDSA_sign failed")
        t0 = time.perf_counter()
        for _ in range(iters):
            rc = lib.ECDSA_sign(0, digest, len(digest), sig, ctypes.byref(siglen), key)
            if rc != 1:
                sys.exit("c2pa_stock.py: ECDSA_sign failed")
        sec = (time.perf_counter() - t0) / iters
        if lib.ECDSA_verify(0, digest, len(digest), sig.raw[:siglen.value], siglen.value, key) != 1:
            sys.exit("c2pa_stock.py: ECDSA_verify failed")
        return sec, siglen.value
    finally:
        lib.EC_KEY_free(key)


n, what = int(sys.argv[1]), sys.argv[2]
buf = os.urandom(n)
_ = hashlib.sha256(b"warm-up").digest()

if what == "sha256":
    t0 = time.perf_counter()
    digest = hashlib.sha256(buf).digest()
    sec = time.perf_counter() - t0
    out = len(digest)
elif what == "sign":
    digest = hashlib.sha256(buf).digest()
    iters = 200
    try:
        sec, out = _sign_cryptography(digest, iters)
    except ImportError:
        sec, out = _sign_libcrypto(digest, iters)
else:
    sys.exit(f"unknown mode {what}")
print(f"BENCH_CAMERA_SEC={sec:.9f}")
print(f"BENCH_COMMIT_BYTES={out}")
