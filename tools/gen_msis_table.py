#!/usr/bin/env python3
"""Generate tools/msis_table.txt for all 42 registered Zkd edit profiles from Rust source constants.

Usage:
    python3 tools/gen_msis_table.py > tools/msis_table.txt
    python3 tools/gen_msis_table.py --check tools/msis_table.txt
"""

import argparse
from decimal import Decimal
import math
from pathlib import Path
import re
import sys

TOOLS_DIR = Path(__file__).resolve().parent
CRATE_ROOT = TOOLS_DIR.parent / "crates" / "engine"
sys.path.insert(0, str(TOOLS_DIR))
import msis_estimate as me  # noqa: E402

P = 18_446_744_069_414_584_289
HALF_P = (P - 1) // 2
D = 64
LOGQ, EXACT_Q = me.number(str(P))
OP = 27
L1_MAX = 96
L2_SQ_MAX = 252
P_ACC = 0.0327465728
S_JL = math.sqrt(128.0 / 27.37)


def ceil_isqrt(n: int) -> int:
    if n <= 0:
        return 0
    s = math.isqrt(n)
    return s if s * s == n else s + 1


def top_digit_range(log_base: int, digits: int):
    def decomp(val: int) -> int:
        base = 1 << log_base
        half = 1 << (log_base - 1)
        mask = base - 1
        for _ in range(digits - 1):
            rem = val & mask
            digit = rem - base if rem >= half else rem
            val = (val - digit) >> log_base
        return val

    return decomp(-HALF_P), decomp(HALF_P)


def split_z_low_range(base: int):
    return -(base // 2), (base - 1) // 2


def lane_honest_bounds(m: int, r: int, max_abs: int):
    b_f = float(max_abs)
    r_f = float(r)
    md = float(m * D)
    l_2 = 47.0 * math.log(2.0)
    l_h = float(OP) * b_f * math.sqrt(md)
    v_h = md * r_f * float(L2_SQ_MAX) * b_f * b_f
    a_2 = l_h * l_2 / 3.0
    beta_2 = int(math.ceil(a_2 + math.sqrt(a_2 * a_2 + 2.0 * v_h * l_2)))
    wc_beta_sq = (OP * r * max_abs) ** 2 * (m * D)
    beta_sq = min(beta_2 * beta_2, wc_beta_sq)

    l_inf = 47.0 * math.log(2.0) + math.log(md)
    m_1 = float(L1_MAX) * b_f
    v_1_inf = (128.0 / P_ACC) * b_f * b_f
    a_inf = m_1 * l_inf / 3.0
    t_inf = int(math.ceil(a_inf + math.sqrt(a_inf * a_inf + 2.0 * r_f * v_1_inf * l_inf)))
    wc_linf = r * L1_MAX * max_abs
    return beta_sq, min(t_inf, wc_linf)


def cam_blind_cols(kappa: int) -> int:
    return 32 * kappa + 5


def crt_blind_cols(kappa: int, ell_b: int) -> int:
    return (64 * kappa + 162 + ell_b - 1) // ell_b


def packed_fq4_rings(scalars: int) -> int:
    return (scalars + 15) // 16


def exact_norm_num_vars(base_rings: int) -> int:
    entries = max(base_rings * D, 64)
    p2 = 1 << (entries - 1).bit_length()
    return max(6, p2.bit_length() - 1)


def root_side_l2_sq_bound(kappa: int, r: int, m: int, split_base: int, beta_2: int) -> int:
    t_sq = 8 * kappa * r * D * 128 * 128
    w_sq = 32 * r * D * 128 * 128
    lo, hi = split_z_low_range(split_base)
    z0_abs = max(abs(lo), abs(hi))
    z0_sq = m * D * z0_abs * z0_abs
    z0_norm_f = math.sqrt(float(z0_sq))
    z1_norm_f = (float(beta_2) + z0_norm_f) / float(split_base)
    z1_sq = int(math.ceil(z1_norm_f * z1_norm_f))
    return t_sq + w_sq + z0_sq + z1_sq


def parse_rust_constants():
    """Extract authoritative constants and schedules directly from crates/engine/src/{compress,fold,profile}.rs."""
    comp_src = (CRATE_ROOT / "src" / "compress.rs").read_text(encoding="utf-8")
    fold_src = (CRATE_ROOT / "src" / "fold.rs").read_text(encoding="utf-8")
    prof_src = (CRATE_ROOT / "src" / "profile.rs").read_text(encoding="utf-8")

    def grab_const(src: str, name: str) -> int:
        m = re.search(rf"\bconst\s+{name}\s*:\s*\w+\s*=\s*([0-9_]+)\s*;", src)
        if not m:
            raise RuntimeError(f"missing constant {name}")
        return int(m.group(1).replace("_", ""))

    consts = {
        "DEFAULT_KAPPA_DW": grab_const(comp_src, "DEFAULT_KAPPA_DW"),
        "DEFAULT_KAPPA_ALG": grab_const(comp_src, "DEFAULT_KAPPA_ALG"),
        "ROOT_BLIND_BITS": grab_const(comp_src, "ROOT_BLIND_BITS"),
        "DEFAULT_KAPPA_REM": grab_const(comp_src, "DEFAULT_KAPPA_REM"),
        "DEFAULT_KAPPA_BREM": grab_const(comp_src, "DEFAULT_KAPPA_BREM"),
        "DEFAULT_KAPPA_DREM": grab_const(comp_src, "DEFAULT_KAPPA_DREM"),
        "CROP_Z_SPLIT_BASE": grab_const(comp_src, "CROP_Z_SPLIT_BASE"),
        "REM_Z_SPLIT_BASE": grab_const(comp_src, "REM_Z_SPLIT_BASE"),
        "HC_30MP_REM_Z_SPLIT_BASE": grab_const(prof_src, "HC_30MP_REM_Z_SPLIT_BASE"),
    }

    # Parse non-ZK TerminalParams::hc_*
    term_map = {}
    for m in re.finditer(
        r"pub fn (hc_[a-z0-9_]+)\(pp_seed: &\[u8; 32\]\) -> Self \{\s*Self \{\s*"
        r"r_term:\s*([0-9_]+),\s*kappa_term:\s*([0-9_]+),.*?beta_term_2:\s*([0-9_]+),\s*beta_term_inf:\s*([0-9_]+)",
        fold_src,
        re.S,
    ):
        fn_name = m.group(1)
        term_map[fn_name] = (
            int(m.group(2).replace("_", "")),
            int(m.group(3).replace("_", "")),
            int(m.group(4).replace("_", "")),
            int(m.group(5).replace("_", "")),
        )

    # Parse non-ZK Schedule::hc_*
    nonzk_scheds = {}
    sched_block = fold_src[fold_src.index("pub struct Schedule {") :]
    for m in re.finditer(
        r"pub fn (hc_[a-z0-9_]+)\(pp_seed: &\[u8; 32\]\) -> Self \{\s*"
        r"let specs:\s*&\[\([^\]]+\]\s*=\s*&\[(.*?)\];",
        sched_block,
        re.S,
    ):
        fn_name = m.group(1)
        tuples = []
        for tm in re.finditer(
            r"\(\s*([0-9_]+)\s*,\s*([0-9_]+)\s*,\s*([0-9_]+)\s*,\s*([0-9_]+)\s*,\s*([0-9_]+)\s*,\s*([0-9_]+)\s*,\s*([0-9_]+)\s*\)",
            m.group(2),
        ):
            tuples.append(tuple(int(tm.group(i).replace("_", "")) for i in range(2, 8)))
        nonzk_scheds[fn_name] = tuples

    # Parse ZK terminal parameters in Schedule::zk_6level_with_ranks
    # The registered ZK schedules call `try_zk_6level(..., kappa_term, kappa_mu)` with literal
    # terminal ranks; `try_zk_6level` sets the terminal mask radix `blind_bits_mu`.
    zt_m = re.search(
        r"Self::try_zk_6level\(n_0,\s*beta_0,\s*pp_seed,\s*r_sched,\s*level_ranks,\s*([0-9_]+),\s*([0-9_]+)\)",
        sched_block,
    )
    bb_m = re.search(
        r"ZkTerminalParams::default_r3\(pp_seed,\s*7,\s*kappa_term,\s*kappa_mu\);\s*"
        r"zt\.blind_bits_mu\s*=\s*([0-9_]+);",
        sched_block,
    )
    if not zt_m or not bb_m:
        raise RuntimeError("missing registered ZK terminal ranks in zk_6level_with_ranks / try_zk_6level")
    zk_kt = int(zt_m.group(1).replace("_", ""))
    zk_km = int(zt_m.group(2).replace("_", ""))
    zk_bb_mu = int(bb_m.group(1).replace("_", ""))

    def parse_rank_array(fn_name: str):
        m = re.search(
            rf"pub fn {fn_name}\(.*?\[(\([0-9_,\s]+\)(?:,\s*\([0-9_,\s]+\)){{5}})\]",
            sched_block,
            re.S,
        )
        if not m:
            raise RuntimeError(f"missing {fn_name}")
        return [
            tuple(int(x.strip().replace("_", "")) for x in tup.split(","))
            for tup in re.findall(r"\(([0-9_,\s]+)\)", m.group(1))
        ]

    zk_crop_ranks = parse_rank_array("zk_crop_6level")
    zk_noncrop_ranks = parse_rank_array("zk_noncrop_6level")

    zk_r_scheds = {}
    for m in re.finditer(
        r"pub fn (hc_[a-z0-9_]+_zk)\(pp_seed: &\[u8; 32\], n_0: usize, beta_0: u64\) -> Self \{\s*"
        r"Self::(zk_(?:non)?crop_6level)\(n_0, beta_0, pp_seed, \[([0-9_,\s]+)\]\)",
        sched_block,
    ):
        r_arr = [int(x.strip().replace("_", "")) for x in m.group(3).split(",")]
        zk_r_scheds[m.group(1)] = (m.group(2), r_arr)

    return consts, term_map, nonzk_scheds, (zk_kt, zk_km, zk_bb_mu), zk_crop_ranks, zk_noncrop_ranks, zk_r_scheds


CAMS = {
    "30mp": {"kappa": 12, "kappa2": 5, "m": 8192, "r": 172},
    "12mp": {"kappa": 12, "kappa2": 5, "m": 4096, "r": 138},
    "3mp": {"kappa": 12, "kappa2": 5, "m": 1024, "r": 144},
}

# (m_rem, r_plane, l_planes) matching EditProfile::hc_* in crates/engine/src/profile.rs
REM_GEOMS = {
    ("grayscale", "30mp"): (16384, 29, 7),
    ("boxblur", "30mp"): (32768, 43, 4),
    ("resize_1080p", "30mp"): (16384, 6, 21),
    ("downscale2x", "30mp"): (8192, 43, 2),
    ("grayscale", "12mp"): (8192, 23, 7),
    ("boxblur", "12mp"): (16384, 35, 4),
    ("resize_1080p", "12mp"): (16384, 6, 21),
    ("downscale2x", "12mp"): (4096, 35, 2),
    ("grayscale", "3mp"): (2048, 24, 7),
    ("boxblur", "3mp"): (4096, 36, 4),
    ("resize", "3mp"): (4096, 9, 20),
    ("downscale2x", "3mp"): (2048, 18, 2),
}

# Exact ordering matching REGISTERED_EDIT_PROFILE_IDS in crates/engine/src/profile.rs
REGISTERED_PROFILES = [
    # 21 non-ZK profiles
    ("hc_crop_30mp", "crop", "30mp", False, "hc_crop_30mp"),
    ("hc_crop_12mp", "crop", "12mp", False, "hc_crop_12mp"),
    ("hc_crop_3mp", "crop", "3mp", False, "hc_crop_3mp"),
    ("hc_grayscale_30mp", "grayscale", "30mp", False, "hc_grayscale_30mp"),
    ("hc_boxblur_30mp", "boxblur", "30mp", False, "hc_boxblur_30mp"),
    ("hc_resize_1080p_30mp", "resize_1080p", "30mp", False, "hc_resize_1080p_30mp"),
    ("hc_grayscale_12mp", "grayscale", "12mp", False, "hc_grayscale_12mp"),
    ("hc_boxblur_12mp", "boxblur", "12mp", False, "hc_boxblur_12mp"),
    ("hc_resize_1080p_12mp", "resize_1080p", "12mp", False, "hc_resize_1080p_12mp"),
    ("hc_grayscale_3mp", "grayscale", "3mp", False, "hc_grayscale_3mp"),
    ("hc_boxblur_3mp", "boxblur", "3mp", False, "hc_boxblur_3mp"),
    ("hc_resize_3mp", "resize", "3mp", False, "hc_resize_3mp"),
    ("hc_redact_30mp", "redact", "30mp", False, "hc_crop_30mp"),
    ("hc_redact_12mp", "redact", "12mp", False, "hc_crop_12mp"),
    ("hc_redact_3mp", "redact", "3mp", False, "hc_crop_3mp"),
    ("hc_crop_redact_30mp", "crop_redact", "30mp", False, "hc_crop_30mp"),
    ("hc_crop_redact_12mp", "crop_redact", "12mp", False, "hc_crop_12mp"),
    ("hc_crop_redact_3mp", "crop_redact", "3mp", False, "hc_crop_3mp"),
    ("hc_downscale2x_30mp", "downscale2x", "30mp", False, "hc_downscale2x_30mp"),
    ("hc_downscale2x_12mp", "downscale2x", "12mp", False, "hc_downscale2x_12mp"),
    ("hc_downscale2x_3mp", "downscale2x", "3mp", False, "hc_downscale2x_3mp"),
    # 21 ZK profiles
    ("hc_crop_30mp_zk", "crop", "30mp", True, "hc_crop_30mp_zk"),
    ("hc_crop_12mp_zk", "crop", "12mp", True, "hc_crop_12mp_zk"),
    ("hc_crop_3mp_zk", "crop", "3mp", True, "hc_crop_3mp_zk"),
    ("hc_grayscale_30mp_zk", "grayscale", "30mp", True, "hc_grayscale_30mp_zk"),
    ("hc_boxblur_30mp_zk", "boxblur", "30mp", True, "hc_boxblur_30mp_zk"),
    ("hc_resize_1080p_30mp_zk", "resize_1080p", "30mp", True, "hc_resize_1080p_30mp_zk"),
    ("hc_grayscale_12mp_zk", "grayscale", "12mp", True, "hc_grayscale_12mp_zk"),
    ("hc_boxblur_12mp_zk", "boxblur", "12mp", True, "hc_boxblur_12mp_zk"),
    ("hc_resize_1080p_12mp_zk", "resize_1080p", "12mp", True, "hc_resize_1080p_12mp_zk"),
    ("hc_grayscale_3mp_zk", "grayscale", "3mp", True, "hc_grayscale_3mp_zk"),
    ("hc_boxblur_3mp_zk", "boxblur", "3mp", True, "hc_boxblur_3mp_zk"),
    ("hc_resize_3mp_zk", "resize", "3mp", True, "hc_resize_3mp_zk"),
    ("hc_redact_30mp_zk", "redact", "30mp", True, "hc_crop_30mp_zk"),
    ("hc_redact_12mp_zk", "redact", "12mp", True, "hc_crop_12mp_zk"),
    ("hc_redact_3mp_zk", "redact", "3mp", True, "hc_crop_3mp_zk"),
    ("hc_crop_redact_30mp_zk", "crop_redact", "30mp", True, "hc_crop_30mp_zk"),
    ("hc_crop_redact_12mp_zk", "crop_redact", "12mp", True, "hc_crop_12mp_zk"),
    ("hc_crop_redact_3mp_zk", "crop_redact", "3mp", True, "hc_crop_3mp_zk"),
    ("hc_downscale2x_30mp_zk", "downscale2x", "30mp", True, "hc_downscale2x_30mp_zk"),
    ("hc_downscale2x_12mp_zk", "downscale2x", "12mp", True, "hc_downscale2x_12mp_zk"),
    ("hc_downscale2x_3mp_zk", "downscale2x", "3mp", True, "hc_downscale2x_3mp_zk"),
]


def compute_profile_instances(prof_tuple, parsed):
    consts, term_map, nonzk_scheds, (zk_kt, zk_km, zk_bb_mu), zk_crop_ranks, zk_noncrop_ranks, zk_r_scheds = parsed
    prof_name, edit, res, is_zk, sched_fn = prof_tuple
    cam = CAMS[res]
    is_rem = edit not in ("crop", "redact", "crop_redact")
    kappa_dw = consts["DEFAULT_KAPPA_DW"]
    kappa_alg = consts["DEFAULT_KAPPA_ALG"]
    bb_root = consts["ROOT_BLIND_BITS"]

    if not is_zk:
        sb_v = (
            consts["HC_30MP_REM_Z_SPLIT_BASE"]
            if (is_rem and res == "30mp")
            else consts["CROP_Z_SPLIT_BASE"]
        )
        beta_sq_v, _ = lane_honest_bounds(cam["m"], cam["r"], 128)
        sq = root_side_l2_sq_bound(cam["kappa"], cam["r"], cam["m"], sb_v, ceil_isqrt(beta_sq_v))
        n_0 = 8 * cam["kappa"] * cam["r"] + 32 * cam["r"] + 2 * cam["m"]
        rem_info = None
        if is_rem:
            m_rem, r_plane, l_planes = REM_GEOMS[(edit, res)]
            r_rem = r_plane * l_planes
            kr = consts["DEFAULT_KAPPA_REM"]
            kbr = consts["DEFAULT_KAPPA_BREM"]
            kdr = consts["DEFAULT_KAPPA_DREM"]
            sb_rem = consts["REM_Z_SPLIT_BASE"]
            rem_beta_sq, _ = lane_honest_bounds(m_rem, r_rem, 1)
            sq += root_side_l2_sq_bound(kr, r_rem, m_rem, sb_rem, ceil_isqrt(rem_beta_sq))
            n_0 += 8 * kr * r_rem + 32 * r_rem + 2 * m_rem
            rem_info = (kr, kbr, kdr, m_rem, r_rem, sb_rem)
        beta_0 = ceil_isqrt(sq)
        w_0 = S_JL * float(beta_0)

        instances = []
        z_v_ext = math.sqrt(1.0 + float(sb_v) ** 2) * w_0
        cam_a0_rad = int(math.ceil(2.0 * z_v_ext + 2.0 * OP * 128.0 * math.sqrt(float(D * cam["m"]))))
        cam_bv_rad = int(math.ceil(w_0 + math.sqrt(64.0 * 8.0 * cam["kappa"] * cam["r"] * 16384.0)))
        root_outer = int(math.ceil(2.0 * w_0))
        instances.append(("cam_A0", cam["kappa"], cam["m"], cam_a0_rad))
        instances.append(("cam_Bv", cam["kappa2"], 8 * cam["kappa"] * cam["r"], cam_bv_rad))
        instances.append(("ed_Dw", kappa_dw, 32 * cam["r"], root_outer))
        if rem_info is not None:
            kr, kbr, kdr, m_rem, r_rem, sb_rem = rem_info
            a_rem_rad = int(math.ceil(8.0 * OP * math.sqrt(1.0 + float(sb_rem) ** 2) * w_0))
            instances.append(("ed_Arem", kr, m_rem, a_rem_rad))
            instances.append(("ed_Brem", kbr, 8 * kr * r_rem, root_outer))
            instances.append(("ed_Drem", kdr, 32 * r_rem, root_outer))

        n_cur = n_0
        beta_cur = beta_0
        for idx, (r, ka, kb, kd, bz, beta_out) in enumerate(nonzk_scheds[sched_fn]):
            l = idx + 1
            m = (n_cur + r - 1) // r
            w_prev = S_JL * float(beta_cur)
            w_l = S_JL * float(beta_out)
            z_ext = math.sqrt(1.0 + float(bz) ** 2) * w_l
            a_rad = int(math.ceil(max(8.0 * OP * z_ext, 2.0 * z_ext + 4.0 * OP * w_prev)))
            outer_rad = int(math.ceil(2.0 * w_l))
            instances.append((f"fold{l}_A", ka, m, a_rad))
            instances.append((f"fold{l}_B", kb, 6 * ka * r, outer_rad))
            instances.append((f"fold{l}_D", kd, 3 * r * (r + 1), outer_rad))
            n_cur = 2 * m + 6 * ka * r + 3 * r * (r + 1)
            beta_cur = beta_out

        r_term, kappa_term, bt2, _ = term_map[sched_fn]
        m_term = (n_cur + r_term - 1) // r_term
        w_last = S_JL * float(beta_cur)
        term_rad = int(math.ceil(max(8.0 * OP * float(bt2), 2.0 * float(bt2) + 4.0 * OP * w_last)))
        instances.append(("term_A", kappa_term, m_term, term_rad))
        return instances

    # ZK profile
    sb_v = consts["CROP_Z_SPLIT_BASE"]
    ell_m = cam["m"].bit_length() - 1
    ell_r = (1 << (cam["r"] - 1).bit_length()).bit_length() - 1
    ell_v = 6 + ell_m + ell_r
    v_t_len = 8 * cam["kappa"] * cam["r"]
    v_w_len = 32 * cam["r"]
    m_v = cam["m"]
    m_cam_blind = cam_blind_cols(cam["kappa2"])
    m_vw_blind = crt_blind_cols(kappa_dw, bb_root)
    m_alg_blind = crt_blind_cols(kappa_alg, bb_root)
    sc1_scalars = 1 + 2 * ell_v
    base_n0 = v_t_len + v_w_len + 2 * m_v + m_cam_blind + m_vw_blind + m_alg_blind + 1
    sc2_scalars = 0
    rem_zk = None
    if is_rem:
        m_rem, r_plane, l_planes = REM_GEOMS[(edit, res)]
        r_rem = r_plane * l_planes
        kr = consts["DEFAULT_KAPPA_REM"]
        kbr = consts["DEFAULT_KAPPA_BREM"]
        kdr = consts["DEFAULT_KAPPA_DREM"]
        sb_rem = consts["REM_Z_SPLIT_BASE"]
        ell_w = 6 + (m_rem.bit_length() - 1) + ((1 << (r_plane - 1).bit_length()).bit_length() - 1)
        rem_t_len = 8 * kr * r_rem
        rem_w_len = 32 * r_rem
        m_brem_blind = crt_blind_cols(kbr, bb_root)
        m_vrem_blind = crt_blind_cols(kdr, bb_root)
        base_n0 += rem_t_len + rem_w_len + 2 * m_rem + m_brem_blind + m_vrem_blind
        sc2_scalars = 4 + 3 * ell_w + l_planes
        rem_zk = (kr, kbr, kdr, m_rem, r_rem, sb_rem, rem_t_len, rem_w_len, m_brem_blind, m_vrem_blind)

    ell = exact_norm_num_vars(base_n0)
    while True:
        k_alg = sc1_scalars + (4 + 3 * ell) + sc2_scalars
        m_alg_rings = packed_fq4_rings(k_alg)
        m_alg_hat_len = 8 * m_alg_rings
        n_0 = base_n0 + m_alg_hat_len
        if n_0 * D <= (1 << ell):
            break
        ell += 1

    tmin8, tmax8 = top_digit_range(8, 8)
    per8 = 7 * 128 * 128 + max(abs(tmin8), abs(tmax8)) ** 2
    t_sq = v_t_len * D * 128 * 128
    w_sq = 4 * cam["r"] * D * per8
    beta_2_v_wc = ceil_isqrt((OP * cam["r"] * 128) ** 2 * (m_v * D))
    lo, hi = split_z_low_range(sb_v)
    z0_sq = m_v * D * (max(abs(lo), abs(hi)) ** 2)
    z1_norm = (beta_2_v_wc + ceil_isqrt(z0_sq) + sb_v - 1) // sb_v
    total_sq = (
        t_sq
        + w_sq
        + z0_sq
        + z1_norm * z1_norm
        + m_cam_blind * D * 4
        + m_vw_blind * D * (1 << (bb_root - 1)) ** 2
        + m_alg_rings * D * per8
        + m_alg_blind * D * (1 << (bb_root - 1)) ** 2
    )
    if rem_zk is not None:
        kr, kbr, kdr, m_rem, r_rem, sb_rem, rem_t_len, rem_w_len, m_brem_blind, m_vrem_blind = rem_zk
        beta_2_rem_wc = ceil_isqrt((OP * r_rem) ** 2 * (m_rem * D))
        rlo, rhi = split_z_low_range(sb_rem)
        rz0_sq = m_rem * D * (max(abs(rlo), abs(rhi)) ** 2)
        rz1_norm = (beta_2_rem_wc + ceil_isqrt(rz0_sq) + sb_rem - 1) // sb_rem
        total_sq += (
            rem_t_len * D * 128 * 128
            + 4 * r_rem * D * per8
            + rz0_sq
            + rz1_norm * rz1_norm
            + (m_brem_blind + m_vrem_blind) * D * (1 << (bb_root - 1)) ** 2
        )
    beta_0 = ceil_isqrt(total_sq)
    w_0 = float(beta_0)

    instances = []
    z_v_ext = math.sqrt(1.0 + float(sb_v) ** 2) * w_0
    cam_a0_rad = int(math.ceil(2.0 * z_v_ext + 2.0 * OP * 128.0 * math.sqrt(float(D * m_v))))
    cam_bv_rad = int(
        math.ceil(w_0 + math.sqrt(64.0 * (8.0 * cam["kappa"] * cam["r"] * 16384.0 + 4.0 * m_cam_blind)))
    )
    root_outer = int(math.ceil(2.0 * w_0))
    instances.append(("cam_A0", cam["kappa"], m_v, cam_a0_rad))
    instances.append(("cam_Bv|Bv_blind", cam["kappa2"], v_t_len + m_cam_blind, cam_bv_rad))
    instances.append(("ed_Dw|Dw_blind", kappa_dw, v_w_len + m_vw_blind, root_outer))
    instances.append(("ed_Dalg|Dalg_blind", kappa_alg, m_alg_hat_len + m_alg_blind, root_outer))
    if rem_zk is not None:
        kr, kbr, kdr, m_rem, r_rem, sb_rem, rem_t_len, rem_w_len, m_brem_blind, m_vrem_blind = rem_zk
        a_rem_rad = int(math.ceil(8.0 * OP * math.sqrt(1.0 + float(sb_rem) ** 2) * w_0))
        instances.append(("ed_Arem", kr, m_rem, a_rem_rad))
        instances.append(("ed_Brem|Brem_blind", kbr, rem_t_len + m_brem_blind, root_outer))
        instances.append(("ed_Drem|Drem_blind", kdr, rem_w_len + m_vrem_blind, root_outer))

    kind_fn, r_sched = zk_r_scheds[sched_fn]
    level_ranks = zk_crop_ranks if kind_fn == "zk_crop_6level" else zk_noncrop_ranks
    specs = [
        (11, 6, 2048, 10, True),
        (11, 6, 2048, 10, True),
        (11, 6, 1024, 9, True),
        (11, 6, 512, 8, True),
        (9, 8, 256, 7, True),
        (13, 5, None, 13, False),
    ]
    n_cur = n_0
    beta_cur = beta_0
    for idx in range(6):
        l = idx + 1
        ka, kb, kd = level_ranks[idx]
        lb, dg, sb, bb, hn = specs[idx]
        r = r_sched[idx]
        m = (n_cur + r - 1) // r
        z_total = (2 if sb is not None else 1) * m
        t_hat_len = dg * ka * r
        g_lift_hat_len = 3 * dg
        jl_msg_len = 10 * dg
        h_count = r * (r + 1) // 2
        h_hat_len = dg * h_count
        r_b_len = crt_blind_cols(kb, bb)
        r_d_len = crt_blind_cols(kd, bb)
        base_nv = z_total + t_hat_len + g_lift_hat_len + jl_msg_len + h_hat_len + r_b_len + r_d_len + 1
        if hn:
            ell_n = exact_norm_num_vars(base_nv)
            while True:
                m_norm_rings = packed_fq4_rings(3 * ell_n + 4)
                m_norm_hat_len = m_norm_rings * dg
                n_out = base_nv + m_norm_hat_len
                if n_out * D <= (1 << ell_n):
                    break
                ell_n += 1
        else:
            m_norm_rings = 0
            m_norm_hat_len = 0
            n_out = base_nv

        tmin, tmax = top_digit_range(lb, dg)
        per_c = (dg - 1) * ((1 << (lb - 1)) ** 2) + max(abs(tmin), abs(tmax)) ** 2
        decomp_sq = ((ka * r + 3 + m_norm_rings + 8 + h_count) * D + 12) * per_c + 1
        blind_sq = (r_b_len + r_d_len) * D * ((1 << (bb - 1)) ** 2)
        z_sq_unsplit = (OP * OP) * r * beta_cur * beta_cur
        if sb is not None:
            slo, shi = split_z_low_range(sb)
            sz0_sq = m * D * (max(abs(slo), abs(shi)) ** 2)
            sz1_norm = (ceil_isqrt(z_sq_unsplit) + ceil_isqrt(sz0_sq) + sb - 1) // sb
            z_sq = sz0_sq + sz1_norm * sz1_norm
        else:
            z_sq = z_sq_unsplit
        beta_out = ceil_isqrt(decomp_sq + blind_sq + z_sq)

        w_prev = float(beta_cur)
        w_l = float(beta_out)
        z_ext = math.sqrt(1.0 + float(sb) ** 2) * w_l if sb is not None else w_l
        a_rad = int(math.ceil(max(8.0 * OP * z_ext, 2.0 * z_ext + 4.0 * OP * w_prev)))
        outer_rad = int(math.ceil(2.0 * w_l))
        u1_w = t_hat_len + g_lift_hat_len + m_norm_hat_len + jl_msg_len + r_b_len
        u2_w = h_hat_len + r_d_len
        instances.append((f"fold{l}_A", ka, m, a_rad))
        instances.append((f"fold{l}_B|B_blind", kb, u1_w, outer_rad))
        instances.append((f"fold{l}_D|D_blind", kd, u2_w, outer_rad))
        n_cur = n_out
        beta_cur = beta_out

    # Level 7 ZK terminal
    ell_norm_6 = (1 << (n_cur * D - 1).bit_length()).bit_length() - 1
    m_norm_rings = packed_fq4_rings(3 * ell_norm_6 + 4)
    aux_len = 50 + 15 + m_norm_rings * 5
    m_term = max((aux_len + n_cur + 2) // 3, 50)
    m_bt = crt_blind_cols(zk_kt, 17)
    mu_hat_len = 64
    m_bmu = crt_blind_cols(zk_km, zk_bb_mu)

    tmin_a, tmax_a = top_digit_range(13, 5)
    per_aux = 4 * (4096 ** 2) + max(abs(tmin_a), abs(tmax_a)) ** 2
    aux_sq = ((8 + 3 + m_norm_rings) * D + 12) * per_aux + 1
    beta_6_tot = ceil_isqrt(beta_cur * beta_cur + aux_sq)
    beta_mu = ceil_isqrt(8 * D * per8)

    rej1_sigma = lambda v_sq: ceil_isqrt((98 * v_sq + 3) // 4)
    b_cap = lambda tn, td, dim, sig: math.isqrt((tn * tn * dim * sig * sig) // (td * td))
    sigma_s = rej1_sigma((OP * OP) * 3 * beta_6_tot * beta_6_tot)
    sigma_rt = rej1_sigma(((3 * OP) ** 2) * ((1 << 16) ** 2) * (m_bt * D))
    sigma_mu = rej1_sigma((OP * OP) * beta_mu * beta_mu)
    sigma_rmu = rej1_sigma((OP * OP) * ((1 << (zk_bb_mu - 1)) ** 2) * (m_bmu * D))

    b_z_s = b_cap(27, 25, m_term * D, sigma_s)
    b_z_rt = b_cap(9, 8, m_bt * D, sigma_rt)
    b_z_mu = b_cap(1163, 1000, mu_hat_len * D, sigma_mu)
    b_z_rmu = b_cap(139, 125, m_bmu * D, sigma_rmu)

    a_term_rad = int(math.ceil(8.0 * OP * math.hypot(float(b_z_s), float(b_z_rt))))
    d_term_rad = int(math.ceil(8.0 * OP * math.hypot(float(b_z_mu), float(b_z_rmu))))
    instances.append(("term_A|E", zk_kt, m_term + m_bt, a_term_rad))
    instances.append(("term_D|ED", zk_km, mu_hat_len + m_bmu, d_term_rad))
    return instances


BAYER_ROWS = [
    # (table profile name, BayerDesign constant in crates/engine/src/bayer.rs, entries per pixel, center)
    ("zd_bayer_12mp_zk", "BAYER_12MP_ZK", 2, 64),
    ("zd_bayer_30mp_zk", "BAYER_30MP_ZK", 2, 64),
    ("zd_raw14_12mp_k12_5", "RAW14_12MP_AT_LIMB_RANKS", 1, 8192),
    ("zd_raw14_30mp_k12_5", "RAW14_30MP_AT_LIMB_RANKS", 1, 8192),
    ("zd_raw14_12mp_k15_7", "RAW14_12MP_MIN_RANKS", 1, 8192),
    ("zd_raw14_30mp_k16_8", "RAW14_30MP_MIN_RANKS", 1, 8192),
]


def parse_bayer_designs():
    src = (CRATE_ROOT / "src" / "bayer.rs").read_text(encoding="utf-8")
    designs = {}
    for m in re.finditer(
        r"pub const ([A-Z0-9_]+): BayerDesign\s*=\s*BayerDesign\s*\{\s*width:\s*([0-9_]+),\s*height:\s*([0-9_]+),"
        r"\s*kappa:\s*([0-9_]+),\s*kappa2:\s*([0-9_]+),?\s*\}",
        src,
    ):
        designs[m.group(1)] = tuple(int(m.group(i).replace("_", "")) for i in range(2, 6))
    return designs


def camera_layout_for_entries(entries: int):
    """the RGB profile builder's rule: m_v the largest power of two <= n/128 (at least 64), r_v = ceil(n/m_v)."""
    n = -(-entries // D)
    target = max(n // 128, 1)
    m = max(1 << (target.bit_length() - 1), 64)
    return m, -(-n // m)


def camera_root_beta0(m: int, r: int, kappa: int, kappa2: int, center: int, sb: int, bb: int) -> int:
    """W_0 of the camera opening's share of a ZK root witness (crop root without remainder)."""
    tmin8, tmax8 = top_digit_range(8, 8)
    per8 = 7 * 128 * 128 + max(abs(tmin8), abs(tmax8)) ** 2
    ell_v = 6 + (m.bit_length() - 1) + ((1 << (r - 1).bit_length()).bit_length() - 1)
    v_t_len = 8 * kappa * r
    m_cam_blind = cam_blind_cols(kappa2)
    m_vw_blind = crt_blind_cols(6, bb)
    m_alg_blind = crt_blind_cols(6, bb)
    base_n0 = v_t_len + 32 * r + 2 * m + m_cam_blind + m_vw_blind + m_alg_blind + 1
    ell = exact_norm_num_vars(base_n0)
    while True:
        m_alg_rings = packed_fq4_rings((1 + 2 * ell_v) + (4 + 3 * ell))
        if (base_n0 + 8 * m_alg_rings) * D <= (1 << ell):
            break
        ell += 1
    z_wc = ceil_isqrt((OP * r * center) ** 2 * (m * D))
    lo, hi = split_z_low_range(sb)
    z0_sq = m * D * max(abs(lo), abs(hi)) ** 2
    z1 = (z_wc + ceil_isqrt(z0_sq) + sb - 1) // sb
    half = (1 << (bb - 1)) ** 2
    total = (
        v_t_len * D * 128 * 128
        + 4 * r * D * per8
        + z0_sq
        + z1 * z1
        + m_cam_blind * D * 4
        + m_vw_blind * D * half
        + m_alg_rings * D * per8
        + m_alg_blind * D * half
    )
    return ceil_isqrt(total)


def bayer_instances(design, per_pixel: int, center: int, consts):
    width, height, kappa, kappa2 = design
    sb = consts["CROP_Z_SPLIT_BASE"]
    m, r = camera_layout_for_entries(per_pixel * width * height)
    w_0 = camera_root_beta0(m, r, kappa, kappa2, center, sb, consts["ROOT_BLIND_BITS"])
    m_cam_blind = cam_blind_cols(kappa2)
    z_v_ext = math.sqrt(1.0 + float(sb) ** 2) * float(w_0)
    honest_a0 = 2.0 * OP * float(center) * math.sqrt(float(D * m))
    honest_bv = math.sqrt(64.0 * (8.0 * kappa * r * 16384.0 + 4.0 * m_cam_blind))
    bv_w = 8 * kappa * r + m_cam_blind
    insts = [
        ("cam_A0", kappa, m, int(math.ceil(2.0 * z_v_ext + honest_a0)), True),
        ("cam_Bv|Bv_blind", kappa2, bv_w, int(math.ceil(float(w_0) + honest_bv)), True),
        ("cam_A0[2s]", kappa, m, int(math.ceil(8.0 * OP * z_v_ext)), False),
        ("cam_Bv|Bv_blind[2s]", kappa2, bv_w, int(math.ceil(2.0 * float(w_0))), False),
    ]
    return (m, r, w_0), insts


def generate_table_text() -> str:
    parsed = parse_rust_constants()
    summary_rows = []
    body_lines = []
    total_matrices = 0
    for prof_tuple in REGISTERED_PROFILES:
        prof_name = prof_tuple[0]
        insts = compute_profile_instances(prof_tuple, parsed)
        prof_min = None
        for mname, rk, wd, rad in insts:
            total_matrices += 1
            log_rad = math.log2(float(rad))
            status, b, w, _ld, _norm = me.estimate(
                rk, D, LOGQ, log_rad, None, exact_q=EXACT_Q, exact_beta=Decimal(rad)
            )
            if status != "ok" or b < 500:
                raise RuntimeError(
                    f"MSIS gate failure on {prof_name}/{mname}: status={status} b={b} rank={rk} l2={rad}"
                )
            cls_bits = 0.292 * b
            q_bits = 0.265 * b
            rad_cell = f"{rad:15d} (2^{log_rad:6.3f})"
            body_lines.append(
                f"{prof_name:24s} | {mname:18s} | {rk:4d} | {wd:6d} | {rad_cell:>28s} | {b:4d} | {w:4d} | {cls_bits:9.3f} | {q_bits:7.3f}"
            )
            cand = (b, mname, rk, wd, rad)
            if prof_min is None or cand[0] < prof_min[0]:
                prof_min = cand
        summary_rows.append((prof_name, prof_tuple[3], len(insts), *prof_min))

    lines = [
        "# Generated from authoritative Rust constants in crates/engine/src/{compress,fold,profile}.rs",
        "# via: python3 tools/gen_msis_table.py > tools/msis_table.txt",
        "# Estimator: tools/msis_estimate.py (CN11 root-Hermite + ADPS16 Core-SVP: 0.292*b classical, 0.265*b quantum)",
        "# Ring & Modulus: R_q = Z_q[X]/(X^64 + 1), d = 64, q = 18446744069414584289 = 2^64 - 2^32 - 31;",
        "# unlimited ring columns (cols=None, strictly conservative lower bound on BKZ block size b).",
        "# Extraction slack: s_JL = sqrt(128 / 27.37) = 2.162557113033 (non-ZK); s_norm = 1.0 (ZK exact-norm sum-check).",
        "# Honest-camera one-sided radii: R_{A0} = ceil(2*Z_{0,v} + 2*27*128*sqrt(64*m_v)),",
        "#   R_{Bv} = ceil(W_0 + sqrt(64*(8*kappa_cam*r_v*128^2 + 4*m_cam_blind))).",
        "# Fold/terminal radii: R_{outer} = ceil(2*W_l), R_{A,l} = ceil(max(8*27*Z_{ext,l}, 2*Z_{ext,l} + 4*27*W_{l-1})),",
        "#   non-ZK R_{term} = ceil(max(8*27*beta_term_2, 2*beta_term_2 + 4*27*W_5)),",
        "#   ZK R_{term,A|E} = ceil(8*27*hypot(B_{z,s}, B_{z,rt})), R_{term,D|ED} = ceil(8*27*hypot(B_{z,mu}, B_{z,rmu})).",
        f"# Gate invariant: EVERY matrix of EVERY registered profile (42 profiles, {total_matrices} matrices) has b >= 500 (>= 132.50 quantum bits).",
        "",
        "Reference Core-SVP Grid (q=18446744069414584289; d=64; unlimited ring columns; entries b/classical/quantum):",
        "rank | 2^30 | 2^33 | 2^36.3 | 2^38 | 2^40",
        "-" * 108,
    ]

    exps = ["30", "33", "36.3", "38", "40"]
    ref_ranks = [12, 13, 14, 15, 16, 17, 18, 19, 20, 4, 5, 6]
    for rk in ref_ranks:
        cells = []
        for ex in exps:
            lb, exact_b = me.number(f"2^{ex}")
            res = me.estimate(rk, D, LOGQ, lb, None, exact_q=EXACT_Q, exact_beta=exact_b)
            if res[0] == "ok":
                b = res[1]
                cells.append(f"{b}/{0.292*b:.1f}/{0.265*b:.1f}")
            else:
                cells.append(me.render(res))
        lines.append(f"{rk:4d} | " + " | ".join(cells))

    lines.append("")
    lines.append(
        f"All 42 Registered Production Edit Profiles (21 Non-ZK + 21 ZK; {total_matrices} Concrete MSIS Matrices; all b >= 500):"
    )
    lines.append(
        f"{'profile':24s} | {'matrix':18s} | {'rank':>4s} | {'width':>6s} | {'l2_radius (log2)':>28s} | {'b':>4s} | {'w':>4s} | {'classical':>9s} | {'quantum':>7s}"
    )
    lines.append("-" * 124)
    lines.extend(body_lines)

    lines.append("")
    lines.append(f"Per-Profile Minimum Summary (42 profiles, {total_matrices} total matrices):")
    lines.append(
        f"{'profile':24s} | {'mode':>6s} | {'matrices':>8s} | {'min_matrix':18s} | {'rank':>4s} | {'min_b':>5s} | {'classical':>9s} | {'quantum':>7s}"
    )
    lines.append("-" * 102)
    for prof_name, is_zk, cnt, min_b, min_mat, min_rk, _wd, _rad in summary_rows:
        mode = "ZK" if is_zk else "Non-ZK"
        lines.append(
            f"{prof_name:24s} | {mode:>6s} | {cnt:8d} | {min_mat:18s} | {min_rk:4d} | {min_b:5d} | {0.292*min_b:9.3f} | {0.265*min_b:7.3f}"
        )

    designs = parse_bayer_designs()
    lines.append("")
    lines.append("zkDarkroom Bayer Camera Commitments (crates/engine/src/bayer.rs; ZK; centered limbs [-64, 63], raw samples [-8192, 8191]):")
    lines.append("# zd_bayer_*: 14-bit samples split into two 7-bit limbs (registered). zd_raw14_*: unsplit 14-bit counterexample.")
    lines.append("# W_0: camera opening's share of the ZK root (crop accounting, b_{z,v} = 1024). Rows without [2s] are one-sided")
    lines.append("# (honest camera) and gated at b >= 500 for zd_bayer_*; [2s] rows are two-sided and arise only outside the trusted camera.")
    lines.append(
        f"{'profile':24s} | {'matrix':18s} | {'rank':>4s} | {'width':>6s} | {'l2_radius (log2)':>28s} | {'b':>4s} | {'w':>4s} | {'classical':>9s} | {'quantum':>7s}"
    )
    lines.append("-" * 126)
    summary = []
    for prof_name, const, per_pixel, center in BAYER_ROWS:
        design = designs[const]
        (m, r, w_0), insts = bayer_instances(design, per_pixel, center, parsed[0])
        min_one = None
        for mname, rk, wd, rad, one_sided in insts:
            log_rad = math.log2(float(rad))
            status, b, w, _ld, _norm = me.estimate(
                rk, D, LOGQ, log_rad, None, exact_q=EXACT_Q, exact_beta=Decimal(rad)
            )
            if status != "ok":
                raise RuntimeError(f"unresolved MSIS estimate on {prof_name}/{mname}")
            if prof_name.startswith("zd_bayer_") and one_sided and b < 500:
                raise RuntimeError(f"MSIS gate failure on {prof_name}/{mname}: b={b}")
            if one_sided:
                min_one = b if min_one is None else min(min_one, b)
            rad_cell = f"{rad:15d} (2^{log_rad:6.3f})"
            lines.append(
                f"{prof_name:24s} | {mname:18s} | {rk:4d} | {wd:6d} | {rad_cell:>28s} | {b:4d} | {w:4d} | {0.292*b:9.3f} | {0.265*b:7.3f}"
            )
        summary.append((prof_name, design, m, r, w_0, min_one))
    lines.append("")
    lines.append("Bayer Camera Summary (one-sided minimum; u_0 bytes = kappa2 * 64 * 8):")
    lines.append(f"{'profile':24s} | {'W x H':>11s} | {'(kappa,kappa2)':>14s} | {'m_v':>5s} | {'r_v':>4s} | {'W_0':>9s} | {'u_0 B':>5s} | {'min_b_1s':>8s}")
    lines.append("-" * 102)
    for prof_name, (width, height, kappa, kappa2), m, r, w_0, min_one in summary:
        wh = f"{width}x{height}"
        rk = f"({kappa},{kappa2})"
        lines.append(f"{prof_name:24s} | {wh:>11s} | {rk:>14s} | {m:5d} | {r:4d} | {w_0:9d} | {kappa2 * D * 8:5d} | {min_one:8d}")

    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", type=Path, help="Verify that an existing msis_table.txt matches byte-for-byte")
    args = ap.parse_args()

    expected = generate_table_text()
    if args.check is not None:
        actual = args.check.read_text(encoding="utf-8")
        if actual != expected:
            sys.stderr.write(f"MISMATCH: {args.check} is out of date; rerun `python3 tools/gen_msis_table.py > tools/msis_table.txt`\n")
            return 1
        print(f"OK: {args.check} matches live Rust constants and tools/msis_estimate.py byte-for-byte.")
        return 0

    sys.stdout.write(expected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
