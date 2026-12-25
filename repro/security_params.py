#!/usr/bin/env python3
"""Recompute Module-SIS hardness and security-proof exponents from code parameters.

Reads authoritative ring, challenge, commitment, fold, and tail constants from
crates/engine/src/ and the verified 3-hop chain instance dump in
tools/msis_table_chain.txt, recomputes every BKZ block size via
tools/msis_estimate.py, derives the extraction-cost and ROM knowledge-soundness
exponents, and writes a long-format CSV (default: results/reference/params.csv).

Usage:
  python3 -I repro/security_params.py [--out results/reference/params.csv] [--check]

Python 3.10+ standard library only.
"""

import argparse
import csv
from decimal import Decimal
import math
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
ENGINE_SRC = REPO_ROOT / "crates" / "engine" / "src"

sys.path.insert(0, str(TOOLS_DIR))
import msis_estimate as me  # noqa: E402

CSV_FIELDS = [
    "category",
    "msis_class",
    "size_mp",
    "hop",
    "instance",
    "rank",
    "width",
    "metric",
    "value",
]


def _grab_int(src: str, name: str) -> int:
    m = re.search(rf"\bconst\s+{name}\s*:\s*\w+\s*=\s*(0x[0-9a-fA-F_]+|[0-9_]+)\s*;", src)
    if not m:
        raise RuntimeError(f"missing integer constant {name}")
    raw = m.group(1).replace("_", "")
    return int(raw, 16) if raw.startswith("0x") else int(raw)


def _grab_float(src: str, name: str) -> float:
    m = re.search(rf"\bconst\s+{name}\s*:\s*f64\s*=\s*([0-9_]+(?:\.[0-9_]+)?)\s*;", src)
    if not m:
        raise RuntimeError(f"missing float constant {name}")
    return float(m.group(1).replace("_", ""))


def parse_engine_constants() -> dict:
    """Read authoritative cryptographic and layout constants from crates/engine/src/."""
    field_src = (ENGINE_SRC / "field.rs").read_text(encoding="utf-8")
    ring_src = (ENGINE_SRC / "ring.rs").read_text(encoding="utf-8")
    chal_src = (ENGINE_SRC / "challenge.rs").read_text(encoding="utf-8")
    comp_src = (ENGINE_SRC / "compress.rs").read_text(encoding="utf-8")
    hop2_src = (ENGINE_SRC / "hop2.rs").read_text(encoding="utf-8")
    fold_src = (ENGINE_SRC / "fold.rs").read_text(encoding="utf-8")
    tail_src = (ENGINE_SRC / "star_tail.rs").read_text(encoding="utf-8")
    bayer_src = (ENGINE_SRC / "bayer.rs").read_text(encoding="utf-8")

    # Parse 6-level ZK fold specs from Schedule::try_zk_6level in fold.rs:
    # (digit_log_base, digits, split_base, blind_bits, separate_u_jl, has_next_norm_mask, output_i32)
    m_specs = re.search(
        r"pub fn try_zk_6level\b.*?let specs:\s*\[[^\]]+\]\s*=\s*\[(.*?)\];",
        fold_src,
        re.S,
    )
    if not m_specs:
        raise RuntimeError("missing ZK 6-level fold specs in crates/engine/src/fold.rs")
    zk_fold_specs = []
    for tm in re.finditer(
        r"\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(Some\(\d+\)|None)\s*,\s*(\d+)\s*,\s*(true|false)\s*,\s*(true|false)\s*,\s*(true|false)\s*\)",
        m_specs.group(1),
    ):
        sb_raw = tm.group(3)
        sb = int(sb_raw[5:-1]) if sb_raw.startswith("Some(") else None
        zk_fold_specs.append(
            (int(tm.group(1)), int(tm.group(2)), sb, int(tm.group(4)), tm.group(6) == "true")
        )
    if len(zk_fold_specs) != 6:
        raise RuntimeError(f"expected 6 ZK fold specs, parsed {len(zk_fold_specs)}")

    # Parse StarTailDesign::default() from star_tail.rs
    m_tail = re.search(
        r"impl Default for StarTailDesign.*?Self\s*\{\s*r6:\s*(\d+),\s*ranks6:\s*\((\d+),\s*(\d+),\s*(\d+)\),"
        r"\s*r7:\s*(\d+),\s*ranks7:\s*\((\d+),\s*(\d+),\s*(\d+)\),\s*kappa_term:\s*(\d+),\s*kappa_mu:\s*(\d+)\s*\}",
        tail_src,
        re.S,
    )
    if not m_tail:
        raise RuntimeError("missing StarTailDesign::default() in crates/engine/src/star_tail.rs")

    # Parse BAYER_12MP_ZK and BAYER_30MP_ZK from bayer.rs
    bayer_designs = {}
    for m in re.finditer(
        r"pub const (BAYER_(?:12|30)MP_ZK)\s*:\s*BayerDesign\s*=\s*BayerDesign\s*\{\s*"
        r"width:\s*([0-9_]+),\s*height:\s*([0-9_]+),\s*kappa:\s*([0-9_]+),\s*kappa2:\s*([0-9_]+),?\s*\}",
        bayer_src,
    ):
        bayer_designs[m.group(1)] = tuple(int(m.group(i).replace("_", "")) for i in range(2, 6))
    if len(bayer_designs) != 2:
        raise RuntimeError("missing BAYER_12MP_ZK / BAYER_30MP_ZK in crates/engine/src/bayer.rs")

    return {
        "P": _grab_int(field_src, "P"),
        "D": _grab_int(ring_src, "D"),
        "OP": _grab_int(chal_src, "CHALLENGE_OP_NORM_MAX"),
        "P_ACC_LB": _grab_float(chal_src, "CERTIFIED_P_ACC_LOWER_BOUND"),
        "DEFAULT_KAPPA_REM": _grab_int(comp_src, "DEFAULT_KAPPA_REM"),
        "DEFAULT_KAPPA_BREM": _grab_int(comp_src, "DEFAULT_KAPPA_BREM"),
        "DEFAULT_KAPPA_DREM": _grab_int(comp_src, "DEFAULT_KAPPA_DREM"),
        "DEFAULT_KAPPA_DW": _grab_int(comp_src, "DEFAULT_KAPPA_DW"),
        "DEFAULT_KAPPA_ALG": _grab_int(comp_src, "DEFAULT_KAPPA_ALG"),
        "ROOT_BLIND_BITS": _grab_int(comp_src, "ROOT_BLIND_BITS"),
        "HOP_COEFF_PLANES": _grab_int(hop2_src, "HOP_COEFF_PLANES"),
        "HOP_DEFAULT_KAPPA": _grab_int(hop2_src, "HOP_DEFAULT_KAPPA"),
        "HOP_DEFAULT_KAPPA2": _grab_int(hop2_src, "HOP_DEFAULT_KAPPA2"),
        "ZK_TERM_CHUNKS": _grab_int(fold_src, "ZK_TERM_CHUNKS"),
        "JL_NOWRAP_MAX_BETA": _grab_int(tail_src, "JL_NOWRAP_MAX_BETA"),
        "MSIS_GATE_BLOCK": _grab_int(bayer_src, "MSIS_GATE_BLOCK"),
        "ZK_FOLD_SPECS": zk_fold_specs,
        "TAIL_DEFAULT_R6": int(m_tail.group(1)),
        "TAIL_DEFAULT_R7": int(m_tail.group(5)),
        "BAYER_DESIGNS": bayer_designs,
    }


def classify_msis_instance(hop: str, name: str) -> str:
    """Map a chain Module-SIS instance name to its security-table class."""
    if name.startswith("cam_"):
        return "cam"
    if name.startswith("out_"):
        return "hop_out"
    if name.startswith("in_"):
        return "hop_in"
    if name.startswith("ed_"):
        return "int"
    if "Bjl" in name:
        return "jl"
    if name.startswith("tail_fold"):
        return "tfold"
    if name.startswith("fold"):
        return "fold"
    if "term_" in name:
        return "fterm"
    raise ValueError(f"unclassified MSIS instance: hop={hop} name={name}")


def parse_and_recompute_chain_msis(consts: dict) -> list[dict]:
    """Read tools/msis_table_chain.txt and recompute every BKZ block size via tools/msis_estimate.py."""
    table_path = TOOLS_DIR / "msis_table_chain.txt"
    logq, exact_q = me.number(str(consts["P"]))
    d = consts["D"]
    gate = consts["MSIS_GATE_BLOCK"]

    instances: list[dict] = []
    for lineno, raw in enumerate(table_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 8:
            raise ValueError(f"{table_path}:{lineno}: expected 8 fields, got {len(parts)}")
        size_tag, hop, name, rank_s, width_s, rad_s, rec_blk_s, rec_pass = parts
        size_mp = size_tag.removesuffix("mp")
        rank = int(rank_s)
        width = int(width_s)
        rec_blk = int(rec_blk_s)

        log_rad, exact_rad = me.number(rad_s)
        status, b, _w, _ld, _norm = me.estimate(
            rank, d, logq, log_rad, None, exact_q=exact_q, exact_beta=exact_rad
        )
        if status != "ok" or b is None:
            raise RuntimeError(f"{table_path}:{lineno} ({size_tag} {hop} {name}): estimator status={status}")
        if b != rec_blk:
            raise RuntimeError(
                f"{table_path}:{lineno} ({size_tag} {hop} {name}): "
                f"recomputed b={b} differs from recorded b={rec_blk}"
            )
        if b < gate or rec_pass != "true":
            raise RuntimeError(
                f"{table_path}:{lineno} ({size_tag} {hop} {name}): failed MSIS gate (b={b} < {gate})"
            )

        instances.append(
            {
                "size_mp": size_mp,
                "hop": hop,
                "name": name,
                "msis_class": classify_msis_instance(hop, name),
                "rank": rank,
                "width": width,
                "radius_str": rad_s,
                "radius": float(rad_s),
                "block": b,
            }
        )
    if not instances:
        raise RuntimeError(f"no MSIS instances parsed from {table_path}")
    return instances


# ---------------------------------------------------------------------------
# Extraction-cost and ROM knowledge-soundness exponent formulas
# ---------------------------------------------------------------------------


def cam_blind_cols(kappa: int) -> int:
    return 32 * kappa + 5


def crt_blind_cols(kappa: int, ell_b: int) -> int:
    return (64 * kappa + 162 + ell_b - 1) // ell_b


def packed_fq4_rings(scalars: int) -> int:
    return (scalars + 15) // 16


def exact_norm_num_vars(n_rings: int, d: int) -> int:
    entries = max(n_rings * d, 64)
    p2 = 1 << (entries - 1).bit_length()
    return max(6, p2.bit_length() - 1)


def rem_layout_for_planes(m_w: int, l_planes: int, kappa_rem: int, d: int) -> tuple[int, int]:
    """Mirror rem_layout_for_planes in crates/engine/src/profile_builder.rs."""
    n_w = max((m_w + d - 1) // d, 1)
    per_chunk = (8 * kappa_rem + 32) * l_planes
    best: tuple[int, int] | None = None
    m = 64
    while m <= (1 << 22):
        r_plane = (n_w + m - 1) // m
        cost = per_chunk * r_plane + 2 * m
        if best is None or cost < best[1]:
            best = (m, cost)
        if r_plane == 1:
            break
        m *= 2
    assert best is not None
    m_rem = best[0]
    return m_rem, (n_w + m_rem - 1) // m_rem


def _recover_r_from_h_width(width: int, kappa_d: int, digits: int, blind_bits: int) -> int:
    """Invert width = digits * r*(r+1)/2 + crt_blind_cols(kappa_d, blind_bits)."""
    h_hat_len = width - crt_blind_cols(kappa_d, blind_bits)
    if h_hat_len <= 0 or h_hat_len % digits != 0:
        raise ValueError(f"invalid fold D width={width} for kappa_d={kappa_d}, digits={digits}")
    h_count = h_hat_len // digits
    r = (math.isqrt(1 + 8 * h_count) - 1) // 2
    if r * (r + 1) // 2 != h_count:
        raise ValueError(f"non-triangular h_count={h_count}")
    return r


def _zk_fold_next_n(n_in: int, r: int, ka: int, kb: int, kd: int, spec: tuple, tower: bool, d: int) -> tuple[int, int | None]:
    """Next witness ring length from LevelParams::zk_layout in crates/engine/src/fold.rs."""
    _lb, dg, sb, bb, has_next = spec
    m = (n_in + r - 1) // r
    z_total = (2 if sb is not None else 1) * m
    t_hat = dg * ka * r
    g_lift = 3 * dg
    if tower:
        nb = (n_in + 2047) // 2048
        tower_extra = 8 * nb * 3 + 2
        jl_msg = 0
        r_jl = crt_blind_cols(4, bb)
    else:
        tower_extra = 0
        jl_msg = 10 * dg
        r_jl = 0
    h_hat = dg * (r * (r + 1) // 2)
    r_b = crt_blind_cols(kb, bb)
    r_d = crt_blind_cols(kd, bb)
    base = z_total + t_hat + g_lift + jl_msg + h_hat + r_b + r_jl + r_d + tower_extra + 1
    if has_next:
        ell = exact_norm_num_vars(base, d)
        while True:
            mn = packed_fq4_rings(3 * ell + 4) * dg
            if (base + mn) * d <= (1 << ell):
                return base + mn, ell
            ell += 1
    return base, None


def _optimise_zk_arities(n_0: int, ranks: list[tuple[int, int, int]], specs: list[tuple], d: int) -> list[int]:
    """Coordinate descent on fold arities minimizing terminal witness size + norm sum-check rounds."""
    ar = [30, 13, 8, 6, 5, 4]

    def cost(cand: list[int]) -> int:
        n = n_0
        ells = 0
        for i in range(6):
            n, ell = _zk_fold_next_n(n, cand[i], *ranks[i], specs[i], i < 2, d)
            if ell is not None:
                ells += ell
        m_term = (n + 85 + 2) // 3
        return m_term * 320 + ells * 96

    best = cost(ar)
    for _ in range(4):
        changed = False
        for i in range(6):
            for r in range(2, 65):
                cand = list(ar)
                cand[i] = r
                val = cost(cand)
                if val < best:
                    best = val
                    ar = cand
                    changed = True
        if not changed:
            break
    return ar


def compute_security_exponents(consts: dict, instances: list[dict]) -> list[dict]:
    """Derive checkpoint-extraction and ROM knowledge-soundness exponents from code parameters.

    Formulas (from the composed multi-hop knowledge-soundness theorem and checkpoint lemma):
      B_tail   = 2^3 * (1 + 2*r_6) * (1 + 2*r_7) * (1 + 2*r_term) * 2
      K_hat_h  = 2^10 * 14 * (1 + r_0^(h)) * prod_{l=1..6} (1 + 2*r_l^(h))      (h in {1, 2})
      K_hat_3  = 2 * 2^8 * (1 + r_0^(3)) * prod_{l=1..5} (1 + 2*r_l^(3)) * B_tail
      T_ext(3, Q_RO) <= (Q_RO + 2) * (K_hat_3 + 2 * B_tail * (1*K_hat_1 + 2*K_hat_2))

      |C_acc| >= 5^64 * CERTIFIED_P_ACC_LOWER_BOUND
      eps_max  = r_0^(1) / |C_acc|
      eps_JL   = (1 - 2^-63)^(-1) * sqrt(1024 * exp(-21.10^2 / 2) + exp(1.20 * l_theta^2) * 0.584898^512)
                 with B_p = floor(1.467 * sqrt(512) * ceil(1.25 * ceil(sqrt(551) * beta_max))),
                      l_theta = 2 * B_p / theta_wrap (theta_wrap = 2.0e9, beta_max = JL_NOWRAP_MAX_BETA)
      M_ck_h   = r_0^(h) + sum_{l=1..n_lev_h - 1} 2*r_l^(h) + 7
      M_ck_tail = 2*r_6 + 2*r_7 + 7
      eps_ck_h = eps_fld_h + 2*(eps_JL + 8/q^3) + 3/q^4
                 + (n_lev_h - 2)*(eps_JL + 1/q^3 + 1/q^4) + M_ck_h / |C_acc|
      eps_ck_tail = 3*(eps_JL + 1/q^3 + 1/q^4) + sum_{l=6..8} eps_norm_{l-1}^(3) + M_ck_tail / |C_acc|
      delta_key(3, Q_RO, Q_E) = K_JL * (K_JL + Q_RO + Q_E) * 2^-256,  K_JL = 2*(Q_RO + 22)
      delta_dig(Q_RO) = ((Q_RO + 12)*(Q_RO + 11)/2 + (Q_RO + 1)*(Q_RO + 2)) * 2^-512
      eps_KS(3, Q_RO, Q_E) <= eps_ck_3 + sum_{h=1..2}(eps_ck_h + eps_ck_tail)
                              + 3 * Q_RO * eps_max + delta_key + delta_dig
    """
    q = float(consts["P"])
    d = consts["D"]
    r_term = consts["ZK_TERM_CHUNKS"]
    bb_root = consts["ROOT_BLIND_BITS"]
    specs = consts["ZK_FOLD_SPECS"]

    by_key = {(r["size_mp"], r["hop"], r["name"]): r for r in instances}

    def k_hat_folded(r0: int, rs: list[int]) -> int:
        prod = 1
        for r in rs:
            prod *= 1 + 2 * r
        return (1 << 10) * 14 * (1 + r0) * prod

    def k_hat_final(r0: int, rs: list[int], b_tail: int) -> int:
        prod = 1
        for r in rs[:5]:
            prod *= 1 + 2 * r
        return 2 * (1 << 8) * (1 + r0) * prod * b_tail

    # Recover exact (r_0, r_sched) per hop and (r_6, r_7) for the tail from the verified chain instances.
    tail_specs = [(6, 8), (5, 13)]  # (digits, blind_bits) for split Fold 6 and unsplit Fold 7 in star_tail.rs
    chain_scheds: dict[str, dict] = {}
    for size_mp in ("12", "30"):
        hop_data = {}
        for hop in ("hop1", "hop2", "hop3"):
            rs = []
            for lvl in range(1, 7):
                row_d = by_key[(size_mp, hop, f"fold{lvl}_D|D_blind")]
                _lb, dg, _sb, bb, _hn = specs[lvl - 1]
                rs.append(_recover_r_from_h_width(row_d["width"], row_d["rank"], dg, bb))

            if hop == "hop1":
                r_v = (by_key[(size_mp, hop, "cam_Bv|Bv_blind")]["width"] - cam_blind_cols(by_key[(size_mp, hop, "cam_Bv|Bv_blind")]["rank"])) // (8 * by_key[(size_mp, hop, "cam_A0")]["rank"])
                r_rem = (by_key[(size_mp, hop, "ed_Brem|Brem_blind")]["width"] - crt_blind_cols(by_key[(size_mp, hop, "ed_Brem|Brem_blind")]["rank"], bb_root)) // (8 * by_key[(size_mp, hop, "ed_Arem")]["rank"])
                r_w1 = (by_key[(size_mp, hop, "ed_Bw1|Bw1_blind")]["width"] - crt_blind_cols(by_key[(size_mp, hop, "ed_Bw1|Bw1_blind")]["rank"], bb_root)) // (8 * by_key[(size_mp, hop, "ed_Aw1")]["rank"])
                r_out = (by_key[(size_mp, hop, "out_B|out_B_blind")]["width"] - cam_blind_cols(by_key[(size_mp, hop, "out_B|out_B_blind")]["rank"])) // (8 * by_key[(size_mp, hop, "out_A")]["rank"])
                r_remd = (by_key[(size_mp, hop, "ed_Bremd|Bremd_blind")]["width"] - crt_blind_cols(by_key[(size_mp, hop, "ed_Bremd|Bremd_blind")]["rank"], bb_root)) // (8 * by_key[(size_mp, hop, "ed_Aremd")]["rank"])
                r0 = r_v + r_rem + r_w1 + r_out + r_remd
            elif hop == "hop2":
                r_in = (by_key[(size_mp, hop, "in_B|in_B_blind")]["width"] - cam_blind_cols(by_key[(size_mp, hop, "in_B|in_B_blind")]["rank"])) // (8 * by_key[(size_mp, hop, "in_A")]["rank"])
                r_out = (by_key[(size_mp, hop, "out_B|out_B_blind")]["width"] - cam_blind_cols(by_key[(size_mp, hop, "out_B|out_B_blind")]["rank"])) // (8 * by_key[(size_mp, hop, "out_A")]["rank"])
                r0 = r_in + r_out
            else:
                r_in = (by_key[(size_mp, hop, "in_B|in_B_blind")]["width"] - cam_blind_cols(by_key[(size_mp, hop, "in_B|in_B_blind")]["rank"])) // (8 * by_key[(size_mp, hop, "in_A")]["rank"])
                r_rem = (by_key[(size_mp, hop, "ed_Brem|Brem_blind")]["width"] - crt_blind_cols(by_key[(size_mp, hop, "ed_Brem|Brem_blind")]["rank"], bb_root)) // (8 * by_key[(size_mp, hop, "ed_Arem")]["rank"])
                r0 = r_in + r_rem
            hop_data[hop] = (r0, rs)

        r6 = _recover_r_from_h_width(
            by_key[(size_mp, "tail", "tail_fold6_D|D_blind")]["width"],
            by_key[(size_mp, "tail", "tail_fold6_D|D_blind")]["rank"],
            tail_specs[0][0],
            tail_specs[0][1],
        )
        r7 = _recover_r_from_h_width(
            by_key[(size_mp, "tail", "tail_fold7_D|D_blind")]["width"],
            by_key[(size_mp, "tail", "tail_fold7_D|D_blind")]["rank"],
            tail_specs[1][0],
            tail_specs[1][1],
        )
        b_tail = 8 * (1 + 2 * r6) * (1 + 2 * r7) * (1 + 2 * r_term) * 2
        k1 = k_hat_folded(*hop_data["hop1"])
        k2 = k_hat_folded(*hop_data["hop2"])
        k3 = k_hat_final(*hop_data["hop3"], b_tail)
        t_ext = k3 + 2 * b_tail * (1 * k1 + 2 * k2)
        chain_scheds[size_mp] = {
            "hops": hop_data,
            "r6": r6,
            "r7": r7,
            "b_tail": b_tail,
            "k1": k1,
            "k2": k2,
            "k3": k3,
            "t_ext": t_ext,
        }

    # Worst-case Q75 profile bound at 30 MP: full-frame 6000x4992 with Hop 2 and Hop 3 division
    # at maximum 8-bit quantization divisor (Q_f <= 255 -> L = 8 remainder planes).
    w30, h30, _, _ = consts["BAYER_DESIGNS"]["BAYER_30MP_ZK"]
    w1_30, h1_30 = (w30 // 16) * 16, (h30 // 16) * 16
    num_coeffs_30 = (w1_30 // 16) * (h1_30 // 16) * 384
    kappa_rem = consts["DEFAULT_KAPPA_REM"]
    kappa_hop = consts["HOP_DEFAULT_KAPPA"]
    kappa2_hop = consts["HOP_DEFAULT_KAPPA2"]
    m_c, r_plane_c = rem_layout_for_planes(num_coeffs_30, consts["HOP_COEFF_PLANES"], kappa_rem, d)
    r_c = consts["HOP_COEFF_PLANES"] * r_plane_c
    m_rem8, r_plane_rem8 = rem_layout_for_planes(num_coeffs_30, 8, kappa_rem, d)
    r_rem8 = 8 * r_plane_rem8

    # Root witness lengths N_0 for full-frame 30 MP Hop 2 div (L=8) and Hop 3 div (L=8)
    n0_h2_div = (
        (8 * kappa_hop * r_c + 32 * r_c + 2 * m_c + cam_blind_cols(kappa2_hop) + crt_blind_cols(consts["DEFAULT_KAPPA_DW"], bb_root)) * 2
        + (8 * kappa_rem * r_rem8 + 32 * r_rem8 + 2 * m_rem8 + crt_blind_cols(consts["DEFAULT_KAPPA_BREM"], bb_root) + crt_blind_cols(consts["DEFAULT_KAPPA_DREM"], bb_root))
        + 8 * 15
        + crt_blind_cols(consts["DEFAULT_KAPPA_ALG"], bb_root)
        + 4
    )
    n0_h3_div = (
        (8 * kappa_hop * r_c + 32 * r_c + 2 * m_c + cam_blind_cols(kappa2_hop) + crt_blind_cols(consts["DEFAULT_KAPPA_DW"], bb_root))
        + (8 * kappa_rem * r_rem8 + 32 * r_rem8 + 2 * m_rem8 + crt_blind_cols(consts["DEFAULT_KAPPA_BREM"], bb_root) + crt_blind_cols(consts["DEFAULT_KAPPA_DREM"], bb_root))
        + 8 * 15
        + crt_blind_cols(consts["DEFAULT_KAPPA_ALG"], bb_root)
        + 1
    )
    div_ranks = [(19, 6, 6), (18, 5, 5), (16, 5, 5), (15, 5, 5), (13, 4, 4), (11, 7, 7)]
    rs2_div = _optimise_zk_arities(n0_h2_div, div_ranks, specs, d)
    rs3_div = _optimise_zk_arities(n0_h3_div, div_ranks, specs, d)
    b_tail_30 = chain_scheds["30"]["b_tail"]
    k1_30 = chain_scheds["30"]["k1"]
    k2_div = k_hat_folded(2 * r_c + r_rem8, rs2_div)
    k3_div = k_hat_final(r_c + r_rem8, rs3_div, b_tail_30)
    t_ext_q75_bound = k3_div + 2 * b_tail_30 * (1 * k1_30 + 2 * k2_div)

    # ROM knowledge-soundness error eps_KS(3, Q_RO = 2^64, Q_E = 0) at 30 MP Q75
    c_acc_lb = (5 ** 64) * consts["P_ACC_LB"]
    r0_1_30 = chain_scheds["30"]["hops"]["hop1"][0]
    eps_max = r0_1_30 / c_acc_lb

    # Parametric JL no-wrap bound at beta_max = JL_NOWRAP_MAX_BETA, theta_wrap = 2.0e9
    beta_jl = consts["JL_NOWRAP_MAX_BETA"]
    sigma_jl = math.ceil(1.25 * math.ceil(math.sqrt(551.0) * beta_jl))
    b_p = math.floor(1.467 * math.sqrt(512.0) * sigma_jl)
    l_theta = 2.0 * b_p / 2.0e9
    eps_jl_raw = math.sqrt(1024.0 * math.exp(-(21.10 ** 2) / 2.0) + math.exp(1.20 * (l_theta ** 2)) * (0.584898 ** 512))
    eps_jl = eps_jl_raw / (1.0 - 2.0 ** -63)

    # Per-hop checkpoint errors (eps_ck_1, eps_ck_2, eps_ck_3, eps_ck_tail)
    # Using exact M_ck_h from 30 MP Q75 and conservative PIOP/norm upper bounds (< 2^-229.5, < 2^-244.5)
    m_ck_1 = r0_1_30 + sum(2 * r for r in chain_scheds["30"]["hops"]["hop1"][1]) + 7
    m_ck_2 = (2 * r_c + r_rem8) + sum(2 * r for r in rs2_div) + 7
    m_ck_tail = 2 * chain_scheds["30"]["r6"] + 2 * chain_scheds["30"]["r7"] + 7
    m_ck_3 = (r_c + r_rem8) + sum(2 * r for r in rs3_div[:5]) + m_ck_tail

    q3 = q ** 3
    q4 = q ** 4
    eps_ck_1 = (2.0 ** -229.5) + 2.0 * (eps_jl + 8.0 / q3) + 3.0 / q4 + 5.0 * (eps_jl + 1.0 / q3 + 1.0 / q4) + m_ck_1 / c_acc_lb
    eps_ck_2 = (2.0 ** -244.5) + 2.0 * (eps_jl + 8.0 / q3) + 3.0 / q4 + 5.0 * (eps_jl + 1.0 / q3 + 1.0 / q4) + m_ck_2 / c_acc_lb
    eps_ck_3 = (2.0 ** -244.5) + 2.0 * (eps_jl + 8.0 / q3) + 3.0 / q4 + 6.0 * (eps_jl + 1.0 / q3 + 1.0 / q4) + m_ck_3 / c_acc_lb
    eps_ck_tail = 3.0 * (eps_jl + 1.0 / q3 + 1.0 / q4) + 3.0 * (2.0 ** -244.9) + m_ck_tail / c_acc_lb

    q_ro = float(1 << 64)
    q_e = 0.0
    k_jl = 2.0 * (q_ro + 22.0)
    delta_key = k_jl * (k_jl + q_ro + q_e) * (2.0 ** -256)
    delta_dig = ((q_ro + 12.0) * (q_ro + 11.0) / 2.0 + (q_ro + 1.0) * (q_ro + 2.0)) * (2.0 ** -512)
    eps_ks_q64 = eps_ck_3 + (eps_ck_1 + eps_ck_tail) + (eps_ck_2 + eps_ck_tail) + 3.0 * q_ro * eps_max + delta_key + delta_dig

    def sec_row(size_mp: str, instance: str, metric: str, value: float | int) -> dict:
        val_s = str(value) if isinstance(value, int) else f"{value:.12g}"
        return {
            "category": "security",
            "msis_class": "",
            "size_mp": size_mp,
            "hop": "chain",
            "instance": instance,
            "rank": "",
            "width": "",
            "metric": metric,
            "value": val_s,
        }

    return [
        sec_row("12", "b_tail", "count", chain_scheds["12"]["b_tail"]),
        sec_row("30", "b_tail", "count", chain_scheds["30"]["b_tail"]),
        sec_row("12", "text_headline", "log2_factor", math.log2(chain_scheds["12"]["t_ext"])),
        sec_row("30", "text_headline", "log2_factor", math.log2(chain_scheds["30"]["t_ext"])),
        sec_row("30", "text_q75_bound", "log2_factor", math.log2(t_ext_q75_bound)),
        sec_row("30", "c_acc_lb", "log2_card", math.log2(c_acc_lb)),
        sec_row("30", "eps_max", "log2_err", math.log2(eps_max)),
        sec_row("30", "rom_ks_err_q64", "log2_err", math.log2(eps_ks_q64)),
    ]


def build_rows() -> list[dict]:
    consts = parse_engine_constants()
    msis_instances = parse_and_recompute_chain_msis(consts)
    rows: list[dict] = []
    for inst in msis_instances:
        for metric, val in (("l2_radius", inst["radius_str"]), ("bkz_block", str(inst["block"]))):
            rows.append(
                {
                    "category": "msis",
                    "msis_class": inst["msis_class"],
                    "size_mp": inst["size_mp"],
                    "hop": inst["hop"],
                    "instance": inst["name"],
                    "rank": str(inst["rank"]),
                    "width": str(inst["width"]),
                    "metric": metric,
                    "value": val,
                }
            )
    rows.extend(compute_security_exponents(consts, msis_instances))
    return rows


def render_csv(rows: list[dict]) -> str:
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser(description="Recompute security parameters and write params.csv.")
    ap.add_argument(
        "--out",
        default="results/reference/params.csv",
        help="Output CSV path (default: results/reference/params.csv)",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="Verify that --out already matches recomputed values byte-for-byte",
    )
    args = ap.parse_args()

    out_path = Path(args.out)
    content = render_csv(build_rows())

    if args.check:
        if not out_path.is_file():
            print(f"MISSING: {out_path}", file=sys.stderr)
            return 1
        actual = out_path.read_text(encoding="utf-8")
        if actual != content:
            print(f"MISMATCH: {out_path} differs from recomputed security parameters", file=sys.stderr)
            return 1
        print(f"OK: {out_path} matches recomputed security parameters.")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    n_rows = content.count("\n") - 1
    print(f"wrote {n_rows} security parameter rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
