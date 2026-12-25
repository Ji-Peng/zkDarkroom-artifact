#!/usr/bin/env python3
"""Heuristic l2 Module-SIS core-SVP estimates; run --help for assumptions.

The expanded matrix is treated as a generic full-rank q-ary matrix. This
ignores its module structure, other attacks, and all sieve overheads. The
ADPS16 figures are core-SVP exponents, not certified security guarantees.
"""
import argparse
import math
import re
import sys
from decimal import Decimal, InvalidOperation

LN2 = math.log(2)
LINE = re.compile(r'MSIS:\s*rank=(\d+)\s+d=(\d+)\s+logq=(\S+)\s+l2_radius=(\S+)')
TABLE_ROW = re.compile(
    r'^\s*((?:hc|zd)_[a-z0-9_]+)\s*\|\s*(\S+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s+\(2\^[0-9.]+\)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|'
)
DEFAULT_ZKD_Q = '18446744069414584289'


def number(s):
    """Return log2(value), retaining an exact decimal for q-vector checks."""
    try:
        if s.startswith('2^'):
            exponent = float(s[2:])
            if not math.isfinite(exponent):
                raise ValueError()
            exact = Decimal(2) ** int(exponent) if exponent.is_integer() and abs(exponent) <= 10000 else None
            return exponent, exact
        value = Decimal(s)
        if not value.is_finite() or value <= 0:
            raise ValueError()
        return float(value.ln() / Decimal(2).ln()), value
    except (ValueError, InvalidOperation, OverflowError):
        raise argparse.ArgumentTypeError('expected a positive number or 2^exponent')


def logdelta(b):
    return (math.log(math.pi * b) / b + math.log(b / (2 * math.pi * math.e))) / (2 * (b - 1) * LN2)


def estimate(rank, d, logq, beta, cols=None, exact_q=None, exact_beta=None):
    rows = rank * d
    if rank <= 0 or d <= 0 or not math.isfinite(logq) or logq <= 0:
        raise ValueError('rank, d, and logq must be positive')
    if not math.isfinite(beta):
        raise ValueError('l2 radius must be finite')
    if cols is not None and (cols <= 0 or cols * d <= rows):
        raise ValueError('--cols is the number of ring columns and must exceed rank')
    # Decimal inputs prevent equality errors when q is close to a power of two.
    trivial = exact_beta >= exact_q if exact_q is not None and exact_beta is not None else beta >= logq
    if trivial:
        return ('trivial', None, None, None, None)
    maxw = cols * d if cols is not None else None
    if maxw is not None and maxw < 50:
        return ('small', None, None, None, None)
    # Below 50 the asymptotic formula is unreliable. Use delta(50) as an
    # optimistic strength and report only an upper bound on the cost.
    limit = min(maxw, 100000) if maxw is not None else 100000
    for b in range(50, limit + 1):
        ld = logdelta(b)
        ideal = math.sqrt(rows * logq / ld)
        lower = max(rows + 1, b)
        if maxw is not None and lower > maxw:
            break
        w0 = max(lower, ideal)
        if maxw is not None:
            w0 = min(maxw, w0)
        # Exact integer optimum occurs at one of the two neighboring integers.
        ws = {max(lower, math.floor(w0)), max(lower, math.ceil(w0))}
        if maxw is not None:
            ws = {min(maxw, w) for w in ws}
        w = min(ws, key=lambda x: ld * x + rows * logq / x)
        norm = ld * w + rows * logq / w
        if norm <= beta:
            return ('below50' if b == 50 else 'ok', b, w, ld, norm)
        # For b >= 50, b*log2(delta(b)) is increasing. Every feasible
        # dimension is at least b, so subsequent blocks cannot succeed.
        if b * ld > beta:
            return ('unreachable', None, None, None, None)
    return ('unreachable' if maxw is not None and maxw <= limit else 'limit', None, None, None, None)


def render(result):
    status, b, w, ld, norm = result
    if status == 'trivial':
        return 'trivial (q-vector); classical=0 quantum=0'
    if status == 'small':
        return 'undetermined: available dimension < 50'
    if status == 'unreachable':
        return 'no feasible BKZ block in the model; solution may not exist'
    if status == 'limit':
        return 'undetermined: search limit b=100000 reached'
    if status == 'below50':
        return f'b<=50 w={w} log2(delta50)={ld:.8f} log2(norm)={norm:.3f} classical<=14.600 quantum<=13.250 (b<50 unreliable)'
    return f'b={b} w={w} log2(delta)={ld:.8f} log2(norm)={norm:.3f} classical={.292*b:.3f} quantum={.265*b:.3f}'


def selftest():
    print('Reference comparison (not assertions; different attack models):')
    print('Dilithium round 3 / ML-DSA-44 parameters: q=8380417, d=256, k=l=4.')
    print('Published unforgeability SIS: b=423, classical=123 bits, infinity norm;')
    print('https://pq-crystals.org/dilithium/data/dilithium-specification-round3.pdf, Table 1 and Appendix C.3.')
    # Eq. (7): zeta=max(gamma1-78, 2*gamma2+1+2^12*39).
    zeta = max(2**17 - 78, 2*((8380417-1)//88) + 1 + 2**12*39)
    radius = math.sqrt(256 * 5) * zeta
    print(f'Converted bound: l2=sqrt(256*(l+1))*{zeta}={radius:.3f}; columns=l+1=5.')
    print('Computed:', render(estimate(4, 256, math.log2(8380417), math.log2(radius), 5)))
    print('MISMATCH: the l2 relaxation admits q-vectors, unlike the published infinity-norm attack.')
    print('LaBRADOR [BS23] Section 6.1: expected 128-bit target; d=64, q approximately 2^32.')
    print('UNAVAILABLE: the paper does not state a concrete commitment rank and numerical SIS norm')
    print('for a listed set; Table 3 gives relation lengths, not commitment ranks. No point can be reproduced.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='--cols counts ring columns (maximum scalar dimension is cols*d). Omitting it assumes unlimited columns. --logq means log2(q), not a bit-length ceiling. Costs are log2 exponents, also the ADPS16 core-SVP values. Blocks below 50 are not resolved.')
    p.add_argument('--rank', type=int)
    p.add_argument('--d', type=int)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--logq', type=float)
    g.add_argument('--q', type=number, help='exact modulus, e.g. 18446744069414584289')
    p.add_argument('--l2', type=number)
    p.add_argument('--cols', type=int)
    p.add_argument('--file')
    p.add_argument('--selftest', action='store_true')
    args = p.parse_args()
    try:
        if args.selftest:
            if any(x is not None for x in (args.rank, args.d, args.logq, args.q, args.l2, args.cols, args.file)):
                p.error('--selftest cannot be combined with other arguments')
            selftest()
        elif args.file:
            if any(x is not None for x in (args.rank, args.d, args.logq, args.q, args.l2)):
                p.error('--file cannot be combined with instance arguments (except --cols)')
            count = 0
            zkd_logq, zkd_exact_q = number(DEFAULT_ZKD_Q)
            print('rank d logq l2_radius | estimate (classical and quantum are ADPS16 log2 costs)')
            with open(args.file, encoding='utf-8') as f:
                for line_no, line in enumerate(f, 1):
                    m = LINE.search(line)
                    if m:
                        rank, d, q, radius = m.groups()
                        logbeta, exact_beta = number(radius)
                        result = estimate(int(rank), int(d), float(q), logbeta, args.cols, exact_beta=exact_beta)
                        print(f'{rank} {d} {q} {radius} | {render(result)}')
                        count += 1
                        continue
                    tm = TABLE_ROW.match(line)
                    if tm:
                        prof, mat, rank_s, _width_s, radius_s, exp_b_s, exp_w_s = tm.groups()
                        logbeta, exact_beta = number(radius_s)
                        result = estimate(
                            int(rank_s),
                            64,
                            zkd_logq,
                            logbeta,
                            args.cols,
                            exact_q=zkd_exact_q,
                            exact_beta=exact_beta,
                        )
                        if args.cols is None and (result[0] != 'ok' or result[1] != int(exp_b_s) or result[2] != int(exp_w_s)):
                            raise ValueError(
                                f'line {line_no} ({prof}/{mat}): table recorded b={exp_b_s} w={exp_w_s}, '
                                f'estimator computed {render(result)}'
                            )
                        print(f'{prof}/{mat} {rank_s} 64 {zkd_logq:.12g} {radius_s} | {render(result)}')
                        count += 1
                        continue
                    if 'MSIS:' in line:
                        raise ValueError(f'line {line_no}: malformed MSIS entry')
            if not count:
                raise ValueError('no MSIS entries found')
        else:
            if args.rank is None or args.d is None or args.l2 is None or (args.q is None and args.logq is None):
                p.error('provide --rank, --d, --l2, and either --q or --logq')
            logq, exact_q = args.q if args.q else (args.logq, None)
            logbeta, exact_beta = args.l2
            result = estimate(args.rank, args.d, logq, logbeta, args.cols, exact_q, exact_beta)
            print(f'rank={args.rank} d={args.d} rows={args.rank*args.d} log2(q)={logq:.12g} log2(l2)={logbeta:.12g} ring_columns={args.cols if args.cols is not None else "unlimited"}')
            print(render(result))
            print('Classical and quantum exponents above are also the ADPS16 core-SVP values.')
    except (ValueError, OSError, argparse.ArgumentTypeError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
