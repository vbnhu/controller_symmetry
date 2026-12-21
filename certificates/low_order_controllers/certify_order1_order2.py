"""Exact certification of the tolerated loss of the order-one and order-two controllers of Sec. VII-A
(values 0.566 / 0.636 at order one and 0.887 / 0.887 at order two; symmetric / any).

Plant: (31) with tilde z = 2/5, i.e. P = (3s-7)(s+1)/(5(s-1)^2). Controllers: controllers_order1_order2.json.
Method (exact, rational arithmetic): the float coefficients are converted exactly to rationals, so each controller
is a specific rational controller. For a channel with effectiveness t in [0,1], the characteristic polynomial is
c_t(s) = A(s) + t B(s). Stability can change only at a real root t of a_0(t) (degree drop), a_n(t) (root at s = 0)
or Delta_{n-1}(t) (the (n-1)-th Hurwitz determinant; pair at +-j w). All such roots in [0,1] are isolated exactly
(sympy real_roots), exact Hurwitz stability (all leading minors > 0) is tested at t = 1 and at a rational point
above the largest critical point. Supremum of the tolerated loss = 1 - (largest critical point in [0,1)); at every
real root of a_0, a_n or Delta_{n-1} the polynomial is itself not strictly Hurwitz.
Second, independent check: for each printed (rounded-down) value rho, the leading coefficient and every Hurwitz
minor are positive at t = 1 and have no real root on the closed interval [1-rho, 1] (exact Sturm counts).
Run:  /usr/bin/python3 -B certify_order1_order2.py > certify_order1_order2.log
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
import json
import numpy as np, sympy as sp
from fractions import Fraction as Fr
s, t = sp.symbols('s t')
numP = [3, -4, -7]; denP = [5, -10, 5]

def Q(x): return sp.Rational(Fr(float(x)).numerator, Fr(float(x)).denominator)
def poly(c): return sp.Poly([Q(v) for v in c], s)

def hurwitz_minors(coeffs):
    c = list(coeffs); n = len(c) - 1
    if c[0] < 0: c = [-v for v in c]
    H = sp.zeros(n, n)
    for i in range(n):
        for j in range(n):
            k = 2 * j - i + 1
            H[i, j] = c[k] if 0 <= k <= n else 0
    return H, n

def stable_exact(p):            # p: list of rational coefficients, descending
    while p and p[0] == 0: p = p[1:]
    H, n = hurwitz_minors(p)
    if any(v == 0 for v in p) or any(v * p[0] < 0 for v in p): return False
    return all(H[:k, :k].det() > 0 for k in range(1, n + 1))

def hurwitz_polys(A, B):
    n = max(A.degree(), B.degree()); Ac = [0] * (n - A.degree()) + A.all_coeffs(); Bc = [0] * (n - B.degree()) + B.all_coeffs()
    ct = [a + t * b for a, b in zip(Ac, Bc)]
    sg = 1 if (Ac[0] + Bc[0]) > 0 else -1                     # orientation fixed by the nominal end t = 1
    ct = [sg * c for c in ct]
    H = sp.zeros(n, n)
    for i in range(n):
        for j in range(n):
            k = 2 * j - i + 1
            H[i, j] = ct[k] if 0 <= k <= n else 0
    minors = [sp.Poly(sp.expand(H[:k, :k].det()), t) for k in range(1, n + 1)]
    return Ac, Bc, n, ct, minors

def first_loss(A, B):
    """(supremum of tolerated loss, attained at complete loss?) or None if the nominal loop is not strictly Hurwitz."""
    Ac, Bc, n, ct, minors = hurwitz_polys(A, B)
    if not stable_exact([a + b for a, b in zip(Ac, Bc)]): return None
    crit = set()
    for P_ in [sp.Poly(ct[0], t), sp.Poly(ct[-1], t)] + ([minors[n - 2]] if n >= 2 else []):
        if P_.is_zero: return None
        if P_.degree() <= 0: continue
        for r in sp.real_roots(P_):
            if 0 <= r < 1: crit.add(r)
    if not crit:
        return sp.Integer(1), True                                # strictly Hurwitz on all of [0, 1]
    cmax = max(crit, key=lambda r: sp.N(r, 80))
    mid = sp.Rational(sp.N((cmax + 1) / 2, 80)); assert sp.N(cmax, 90) < mid < 1
    assert stable_exact([a + mid * b for a, b in zip(Ac, Bc)])   # no stability change inside (cmax, 1)
    return 1 - cmax, False

def interval_certificate(A, B, rho):
    """Closed-interval check: every Hurwitz minor and the leading coefficient positive at t = 1, no real root on [1-rho, 1]."""
    Ac, Bc, n, ct, minors = hurwitz_polys(A, B); lo = 1 - rho
    for P_ in [sp.Poly(ct[0], t)] + minors:
        if P_.degree() <= 0:
            if P_.eval(1) <= 0: return False
            continue
        if not (P_.eval(1) > 0 and P_.eval(lo) > 0 and P_.count_roots(lo, 1) == 0): return False
    return True

def paths(d, nL, nR):
    D = poly(d); NL = poly(nL); NR = poly(nR); nP = sp.Poly(numP, s); dP = sp.Poly(denP, s); baseP = dP * D
    return [(baseP + nP * NR, nP * NL), (baseP + nP * NL, nP * NR)]

def certify(d, nL, nR):
    res = [first_loss(A, B) for A, B in paths(d, nL, nR)]
    if any(r is None for r in res): return None
    return min(r[0] for r in res), all(r[1] for r in res)

if __name__ == '__main__':
    J = json.load(open('controllers_order1_order2.json'))
    PRINTED = {'order1_symmetric': '566/1000', 'order1_any': '636/1000', 'order2_symmetric': '887/1000', 'order2_any': '887/1000'}
    for name in ('order1_symmetric', 'order1_any', 'order2_symmetric', 'order2_any'):
        e = J[name]; d, a, b = e['den'], e['nL'], e['nR']
        c = certify(d, a, b)
        line = f'{name:17s}: search value {e["search_value"]:.6f}   exact supremum of tolerated loss '
        line += 'nominal loop not strictly Hurwitz' if c is None else f'{float(c[0]):.6f}' + ('  (complete loss attained)' if c[1] else '')
        rho = sp.Rational(PRINTED[name])
        ok = all(interval_certificate(A, B, rho) for A, B in paths(d, a, b))
        line += f'   | closed-interval certificate at printed rho = {rho}: {"PASS" if ok else "FAIL"}'
        print(line, flush=True)
    print('\nself-test s^3+(1+t)s^2+(1+t)s+3t+3/4 (tangency at t=1/2):',
          first_loss(sp.Poly(s**3 + s**2 + s + sp.Rational(3, 4), s), sp.Poly(s**2 + s + 3, s)), '(expected loss 1/2)')
