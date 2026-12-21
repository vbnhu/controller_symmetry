"""Exact check of a design for Problem 2 (worst of the three sensitivity peaks: nominal loop, loss of the
left channel, loss of the right channel), for a plant with one real zero z in the right half-plane and either
one real unstable pole p or one complex pair p, conj p (Section XII of the paper).

Input: a JSON file with the closed-loop polynomials D (nominal loop), N1, N2 (the two outage loops),
coefficients highest power first, and the plant data "poles", "zeros". The controller is k_j = X_j / Y with
N1 = d Y + n X_1, N2 = d Y + n X_2, D = d Y + n (X_1 + X_2) for the plant n/d.

Design (exact, python Fractions):
  floats -> rationals; the interpolation conditions are restored exactly:  N1(z) = D(z),  N2(z) = D(z),
  (N1+N2-D) divisible by (s-p) or by s^2 - 2 Re p s + |p|^2. For a non-symmetric design this uses a constant on N1
  and a low-order polynomial on N2; for a symmetric design (N1 = N2 in the file) one common low-order polynomial on
  both, so that the certified controller is exactly symmetric;
  the controller k_j = X_j / Y recovered by exact division and checked to be proper (deg X_j <= deg Y);
  Routh: D, N1, N2 and the controller denominator Hurwitz (the script exits with status 1 otherwise);
  if the file gives a bound B on the closed-loop pole magnitudes: all roots of D, N1, N2 have magnitude below B
  (exact Schur-Cohn test of the polynomials in s/B; exit status 1 otherwise);
  exact peak brackets by Sturm counts and bisection, printed with outward rounding (lower ends down, upper ends up).
Comparison with the symmetric class at the certified level (whether symmetric controllers can reach it):
  ring case (level > 3): 3x3 Pick test on the universal cover, all sheets in [-6, 6], mpmath 60 digits
  (sym_bound.sheet_margin), plus the test on sheet zero in interval arithmetic;
  lune case (level <= 3): Pick test after the conformal map of the lune, mpmath 60 digits.
In the printed lines, "healthy" is the nominal loop and "jam 1", "jam 2" are the two outage loops.
usage: /usr/bin/python3 -B certify_design.py <design.json>
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
import sys, json
from fractions import Fraction as F
from rlib import add, sub, sc, mul, divmod_, ev, deg, routh_hurwitz, axis_sq, sturm_count_pos
import mpmath as mp
from mpmath import iv
from sym_bound import sheet_margin, pick_min

fn = sys.argv[1]
J = json.load(open(fn))
nm = J.get('case', fn)
poles = [complex(p) for p in J['poles']]; zeros = [float(v) for v in J['zeros']]
assert len(zeros) == 1 and len(poles) == 1
D, N1, N2 = ([F(float(c)) for c in J[k]][::-1] for k in ('D', 'N1', 'N2'))
z = F(zeros[0]).limit_denominator(10**6)
pc = complex(poles[0]); sig, om = F(pc.real).limit_denominator(10**6), F(abs(pc.imag)).limit_denominator(10**6)
q = [F(-sig), F(1)] if om == 0 else [sig * sig + om * om, -2 * sig, F(1)]      # pole polynomial
print(f'== {nm}  ({fn}): pole {"%s" % sig if om == 0 else "%s +- %s j" % (sig, om)}, zero {z}, degree {deg(D)}')

# ---- restore the interpolation conditions exactly
symmetric = (N1 == N2)
if symmetric:      # one common correction c(s) on N1 = N2: remainder of 2c mod q cancels that of 2N-D, and c(z) = D(z)-N(z)
    a0 = F(0)
    _, r = divmod_(sub(add(N1, N2), D), q); r = r + [F(0)] * (len(q) - 1 - len(r))
    mult = 2
else:              # a constant on N1, then a correction c(s) on N2 whose remainder mod q cancels r, with c(z) = D(z)-N2(z)
    a0 = ev(D, z) - ev(N1, z); N1 = add(N1, [a0])
    _, r = divmod_(sub(add(N1, N2), D), q); r = r + [F(0)] * (len(q) - 1 - len(r))    # remainder, lowest first
    mult = 1
nb = len(q)
basis = [[F(0)] * i + [F(1)] for i in range(nb)]
rows, rhs = [], []
for j in range(nb - 1):                                    # remainder coefficients
    rows.append([mult * (divmod_(b, q)[1] + [F(0)] * nb)[j] for b in basis]); rhs.append(-r[j])
rows.append([ev(b, z) for b in basis]); rhs.append(ev(D, z) - ev(N2, z))
A = [row[:] + [v] for row, v in zip(rows, rhs)]           # Gauss-Jordan in rationals
for i in range(nb):
    piv = next(k for k in range(i, nb) if A[k][i] != 0); A[i], A[piv] = A[piv], A[i]
    A[i] = [x / A[i][i] for x in A[i]]
    for k in range(nb):
        if k != i and A[k][i] != 0: A[k] = [x - A[k][i] * y for x, y in zip(A[k], A[i])]
b = [A[i][-1] for i in range(nb)]
N2 = add(N2, b)
if symmetric:
    N1 = add(N1, b)
    assert N1 == N2
num = sub(add(N1, N2), D)
Y, rem = divmod_(num, q); assert rem == [0] or all(c == 0 for c in rem)
assert ev(N1, z) == ev(D, z) and ev(N2, z) == ev(D, z)
scale = max(abs(c) for c in D)
if symmetric:
    print('symmetric design: one common correction on N1 = N2 (relative to the largest coefficient %.1e): %s'
          % (float(scale), ', '.join('%.1e' % float(x / scale) for x in b)))
    print('exact: N1 = N2, i.e. the certified controller is symmetric')
else:
    print('corrections (relative to the largest coefficient %.1e): N1 %.1e, N2 %s' % (float(scale), float(a0 / scale), ', '.join('%.1e' % float(x / scale) for x in b)))
print('exact: N1(z) = N2(z) = D(z);  N1+N2-D divisible by the pole polynomial')
failed = False
# recover the controller k_j = X_j / Y of the plant n/d (n = s - z, d = pole polynomial) and check that it is proper
npoly = [-z, F(1)]
X1, r1 = divmod_(sub(D, N2), npoly); X2, r2 = divmod_(sub(D, N1), npoly)
exact_div = all(c == 0 for c in r1) and all(c == 0 for c in r2)
recon = (add(mul(q, Y), mul(npoly, X1)) == N1 and add(mul(q, Y), mul(npoly, X2)) == N2
         and add(mul(q, Y), mul(npoly, add(X1, X2))) == D)
proper = deg(X1) <= deg(Y) and deg(X2) <= deg(Y)
failed |= not (exact_div and recon and proper)
print('controller recovered exactly (N1 = dY + nX1, N2 = dY + nX2, D = dY + n(X1+X2)):', exact_div and recon,
      '; proper (deg X1, deg X2 <= deg Y = %d): %s' % (deg(Y), proper))
for nmP, P in (('D (healthy)', D), ('N1 (jam R)', N1), ('N2 (jam L)', N2), ('controller denominator', Y)):
    h = routh_hurwitz(P)[0]; failed |= not h
    print(f'Routh {nmP}: Hurwitz =', h)


def schur_inside(c):
    """Exact Schur-Cohn test: all roots of the real polynomial c (lowest power first) lie in the open unit disk."""
    c = list(c)
    while len(c) > 1:
        if abs(c[-1]) <= abs(c[0]):
            return False
        n = len(c) - 1
        c = [c[-1] * c[k + 1] - c[0] * c[n - k - 1] for k in range(n)]      # (c_n p(w) - c_0 p*(w)) / w
    return True


if 'B' in J:
    Bq = F(J['B']).limit_denominator(10**6)
    for nmP, P in (('D (healthy)', D), ('N1 (jam R)', N1), ('N2 (jam L)', N2)):
        inside = schur_inside([cf * Bq ** k for k, cf in enumerate(P)])
        failed |= not inside
        print(f'closed-loop poles of {nmP} below {Bq} in magnitude:', inside)

# ---- exact peaks
num2 = axis_sq(num)
def below(den, g):
    qq = sub(sc(axis_sq(den), g * g), num2)
    return qq[0] > 0 and qq[-1] > 0 and sturm_count_pos(qq) == 0
import math
def fmt_down(x): return '%.8f' % (F(math.floor(x * 10**8), 10**8))
def fmt_up(x): return '%.8f' % (F(math.ceil(x * 10**8), 10**8))
worst = F(0)
for nmP, den in (('healthy', D), ('jam 1  ', N1), ('jam 2  ', N2)):
    lo, hi = F(1), F(100)
    if below(den, lo):                         # unconditional (not an assert): a peak below 1 is impossible here
        print(f'{nmP}: peak below 1, the bracket is invalid'); failed = True; continue
    while not below(den, hi):                  # enlarge the upper end until the bound is certified
        hi *= 2
        if hi > 10**12:
            print(f'{nmP}: no certified upper bound below 1e12'); failed = True; break
    if not below(den, hi): continue
    for _ in range(34 + max(0, hi.numerator.bit_length() - 7)):
        mid = (lo + hi) / 2
        if below(den, mid): hi = mid
        else: lo = mid
    worst = max(worst, hi)
    print(f'{nmP}: exact peak in [{fmt_down(lo)}, {fmt_up(hi)}]')
print('worst of three (certified upper bound) = %s' % fmt_up(worst))

# ---- symmetric class at the level 'worst'
mp.mp.dps = 60
g = mp.mpf(worst.numerator) / worst.denominator
P = mp.mpc(float(sig), float(om)) if om != 0 else mp.mpf(float(sig))
P = mp.mpc(mp.mpf(sig.numerator) / sig.denominator, mp.mpf(om.numerator) / om.denominator)
Z = mp.mpf(z.numerator) / z.denominator
Bz = abs((Z - P) / (Z + mp.conj(P)))
if om != 0: Bz *= abs((Z - mp.conj(P)) / (Z + P))
print('gamma* = 1/|B_p(z)| =', mp.nstr(1 / Bz, 12))
def lune_margin(g):
    R = g; c1, r1 = 2 * g * g / (g * g - 1), 2 * g / (g * g - 1)
    x = (R * R - r1 * r1 + c1 * c1) / (2 * c1); a = x + 1j * mp.sqrt(R * R - x * x)
    mu = lambda v: (v - a) / (v - mp.conj(a))
    tb, td = mp.arg(mu(-R)), mp.arg(mu(c1 - r1)); w = (td - tb) % (2 * mp.pi)
    if not (0 < (mp.arg(mu(0)) - tb) % (2 * mp.pi) < w):
        tb, td = td, tb; w = (td - tb) % (2 * mp.pi)
    def half(v):
        m = mu(v); ang = (mp.arg(m) - tb) % (2 * mp.pi); assert 0 < ang < w
        return abs(m) ** (mp.pi / w) * mp.exp(1j * (ang * mp.pi / w - mp.pi / 2))
    nodes, vals = [Z], [half(mp.mpf(1))]
    if om == 0: nodes.append(mp.re(P)); vals.append(half(mp.mpf(0)))
    else: nodes += [P, mp.conj(P)]; vals += [half(mp.mpf(0))] * 2
    return pick_min(nodes, vals)
ring = 2 * g * g / (g * g - 1) + 2 * g / (g * g - 1) < g
if ring:
    ks = [0] if om == 0 else list(range(-6, 7))
    marg = {k: sheet_margin(g, [Z], [P if om != 0 else mp.re(P)], [k] if om != 0 else []) for k in ks}
    print('ring case; Pick margin at the certified level, per sheet k:', ', '.join(f'{k}: {mp.nstr(v, 4)}' for k, v in marg.items()))
    iv.dps = 40                                           # k = 0 in interval arithmetic
    gi = iv.mpf(worst.numerator) / iv.mpf(worst.denominator)
    bb = ((gi * gi + 3) + iv.sqrt((gi * gi - 1) * (gi * gi - 9))) / 4; aa = gi * gi / bb
    psi = lambda v: (v - aa) / (v - bb)
    Ro, Ri = (gi + aa) / (gi + bb), psi(2 * gi / (gi + 1)); L = iv.log(Ro / Ri); md = (iv.log(Ro) + iv.log(Ri)) / 2
    th = lambda v: iv.pi * (iv.log(psi(v)) - md) / L
    tz, tp = th(iv.mpf(1)), th(iv.mpf(0))
    Bi = iv.mpf(str(mp.nstr(Bz, 50)))
    lhs = abs(iv.sin((tz - tp) / 2)); rhs_ = Bi * abs(iv.cos((tz + tp) / 2))
    print('k = 0, interval arithmetic:', 'INFEASIBLE' if lhs.a > rhs_.b else 'not decided')
    ok = all(v < 0 for v in marg.values()) and lhs.a > rhs_.b
else:
    m = lune_margin(g); print('lune case; Pick margin at the certified level:', mp.nstr(m, 6)); ok = m < 0
print('=> symmetric controllers', 'CANNOT' if ok else 'may', 'reach the certified worst peak %.6f of this %s design'
      % (float(worst), 'symmetric' if symmetric else 'non-symmetric'))
if 'sym_exact' in J:
    print('symmetric infimum (value stored in the design file):', J['sym_exact'], ' gap %.3f %%' % (100 * (1 - float(worst) / J['sym_exact'])))
if failed:
    print('CERTIFICATION FAILED: a recovery, properness, stability or pole-magnitude check above is False')
    sys.exit(1)
