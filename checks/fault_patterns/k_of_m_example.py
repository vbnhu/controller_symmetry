"""Example of the theorem on patterns of losses (long version, Section VI-B, Theorem 6(ii); construction in Appendix F):
any 2 of m = 3 identical input channels may lose effectiveness at the same time.

Set-up
  pattern     D = {d in [0,1]^3 with at most two nonzero entries}; at the level rho, channel j has the effectiveness
              1 - rho d_j; the largest total loss is l = max 1^T d = 2
  plant       P(s) = (s - 1)/(s^2 - 2 s cos(phi) + 1),  phi = pi/6: unstable poles e^{+-j phi}, zero at 1
  channels    x = (s - 1)/(s + 1),  h = c x (1 - x^2)/(1 - c x^2),  c = 0.999,  f = (1 + h)/(1 - h)
              a = c+ = (89, 32, 32)/400,  b = c- = (9, 72, 72)/400,  L = sum(a) = sum(b) = 153/400 = 0.3825
              psi = arg f(e^{j phi}),  rho = 4 L sin^2(psi)
              shares t_j:  rho t_j = a_j (1 - f^2) + b_j (1 - f^{-2})
With the shares t_j (sum_j t_j = T, the nominal complementary sensitivity), the loop with the effectiveness 1 - rho d_j
is internally stable iff 1 - rho d^T t has no zero in the closed right half-plane (Lemma 9 of the long version).
Since rho d^T t = (a^T d)(1 - f^2) + (b^T d)(1 - f^{-2}), the pattern enters only through a^T d and b^T d.

Checks (exit status 0 iff all pass)
  (1) exact rational arithmetic: sqrt(a^T d) + sqrt(b^T d) = 1 at the three vertex patterns (1,1,0), (1,0,1), (0,1,1);
      every d in D lies below one of them, so the sum is at most 1 on D (a, b > 0)
  (2) sum_j t_j = 1 at the pole e^{j phi} (and at its conjugate), t_j = 0 at the zero s = 1
  (3) min Re f > 0 on the imaginary axis (log grid 1e-6..1e6 rad/s): f and 1/f are analytic in the closed
      right half-plane (|h| < 1 there), so the t_j are
  (4) winding number of 1 - rho d^T t along the imaginary axis is zero for d on a grid of the three fault boxes
      {d3 = 0}, {d2 = 0}, {d1 = 0} (4e6 frequencies, log spaced on 1e-6..1e6 rad/s, plus s = 0 and infinity, where the
      function equals 1; the negative frequencies follow by conjugation). Near-zeros of size about 2.5e-7 occur at the
      vertex patterns; the largest phase step between neighbouring frequencies is printed to show that they are resolved
  (5) rho = 0.3818819... against the symmetric limit (m/l) sin^2(phi) = 0.375 (eq. (30) with (x*_sym)^2 = cos^2(phi)),
      m = 3 channels, largest total loss l = 2

usage: python3 k_of_m_example.py [ngrid]    (ngrid points per side of each fault box, default 11)"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
import sys
from fractions import Fraction
from math import isqrt
import numpy as np

PHI, C, M_CH, L_TOT = np.pi / 6, 0.999, 3, 2       # L_TOT: largest total loss l of the pattern
A_FR = [Fraction(89, 400), Fraction(32, 400), Fraction(32, 400)]
B_FR = [Fraction(9, 400), Fraction(72, 400), Fraction(72, 400)]
a = np.array([float(q) for q in A_FR]); b = np.array([float(q) for q in B_FR]); L = a.sum()
NW = 4_000_000                       # frequencies on the imaginary axis
NGRID = int(sys.argv[1]) if len(sys.argv) > 1 else 11
results = []


def report(name, ok, detail):
    results.append(ok)
    print('(%s) %-4s %s' % (name, 'PASS' if ok else 'FAIL', detail))


def f_of(s):
    x = (s - 1) / (s + 1)
    h = C * x * (1 - x * x) / (1 - C * x * x)
    return (1 + h) / (1 - h)


def shares(s, rho):
    f = f_of(s)
    return (np.multiply.outer(1 - f * f, a) + np.multiply.outer(1 - 1 / (f * f), b)) / rho


def exact_sqrt(q):
    """square root of a nonnegative rational that is a perfect square of a rational, exactly."""
    n, d = q.numerator, q.denominator
    rn, rd = isqrt(n), isqrt(d)
    if rn * rn != n or rd * rd != d:
        raise ValueError('%s is not the square of a rational' % q)
    return Fraction(rn, rd)


# ---------------------------------------------------------------- (1) vertex patterns, exact
assert sum(A_FR) == sum(B_FR) == Fraction(153, 400)
ok1, parts = True, []
for d in ((1, 1, 0), (1, 0, 1), (0, 1, 1)):
    ad = sum(ai * di for ai, di in zip(A_FR, d)); bd = sum(bi * di for bi, di in zip(B_FR, d))
    tot = exact_sqrt(ad) + exact_sqrt(bd)
    ok1 &= tot == 1
    parts.append('d = %s: sqrt(%s) + sqrt(%s) = %s' % (d, ad, bd, tot))
report(1, ok1, 'L = sum(a) = sum(b) = 153/400;  ' + ';  '.join(parts))

# ---------------------------------------------------------------- the loss rho
fp = f_of(np.exp(1j * PHI))
psi = np.angle(fp)
rho = 4 * L * np.sin(psi) ** 2

# ---------------------------------------------------------------- (2) interpolation conditions
tp = shares(np.exp(1j * PHI), rho); tpc = shares(np.exp(-1j * PHI), rho); tz = shares(1.0 + 0j, rho)
e2 = max(abs(tp.sum() - 1), abs(tpc.sum() - 1), np.abs(tz).max())
report(2, e2 < 1e-12, '|f(e^{j phi})| = %.15f;  sum t_j(e^{+-j phi}) = %.15f%+.1ej;  max |t_j(1)| = %.1e'
       % (abs(fp), tp.sum().real, tp.sum().imag, np.abs(tz).max()))

# ---------------------------------------------------------------- (3) Re f > 0 on the imaginary axis
w = np.logspace(-6, 6, NW)
f = f_of(1j * w)
k3 = int(np.argmin(f.real))
report(3, f.real.min() > 0 and f_of(0j).real > 0, 'min Re f(jw) = %.6e at w = %.4g (f(0) = f(inf) = 1)' % (f.real[k3], w[k3]))

# ---------------------------------------------------------------- (4) winding numbers on the fault boxes
u, v = 1 - f * f, 1 - 1 / (f * f)    # rho d^T t = (a^T d) u + (b^T d) v
g = np.linspace(0, 1, NGRID)
boxes = {'d3 = 0': (0, 1), 'd2 = 0': (0, 2), 'd1 = 0': (1, 2)}
worst = dict(wind=0.0, minabs=np.inf, step=0.0, at=None)
n_d, n_bad = 0, 0
for name, (p, q) in boxes.items():
    for x in g:
        for y in g:
            d = np.zeros(3); d[p], d[q] = x, y
            F = 1 - (a @ d) * u - (b @ d) * v
            F = np.concatenate([[1 + 0j], F, [1 + 0j]])            # s = 0 and s = infinity
            dth = np.angle(F[1:] / F[:-1])
            wind = dth.sum() / np.pi                               # both half-axes: twice the change over w > 0, / 2 pi
            n_d += 1
            n_bad += abs(wind) > 0.5
            mn = np.abs(F).min()
            if abs(wind) > abs(worst['wind']): worst['wind'] = wind
            if mn < worst['minabs']: worst.update(minabs=mn, at='(%g, %g, %g)' % tuple(d))
            worst['step'] = max(worst['step'], np.abs(dth).max())
resolved = worst['step'] < np.pi / 4
report(4, n_bad == 0 and resolved,
       '%d fault patterns (%d x %d per box): nonzero winding at %d; largest |winding| %.1e; '
       'smallest |1 - rho d^T t| = %.3e at d = %s; largest phase step %.3f rad (resolved: %s)'
       % (n_d, NGRID, NGRID, n_bad, abs(worst['wind']), worst['minabs'], worst['at'], worst['step'], resolved))

# ---------------------------------------------------------------- (5) against the symmetric limit
sym = M_CH / L_TOT * np.sin(PHI) ** 2
report(5, rho > sym, 'psi = %.12f rad;  rho = 4 L sin^2(psi) = %.10f  >  symmetric limit (m/l) sin^2(phi) = %.6f  (m = %d, l = %d)'
       % (psi, rho, sym, M_CH, L_TOT))

print('all checks passed' if all(results) else 'FAILED')
sys.exit(0 if all(results) else 1)
