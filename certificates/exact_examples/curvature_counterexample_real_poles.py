#!/usr/bin/python3
"""Section V-B: the local test (19) of Theorem 3(ii) is not necessary for a gap, not even for two real poles.
Poles 1, 2; zeros 8/25, 13/5: Q(e) > 0 for every tangent e, yet rho*_sym < 0.349007868 while two channels with
the squared pole values printed in the paper tolerate the loss 0.349195.
Exact rationals where possible (weights, sums of squares), mpmath (50 digits) otherwise.
Run: /usr/bin/python3 -B curvature_counterexample_real_poles.py
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
from fractions import Fraction as Fr
import mpmath as mp
mp.mp.dps = 50

zs = [Fr(8, 25), Fr(13, 5)]
def Bz(p):
    out = Fr(1)
    for z in zs:
        out *= (p - z) / (p + z)
    return out
# order (p1, p2) = (2, 1) as in the paper
p1, p2 = Fr(2), Fr(1)
b1s, b2s = Bz(p1), Bz(p2)
print("signed weights at (2,1):", b1s, b2s)
assert b1s == Fr(-63, 667) and b2s == Fr(-68, 297)
b1, b2 = abs(b1s), abs(b2s)          # signed and sorted coordinates, sigma = -1
assert 0 < b1 < b2
r = abs(p1 - p2) / (p1 + p2)
assert r == Fr(1, 3)
k1 = b2 + b1 - r * (1 + b1 * b2)
k2 = b2 - b1 + r * (1 - b1 * b2)
k3 = b1 - b2 + r * (1 - b1 * b2)
k4 = b2 + b1 + r * (1 + b1 * b2)
print("kappa:", k1, k2, k3, k4)
assert k3 > 0 and k2 > 0 and k4 > 0 and k1 * k4 + k2 * k3 == 4 * b1 * b2 * (1 - r * r)
mu1, mu2 = (1 - b1) / (1 + b1), (1 - b2) / (1 + b2)

# x*_sym: fixed point of T in [mu2, 1]:  k3 x^2 + (k1 - k4) x + k2 = 0
A, B, C = k3, k1 - k4, k2
disc = B * B - 4 * A * C
roots = [(-mp.mpf(B.numerator) / B.denominator + s * mp.sqrt(mp.mpf(disc.numerator) / disc.denominator)) / (2 * mp.mpf(A.numerator) / A.denominator) for s in (-1, 1)]
print("fixed points of T:", [mp.nstr(x, 15) for x in roots], " mu2 =", float(mu2))
xs = [x for x in roots if float(mu2) <= x <= 1]
assert len(xs) == 1
xstar = xs[0]
# independent cross-check of x*_sym from gamma_I: u*^2 = smallest generalized eigenvalue of diag(b) C diag(b) w.r.t. C
P = [mp.mpf(2), mp.mpf(1)]
bb = [mp.mpf(b1.numerator) / b1.denominator, mp.mpf(b2.numerator) / b2.denominator]
Cm = mp.matrix(2, 2); Dm = mp.matrix(2, 2)
for i in range(2):
    for k in range(2):
        Cm[i, k] = 1 / (P[i] + P[k]); Dm[i, k] = bb[i] * bb[k] / (P[i] + P[k])
ev = mp.eig(mp.inverse(Cm) * Dm)[0]
ustar = mp.sqrt(min(mp.re(e) for e in ev))
xstar2 = (1 - ustar) / (1 + ustar)
print("x*_sym (fixed point) =", mp.nstr(xstar, 20), "  (Pick pencil) =", mp.nstr(xstar2, 20))
assert abs(xstar - xstar2) < mp.mpf(10) ** -40
Xs = xstar ** 2
rho_sym = 2 * (1 - Xs)
print("rho*_sym =", mp.nstr(rho_sym, 15), " paper: < 0.349007868")
assert rho_sym < mp.mpf("0.349007868") and rho_sym > mp.mpf("0.349007")

f = lambda q: mp.mpf(q.numerator) / q.denominator
K1, K2, K3, K4 = f(k1), f(k2), f(k3), f(k4)
T = lambda y: (K1 * y + K2) / (K4 - K3 * y)
# Upsilon and H'' (eq. (55))
Ups = lambda y: 3 * K1 * K3 * y ** 2 + 4 * K2 * K3 * y - K2 * K4
H = lambda X: T(mp.sqrt(X)) ** 2
Hp = mp.diff(H, Xs); Hpp = mp.diff(H, Xs, 2)
Hpp_formula = (K1 * K4 + K2 * K3) * Ups(xstar) / (2 * xstar ** 3 * (K4 - K3 * xstar) ** 4)
print("Upsilon(x*) =", mp.nstr(Ups(xstar), 10), " paper: > 0.0068")
print("H'(X*) =", mp.nstr(Hp, 12), " H''(X*) numeric =", mp.nstr(Hpp, 12), " by (55) =", mp.nstr(Hpp_formula, 12))
assert Ups(xstar) > mp.mpf("0.0068") and Hpp > 0 and Hp < 1 and abs(Hpp - Hpp_formula) < mp.mpf(10) ** -20

# Q(e) from the paper's general formula (19) and from the H'' formula
bsig = [-bb[0], -bb[1]]            # true weights (negative); Q does not depend on the sign convention
M0 = mp.matrix(2, 2)
for i in range(2):
    for k in range(2):
        M0[i, k] = (1 - ustar ** 2 / (bsig[i] * bsig[k])) / (P[i] + P[k])
E, V = mp.eigsy(M0)
print("eig(M0) =", [mp.nstr(e, 6) for e in E])
kidx = 0 if abs(E[0]) < abs(E[1]) else 1
nu = V[:, kidx]
nu = nu / mp.sqrt((nu.T * Cm * nu)[0])
lam = mp.matrix([nu[i] * (Cm * nu)[i] for i in range(2)])
lam_H = mp.matrix([1 / (1 - Hp), -Hp / (1 - Hp)])
print("lambda (17) =", [mp.nstr(x, 12) for x in lam], "  (1,-H')/(1-H') =", [mp.nstr(x, 12) for x in lam_H])
assert max(abs(lam[i] - lam_H[i]) for i in range(2)) < mp.mpf(10) ** -25
e = mp.matrix([Hp, 1])
assert abs(lam[0] * e[0] + lam[1] * e[1]) < mp.mpf(10) ** -25
# pseudoinverse of rank-one M0
other = 1 - kidx
vo = V[:, other]
M0p = (vo * vo.T) / E[other]
nue = mp.matrix([e[i] * nu[i] for i in range(2)])
be = mp.matrix([e[i] * (Cm * nu)[i] for i in range(2)]) + Cm * nue
lam_e2 = lam[0] * e[0] ** 2 + lam[1] * e[1] ** 2
KW = ((be.T * M0p * be)[0] - (nue.T * Cm * nue)[0]) / (1 - xstar ** 2) - lam_e2 / (1 - xstar)
Q18 = lam_e2 + 2 * xstar * KW
QH = Hpp * (2 * xstar * e[1]) ** 2 / (2 * (1 - Hp))
print("Q(e) by (19) =", mp.nstr(Q18, 12), "  by H'' formula =", mp.nstr(QH, 12))
assert Q18 > 0 and abs(Q18 - QH) < mp.mpf(10) ** -20

# the two channels: squared pole values at the poles (2, 1)
chan = {"L": (Fr("0.6847205"), Fr("0.3937273")), "R": (Fr("0.9660845"), Fr("1.2570777"))}
s1 = chan["L"][0] + chan["R"][0]; s2 = chan["L"][1] + chan["R"][1]
print("sums of squares:", s1, s2, " rho =", 2 - s1)
assert s1 == s2 == Fr("1.650805") and 2 - s1 == Fr("0.349195")
for name, (X1, X2) in chan.items():
    x, y = mp.sqrt(f(X1)), mp.sqrt(f(X2))
    # true (unsigned) coordinates: g_i = (1-a_i)/(beta_i (1+a_i)), beta_i < 0
    g = [(1 - x) / (bsig[0] * (1 + x)), (1 - y) / (bsig[1] * (1 + y))]
    Pk = mp.matrix([[(1 - g[0] ** 2) / (2 * P[0]), (1 - g[0] * g[1]) / (P[0] + P[1])],
                    [(1 - g[0] * g[1]) / (P[0] + P[1]), (1 - g[1] ** 2) / (2 * P[1])]])
    ev = mp.eigsy(Pk, eigvals_only=True)
    lens = r * 0 + abs(1 - g[0] * g[1]) * f(r) - abs(g[0] - g[1])
    print(f"channel {name}: g = ({mp.nstr(g[0], 9)}, {mp.nstr(g[1], 9)}), min eig Pick = {mp.nstr(min(ev), 6)}, "
          f"slack r|1-g1g2|-|g1-g2| = {mp.nstr(lens, 6)}, x - T(y) = {mp.nstr(x - T(y), 6)}")
    assert min(ev) > 0 and abs(g[0]) < 1 and abs(g[1]) < 1 and lens > 0 and x > T(y)
print("gap: rho = 0.349195 >", mp.nstr(rho_sym, 12), " although Q(e) > 0  -> counterexample CONFIRMED")

# Theorem 5 on the same plant
Fh = lambda y: y ** 2 - T(y) ** 2 - (f(mu1) ** 2 - f(mu2) ** 2)
# smallest root in (x*, 1/mu2]: scan
ys = mp.linspace(xstar, 1 / f(mu2), 20001)
ye = None
for a, b in zip(ys[:-1], ys[1:]):
    if Fh(a) < 0 <= Fh(b):
        ye = mp.findroot(Fh, (a, b), solver="bisect"); break
corner = f(mu2) ** 2 + ye ** 2
print("y_e =", mp.nstr(ye, 12), " mu2^2+y_e^2 =", mp.nstr(corner, 12), " 2X* =", mp.nstr(2 * Xs, 12))
rho5 = 2 - max(1, min(2 * Xs, corner))
print("Theorem 5: rho* =", mp.nstr(rho5, 12), " (>= 0.349195 required)")
assert rho5 >= mp.mpf("0.349195")
print("ALL PASS")
