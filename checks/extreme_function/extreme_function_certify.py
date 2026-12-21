"""Extreme-function check, 40-digit part (long version, Section V-D): at four of the grid points of the complex-pair map
of Fig. 5(b) where the boundary search exceeds the extreme-function value, an explicit pair of channels, checked in
40-digit arithmetic, tolerates a loss above the extreme-function value. For each point:
 1. start from the double-precision optimum, solve for the boundary pair (g_L = eL (s-aL)/(s+aL), g_R = eR (s-aR)/(s+aR)) with
    Im(xiL^2 + xiR^2) = 0 and the stationarity condition (xiL xiL', xiR xiR' real-parallel);
 2. extreme-function ("corner", g = +-1) candidates in 40 digits (bisection);
 3. an explicit STRICTLY interior pair (|g| < 1 strictly, lens slack > 0) with real sum of squares and rho above the
    extreme-function value.
Exit status 1 if step 3 fails at any of the four points.

usage: python3 extreme_function_certify.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'maps'))
import numpy as np, mpmath as mp
from boundary_search import weights, exact_c, boundary_samples, slackK, bK
from two_channel_engine import rho_pair
mp.mp.dps = 40
P = mp.mpc(1, 0.5); cphi = mp.re(P) / abs(P)
def beta_mp(z1, z2): return (P - z1) / (P + z1) * (P - z2) / (P + z2)
def slack(xi, beta):
    w = (1 - xi) / ((1 + xi) * beta); return 1 - abs(w)**2 - cphi * abs(1 - w * w)
def xi_b(a, e, beta):
    w = e * (P - a) / (P + a); return (1 - beta * w) / (1 + beta * w)
def corner_mp(beta, cs):
    best = cs
    for e in (1, -1):
        q = ((1 - e * beta) / (1 + e * beta))**2
        f = lambda c: slack(mp.sqrt(c - q), beta) if mp.re(mp.sqrt(c - q)) > 0 else mp.mpf(-1)
        grid = [1 + (cs - 1) * mp.mpf(i) / 4000 for i in range(4001)]; k = next((i for i, c in enumerate(grid) if f(c) >= 0), None)
        if k is None: continue
        if k == 0: c0 = mp.mpf(1)
        else:
            a, b = grid[k - 1], grid[k]
            for _ in range(120):
                m = (a + b) / 2
                if f(m) >= 0: b = m
                else: a = m
            c0 = b
        best = min(best, c0)
    return best
n_ok = 0
for z1, z2 in ((1.359, 2.51925), (1.7755, 1.92425), (0.55575, 0.8235), (1.74575, 1.954)):
    p = complex(P); bf = weights([p], [z1, z2])[0]; beta = beta_mp(mp.mpf(z1), mp.mpf(z2))
    ce, cs = exact_c(p, bf, n=3000, tol=1e-12)
    xi, tau, eps = boundary_samples(p, bf, 3000); c = ce + 1e-9; xr = np.sqrt(c - xi * xi + 0j); s = np.where(xr.real > 0, slackK(xr, p, bf), -1.0); k = int(np.argmax(s))
    aL0 = abs(p) * np.tan(0.5 * np.pi * tau[k]); eL = int(eps[k]); wR = (1 - xr[k]) / ((1 + xr[k]) * bf)
    cand = [(abs((p * (1 - wR / e) / (1 + wR / e)).imag), e, (p * (1 - wR / e) / (1 + wR / e)).real) for e in (1, -1)]; _, eR, aR0 = min(cand)
    def F(aL, aR):
        xL = xi_b(aL, eL, beta); xR = xi_b(aR, eR, beta)
        dL = mp.diff(lambda t: xi_b(t, eL, beta), aL); dR = mp.diff(lambda t: xi_b(t, eR, beta), aR)
        return mp.im(xL**2 + xR**2), mp.im(xL * dL * mp.conj(xR * dR))
    sol = mp.findroot(F, (mp.mpf(aL0), mp.mpf(aR0)), tol=1e-30, maxsteps=100)
    aL, aR = sol[0], sol[1]; xL = xi_b(aL, eL, beta); xR = xi_b(aR, eR, beta); cpair = mp.re(xL**2 + xR**2)
    # symmetric optimum: smallest real xi in K
    lo, hi = mp.mpf(0), mp.mpf(1)
    for _ in range(130):
        m = (lo + hi) / 2
        if slack(m, beta) >= 0: hi = m
        else: lo = m
    csym = 2 * hi * hi; ccor = corner_mp(beta, csym)
    gL = eL * (P - aL) / (P + aL); gR = eR * (P - aR) / (P + aR)
    print('zeros %.5f %.5f: beta = %s' % (z1, z2, mp.nstr(beta, 10)))
    print('   boundary pair: branches (%+d, %+d), a_L = %s, a_R = %s; g_L(p) = %s, g_R(p) = %s (corners are +-1)' % (eL, eR, mp.nstr(aL, 12), mp.nstr(aR, 12), mp.nstr(gL, 8), mp.nstr(gR, 8)))
    print('   Im(sum xi^2) = %s;  rho: symmetric %s, corner candidate %s, non-corner pair %s  (double-precision search %.10f)' % (mp.nstr(mp.im(xL**2 + xR**2), 3), mp.nstr(2 - csym, 14), mp.nstr(2 - ccor, 14), mp.nstr(2 - cpair, 14), 2 - ce))
    # first-order condition: nu = xi * inward normal, must be positively parallel
    def inward(a, e):
        t = mp.diff(lambda q: xi_b(q, e, beta), a); n = 1j * t / abs(t); x = xi_b(a, e, beta)
        return n if slack(x + mp.mpf(10)**-8 * n, beta) > 0 else -n
    nuL = xL * inward(aL, eL); nuR = xR * inward(aR, eR)
    print('   arg(nu_L) - arg(nu_R) = %s rad (0: normals positively parallel), Re nu > 0: %s' % (mp.nstr(mp.arg(nuL / nuR), 5), mp.re(nuL) > 0))
    # strictly interior pair above the corner value
    target = (cpair + ccor) / 2; ok = False
    for dl in (mp.mpf(10)**-3, mp.mpf(10)**-4, mp.mpf(10)**-5, mp.mpf(10)**-6):
        wL = (1 - dl) * gL; xLi = (1 - beta * wL) / (1 + beta * wL); xRi = mp.sqrt(target - xLi**2); sR = slack(xRi, beta); sL = slack(xLi, beta)
        if sL > 0 and sR > 0 and mp.re(xRi) > 0: ok = True; break
    print('   strictly interior pair with real c = %s (rho = %s > corner %s): %s; lens slacks %s, %s' % (mp.nstr(target, 12), mp.nstr(2 - target, 12), mp.nstr(2 - ccor, 12), ok, mp.nstr(sL, 4), mp.nstr(sR, 4)))
    n_ok += bool(ok and target < ccor)
    es, ea = rho_pair([p], [z1, z2], tol=1e-7); print('   two_channel_engine at tol 1e-7 (strict feasibility): rho_sym %.8f, rho_all %.8f' % (es, ea))
print('explicit pairs above the extreme-function value: %d of 4' % n_ok)
sys.exit(0 if n_ok == 4 else 1)
