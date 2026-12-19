"""Closed-form version of map C (Fig. 5(a) of the long version): unstable poles 1 and 2, two real zeros z1 < z2.
rho*_sym from the closed form (Corollary 1(b): 2 - 2 X*), rho* from Theorem 2(i) (exactly one zero between the poles: tie)
and Theorem 5 (corner formula, eq:corner). Also stores the values before the cap, 2 - 2 X* and 2 - min{2 X*, mu_2^2 + y_e^2},
whose level 1 gives the two complete-loss thresholds.
For one zero between the poles the all-controller value is set to the symmetric one: Theorem 2(i) gives equal
capped values, so both sit on the same side of 1 and the level-1 curves coincide. Otherwise Theorem 5 is evaluated
on both sides of the cap (no shortcut when 2 - 2 X* >= 1).
Equal nonzero weights (the curve z1 z2 = p1 p2 = 2) are a tie by Theorem 2(ii); there the symmetric value comes from the
same fixed-point quadratic with beta_1 = beta_2, because coeffs() of exact_two_real.py requires a strict order. A zero at a
pole (weight 0) is excluded from the domain and left blank. Appendix C proves that y_e exists for distinct weights of one
sign (G < 0 at x*_sym, G > 0 at 1/mu_2), so a missing root bracket is an evaluation failure, not a tie.
Same grid as map C of grid_maps.py (ngrid x ngrid on [0.05, 9]^2); unlike that map, no cell next to a pole is excluded,
and a failed evaluation inside the domain z1 < z2 aborts.
Output: data/map_C_exact_<ngrid>.npz (read by figures/fig_maps_moving_zeros.py).
usage: python3 exact_map_real_poles.py [ngrid, default 201]
At ngrid 201 the result is compared with the engine map data/map_C_201.npz if that file exists
(shipped; regenerate with  python3 grid_maps.py C <nproc> 201). The formulas are evaluated in floating point."""
import os
import sys
import numpy as np
from scipy.optimize import brentq
from exact_two_real import coeffs, xbar_of
from two_channel_engine import weights
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
NG = int(sys.argv[1]) if len(sys.argv) > 1 else 201
X = np.linspace(0.05, 9.0, NG); Y = X.copy(); P = [1.0, 2.0]
class EvalFailure(Exception): pass
def exact(z1, z2, m=4001):
    """(raw symmetric value, raw all-controller value) before the cap; None if a zero lies at a pole (excluded)."""
    w1, w2 = (w.real for w in weights(P, [z1, z2]))
    if w1 == 0 or w2 == 0: return None                       # zero at a pole: not a plant of the domain
    if abs(w1 - w2) <= 1e-12 * max(abs(w1), abs(w2)):         # equal weights: tie (Theorem 2(ii))
        b = abs(w1); r = abs(P[0] - P[1]) / (P[0] + P[1])
        xb = xbar_of(2 * b - r * (1 + b * b), r * (1 - b * b), -r * (1 - b * b), 2 * b + r * (1 + b * b), (1 - b) / (1 + b),
                     dma=2 * r * (1 + b * b))
        if not np.isfinite(xb): raise EvalFailure('equal weights: no fixed point')
        s_raw = 2 - 2 * xb * xb; return s_raw, s_raw
    al, be, ga, de, mu2, b1, b2, r = coeffs(P, [z1, z2])
    xb = xbar_of(al, be, ga, de, mu2, dma=2 * r * (1 + b1 * b2)); s_raw = 2 - 2 * xb * xb
    if b1 * b2 < 0: return s_raw, s_raw                       # one zero between the poles: tie (Theorem 2(i))
    mu1 = (1 - b1) / (1 + b1); T = lambda y: (al * y + be) / (ga * y + de)
    G = lambda y: y * y - T(y)**2 - (mu1**2 - mu2**2)
    yy = np.linspace(xb, 1 / mu2, m); g = G(yy)
    if g[0] >= 0 or not (g >= 0).any(): raise EvalFailure('no root bracket for y_e (Appendix C guarantees one)')
    k = np.argmax(g >= 0); ye = brentq(G, yy[k - 1], yy[k], xtol=1e-15)
    return s_raw, max(s_raw, 2 - mu2**2 - ye**2)              # Theorem 5 before the cap
if __name__ == '__main__':
    S = np.full((NG, NG), np.nan); A = S.copy(); fail = 0; excl = np.zeros((NG, NG), bool); neq = 0
    for i, z2 in enumerate(Y):
        for j, z1 in enumerate(X):
            if z2 - z1 < 1e-6: continue
            try: v = exact(z1, z2)
            except (EvalFailure, AssertionError, ZeroDivisionError, ValueError): fail += 1; continue
            if v is None: excl[i, j] = True
            else: S[i, j], A[i, j] = v
    up = np.subtract.outer(Y, X) >= 1e-6; dom = up & ~excl
    print('cells above the diagonal', up.sum(), 'excluded (zero at a pole)', excl.sum(), 'failed', fail,
          'nan', np.isnan(S[dom]).sum() + np.isnan(A[dom]).sum())
    if fail or np.isnan(S[dom]).any() or np.isnan(A[dom]).any(): sys.exit('unclassified cells inside the domain: nothing written')
    out = os.path.join(DATA, f'map_C_exact_{NG}.npz')
    np.savez(out, X=X, Y=Y, rho_s_raw=S, rho_a_raw=A); print('wrote', out)
    if NG != 201: sys.exit(0)
    adv = A - S; below = up & (S < 1)
    print('rho_sym<1:', below.sum(), ' tie (adv<=1e-9):', (below & (adv <= 1e-9)).sum(), ' gap:', (below & (adv > 1e-9)).sum(),
          ' gap below 0.02 points:', (below & (adv > 1e-9) & (adv < 2e-4)).sum())
    i, j = np.argmin(abs(Y - 0.4975)), np.argmin(abs(X - 0.05)); print('cell (0.05, 0.4975): before the cap sym %.5f all %.5f' % (S[i, j], A[i, j]))
    fn = os.path.join(DATA, 'map_C_201.npz')
    if not os.path.exists(fn):
        print(f'comparison with the engine skipped (optional): {fn} not found (regenerate with  python3 grid_maps.py C <nproc> 201)'); sys.exit(0)
    d = np.load(fn); rs, ra = d['rho_s'], d['rho_a']
    cs, ca = np.minimum(1, S), np.minimum(1, A); ok = up & ~np.isnan(rs)
    print('max |closed form - engine|: sym %.1e, all %.1e' % (np.nanmax(abs(cs - rs)[ok]), np.nanmax(abs(ca - ra)[ok])))
    i, j = np.argmin(abs(Y - 2.4665)), np.argmin(abs(X - 2.377)); print('cell (2.377, 2.4665): sym %.9f all %.9f (engine %.9f %.9f)' % (S[i, j], A[i, j], rs[i, j], ra[i, j]))
