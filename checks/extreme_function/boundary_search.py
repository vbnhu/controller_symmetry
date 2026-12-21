"""Boundary search behind the extreme-function check (long version, Section V-D, complex pair of Fig. 5(b)).
Independent implementations: no code is shared with maps/two_channel_engine.py or maps/exact_two_real.py.

Two real poles
  weights()            Blaschke weights beta_j = B_z(p_j)
  xrange_g()           attainable interval of x = a(p1) for a given y = a(p2), computed in the g-plane from the region G
                       (does NOT use the Moebius map T or its coefficients)
  brute_rr()           numerical estimate of the closure optimum c = min sum y_i^2 by a two-variable search using xrange_g (both boundaries)
  corner_formula()     corner formula of Theorem 5 as stated (labelling, T, xbar, y_e)
Complex pair
  bK()                 boundary of K = {a(p)} from the degree-one boundary functions g = eps (s-a)/(s+a)
  slackK()             membership of xi in K through the lens condition of the paper (eq:lens)
  exact_c()/corner_c() numerical estimate of the two-channel optimum (bisection on c, boundary scan) and the extreme-function
                       ("corner") candidates: one channel at g = +1 or g = -1, i.e. a = (1 -+ B_z)/(1 +- B_z)
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
import numpy as np
from numpy.polynomial import polynomial as Pl

# ------------------------------------------------------------------ weights
def weights(poles, zeros):
    out = []
    for p in poles:
        b = 1.0 + 0j
        for z in zeros:
            z = complex(z)
            if z.imag == 0:                             # real zero; a nonzero imaginary part stands for a conjugate pair
                b *= (p - z.real) / (p + z.real)
            else:
                b *= (p - z) * (p - z.conjugate()) / ((p + z) * (p + z.conjugate()))
        out.append(b)
    return out

# ------------------------------------------------------------------ two real poles, g-plane
def xrange_g(y, b1, b2, r):
    """interval [xlo, xhi] of x = a(p1) given y = a(p2); from G = {|g1-g2| <= r|1-g1 g2|} only."""
    g2 = (1 - y) / (b2 * (1 + y))
    ga = (g2 + r) / (1 + r * g2); gb = (g2 - r) / (1 - r * g2)
    xa = (1 - b1 * ga) / (1 + b1 * ga); xb = (1 - b1 * gb) / (1 + b1 * gb)
    return np.minimum(xa, xb), np.maximum(xa, xb)

def yrange(b2):
    m = (1 - abs(b2)) / (1 + abs(b2)); return m, 1 / m

def _first_feasible_row(yL, yRgrid, b1, b2, r):
    """for each yL: smallest yR in the grid with sum xlo^2 <= c <= sum xhi^2 (c = yL^2+yR^2), refined by bisection.
    returns c_row (inf if none) and yR_row"""
    loL, hiL = xrange_g(yL, b1, b2, r); loR, hiR = xrange_g(yRgrid, b1, b2, r)
    c = yL[:, None]**2 + yRgrid[None, :]**2
    feas = (loL[:, None]**2 + loR[None, :]**2 <= c) & (c <= hiL[:, None]**2 + hiR[None, :]**2) & (yRgrid[None, :] >= yL[:, None])
    k = np.argmax(feas, axis=1); has = feas[np.arange(len(yL)), k]
    yR = yRgrid[k].astype(float); cr = np.full(len(yL), np.inf)
    # bisection between grid points k-1 (infeasible) and k (feasible)
    idx = np.where(has & (k > 0))[0]
    if len(idx):
        a = yRgrid[k[idx] - 1].copy(); a = np.maximum(a, yL[idx]); b = yRgrid[k[idx]].copy(); yl = yL[idx]; lL, hL = loL[idx], hiL[idx]
        for _ in range(60):
            m = 0.5 * (a + b); lR, hR = xrange_g(m, b1, b2, r); cc = yl**2 + m**2
            ok = (lL**2 + lR**2 <= cc) & (cc <= hL**2 + hR**2)
            b = np.where(ok, m, b); a = np.where(ok, a, m)
        yR[idx] = b
    cr[has] = yL[has]**2 + yR[has]**2
    return cr, yR

def brute_rr(b1, b2, r, n=1500, zooms=7, cmax=2.0):
    """closure optimum over ALL pairs: min c = yL^2+yR^2 (yL <= yR), subject to the g-plane intervals.
    returns (c, yL, yR).  Search region restricted to c <= cmax."""
    m, M = yrange(b2)
    top = min(M, np.sqrt(cmax));
    if top <= m: return np.inf, np.nan, np.nan
    yR = np.unique(np.concatenate([np.linspace(m, top, 3 * n), m + (top - m) * np.logspace(-8, 0, n)]))
    lo, hi = m, min(top, 1.0 if m < 1 else top)
    best = (np.inf, np.nan, np.nan)
    yL = np.unique(np.concatenate([np.linspace(lo, hi, n), lo + (hi - lo) * np.logspace(-9, 0, n // 2)]))
    for it in range(zooms):
        cr, yr = _first_feasible_row(yL, yR, b1, b2, r)
        k = int(np.argmin(cr))
        if cr[k] < best[0]: best = (cr[k], yL[k], yr[k])
        if not np.isfinite(cr[k]): break
        a = yL[max(k - 2, 0)]; b = yL[min(k + 2, len(yL) - 1)]
        if b - a < 1e-14: break
        yL = np.linspace(a, b, 201)
        # local yR grid around the current optimum plus the global one
        w = max(4 * (b - a), 1e-9)
        yR = np.unique(np.concatenate([np.linspace(m, top, n), np.clip(np.linspace(yr[k] - 50 * w, yr[k] + 50 * w, 4001), m, top)]))
    return best

# ------------------------------------------------------------------ corner formula (Theorem 5), as stated
def label(b1, b2):
    """labelling of the paper: beta_1 > 0 and 1/beta_1 > 1/beta_2 (allowed moves: g -> -g, swap of the poles)"""
    if b1 < 0 and b2 < 0: b1, b2 = -b1, -b2
    if b1 * b2 > 0:
        b1, b2 = min(b1, b2), max(b1, b2)
    else:
        if b1 < 0: b1, b2 = b2, b1
    return b1, b2

def Tcoef(b1, b2, r):
    bp, bm, qp, qm = b2 + b1, b2 - b1, 1 + b1 * b2, 1 - b1 * b2
    return bp - r * qp, bm + r * qm, bm - r * qm, bp + r * qp      # al, be, ga, de

def xbar_fixed(al, be, ga, de, m):
    """fixed point of T in [mu_2, 1]"""
    if abs(ga) < 1e-15 * (abs(de) + abs(al)): return be / (de - al)
    rts = np.roots([ga, de - al, -be]); rts = rts[np.abs(rts.imag) < 1e-12].real
    c = [y for y in rts if m - 1e-12 <= y <= 1 + 1e-12]
    return min(c) if c else np.nan

def corner_formula(b1, b2, r, detail=False):
    """corner formula of Theorem 5 (weights of equal sign).  returns (rho_sym, rho_star[, info])"""
    b1, b2 = label(b1, b2); assert 0 < b1 <= b2
    al, be, ga, de = Tcoef(b1, b2, r)
    m1 = (1 - b1) / (1 + b1); m2 = (1 - b2) / (1 + b2)
    xb = xbar_fixed(al, be, ga, de, m2)
    rs = min(1.0, 2 - 2 * xb * xb)
    C = m1 * m1 - m2 * m2
    # (y^2 - C)(ga y + de)^2 - (al y + be)^2 = 0
    q = Pl.polysub(Pl.polymul([-C, 0, 1], Pl.polymul([de, ga], [de, ga])), Pl.polymul([be, al], [be, al]))
    rts = Pl.polyroots(q); rts = rts[np.abs(rts.imag) < 1e-9 * (1 + np.abs(rts))].real
    cand = sorted(y for y in rts if xb * (1 + 1e-12) < y <= 1 / m2 * (1 + 1e-12))
    ye = cand[0] if cand else np.nan
    rc = min(1.0, 2 - m2 * m2 - ye * ye) if cand else -np.inf
    ra = max(rs, rc)
    if detail: return rs, ra, dict(xb=xb, ye=ye, m1=m1, m2=m2, coef=(al, be, ga, de), rc=rc, b=(b1, b2))
    return rs, ra

# ------------------------------------------------------------------ complex pair
def bK(tau, eps, p, beta):
    """boundary point of K: g = eps (s-a)/(s+a), a = |p| tan(pi tau/2), tau in [0,1]"""
    tau = np.asarray(tau, float)
    with np.errstate(all='ignore'):
        a = abs(p) * np.tan(0.5 * np.pi * tau)
        m = np.where(tau >= 1.0, -1.0 + 0j, (p - a) / (p + a))
    w = eps * m
    return (1 - beta * w) / (1 + beta * w)

def slackK(xi, p, beta):
    w = (1 - xi) / ((1 + xi) * beta); cphi = p.real / abs(p)
    return (1 - np.abs(w)**2) - cphi * np.abs(1 - w * w)

def boundary_samples(p, beta, n):
    """n points per arc, corners included exactly; denser near the corners"""
    t = 0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, n)))
    return np.concatenate([bK(t, 1, p, beta), bK(t, -1, p, beta)]), np.concatenate([t, t]), np.concatenate([np.ones(n), -np.ones(n)])

def _refine_slack(c, tau0, eps, p, beta, h):
    """local maximisation over tau of slackK(sqrt(c - xiL^2)) near tau0"""
    from scipy.optimize import minimize_scalar
    lo, hi = max(0.0, tau0 - h), min(1.0, tau0 + h)
    f = lambda t: -float(slackK(np.sqrt(c - bK(t, eps, p, beta)**2 + 0j), p, beta))
    r = minimize_scalar(f, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-13))
    return -r.fun, r.x

def feas_c(c, p, beta, xi, tau, eps, refine=True):
    """closure feasibility of c: exists xiL on the boundary of K with xiR = sqrt(c - xiL^2) in K"""
    xr = np.sqrt(c - xi * xi + 0j)
    s = np.where(xr.real > 0, slackK(xr, p, beta), -1.0)
    k = int(np.argmax(s))
    if s[k] >= 0 or not refine or s[k] < -2e-3: return s[k], k
    # refine around the three best samples
    best = s[k]
    for kk in np.argsort(s)[-3:]:
        h = 2.0 / len(tau) * 3
        v, _ = _refine_slack(c, tau[kk], eps[kk], p, beta, h)
        best = max(best, v)
    return best, k

def sym_c(p, beta, tol=1e-13):
    """symmetric optimum: smallest real xi in K -> c = 2 xi^2"""
    lo, hi = 0.0, 1.0          # xi = 1 (g = 0) is interior
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if slackK(mid + 0j, p, beta) >= 0: hi = mid
        else: lo = mid
    return 2 * hi * hi

def exact_c(p, beta, n=3000, tol=1e-11, clo=1.0):
    """numerical estimate (boundary sampling, local refinement, bisection) of the closure optimum over all pairs, restricted to c >= clo.  returns c (= clo if clo is feasible)"""
    xi, tau, eps = boundary_samples(p, beta, n)
    cs = sym_c(p, beta)
    if cs <= clo: return clo, cs
    if feas_c(clo, p, beta, xi, tau, eps)[0] >= 0: return clo, cs
    lo, hi = clo, cs
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if feas_c(mid, p, beta, xi, tau, eps)[0] >= 0: hi = mid
        else: lo = mid
    return hi, cs

def corner_c(p, beta, clo=1.0, n=4001):
    """corner candidates: one channel at g = +1 or g = -1; the other at sqrt(c - xi_corner^2) in K.  smallest such c >= clo."""
    cs = sym_c(p, beta); best = cs; which = 0
    if cs <= clo: return clo, 0
    for e in (1, -1):
        q = ((1 - e * beta) / (1 + e * beta))**2
        f = lambda c: slackK(np.sqrt(c - q + 0j), p, beta) if np.sqrt(c - q + 0j).real > 0 else -1.0
        grid = np.linspace(clo, cs, n)
        xr = np.sqrt(grid - q + 0j); s = np.where(xr.real > 0, slackK(xr, p, beta), -1.0)
        ok = s >= 0
        if not ok.any():
            # tangential touch between grid points: maximise the slack
            from scipy.optimize import minimize_scalar
            k = int(np.argmax(s)); a = grid[max(k - 1, 0)]; b = grid[min(k + 1, n - 1)]
            rr = minimize_scalar(lambda c: -f(c), bounds=(a, b), method='bounded', options=dict(xatol=1e-14))
            if -rr.fun >= 0 and rr.x < best: best, which = rr.x, e
            continue
        k = int(np.argmax(ok))
        if k == 0: c0 = clo
        else:
            a, b = grid[k - 1], grid[k]
            for _ in range(60):
                mid = 0.5 * (a + b)
                if f(mid) >= 0: b = mid
                else: a = mid
            c0 = b
        if c0 < best: best, which = c0, e
    return best, which
