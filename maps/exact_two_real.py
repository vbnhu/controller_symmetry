"""Two real simple unstable poles and ANY right-half-plane zeros (two channels; the setting of Theorem 5 of the long
version): the exact one-dimensional characterization below, evaluated numerically. The weights and the coefficients of T
are formed in 60-digit arithmetic and T(y) - y is evaluated without cancellation, so closely spaced poles are handled;
rho*_sym is the fixed point of T, and rho* is found by bisection on c with a grid over yL (resolution 1/n).

Labelling as in the paper: beta_1 > 0 and 1/beta_1 > 1/beta_2; x = a(p_1), y = a(p_2); lower boundary x >= T(y),
  T(y) = (al y + be)/(ga y + de),  al = b+ - r q+,  be = b- + r q-,  ga = b- - r q-,  de = b+ + r q+,
  b+- = beta_2 +- beta_1,  q+- = 1 +- beta_1 beta_2,  mu = (1-|beta_2|)/(1+|beta_2|),  y in [mu, 1/mu].

Exact form:       2 - rho* = max{1, c*},  c* := min { yL^2 + yR^2 :  mu <= yL, yR <= 1/mu,  T(yL)^2 + T(yR)^2 <= yL^2 + yR^2 }
          uncapped: no gain from an unequal split  <=>  T(yL)^2 + T(yR)^2 >= yL^2 + yR^2  whenever  yL^2 + yR^2 <= 2 xbar^2;
          with the cap at a complete loss the plant is also a tie under (FL), 2 xbar^2 < 1 (early return below).
Only the lower boundary enters; the upper boundary and the box are not needed.
Curvature:        with H(X) = T(sqrt X)^2,  sign H''(y^2) = - sign(D) sign(Qc(y)),  Qc(y) = 3 al ga y^2 + 4 be ga y + be de,  D = al de - be ga.

coeffs() and xbar_of() are used by exact_map_real_poles.py (the exact map of Fig. 5(a) of the long version).
Self-test:  python3 exact_two_real.py [ngrid]
  1. curvature formula against finite differences; 2. exact formula against the engine on random plants;
  3. against the engine map C (data/map_C_201.npz, shipped; regenerate with  python3 grid_maps.py C <nproc> 201).
Equal weights (Theorem 2(ii)) and plants without right-half-plane zeros ((FL), Corollary 1(b)) are ties and are handled
before the strictly ordered coefficients of coeffs() are formed.
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
import os
import sys
import numpy as np
import mpmath as mp
from two_channel_engine import weights, rho_pair
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

def weights_mp(poles, zeros, dps=60):
    """Weights beta_j = B_z(p_j) of two real poles in 60-digit arithmetic (the inputs are exact binary numbers). Closely
    spaced poles have weights whose difference is of the order of the pole separation, which binary64 cannot resolve.
    One representative per complex pair of zeros, as in two_channel_engine.weights."""
    with mp.workdps(dps):
        out = []
        for p in poles:
            p = mp.mpf(float(np.real(p))); b = mp.mpc(1)
            for z in zeros:
                zc = mp.mpc(float(np.real(z)), float(np.imag(z)))
                b *= (p - zc) / (p + mp.conj(zc))
                if mp.im(zc) != 0: b *= (p - mp.conj(zc)) / (p + zc)
            out.append(mp.re(b))
        return out

def coeffs(poles, zeros):
    """Coefficients of T, formed in 60-digit arithmetic and returned as binary64 numbers (each with full relative
    accuracy); de - al = 2 r (1 + b1 b2) is the difference that xbar_of needs, pass it as dma."""
    with mp.workdps(60):
        b1, b2 = weights_mp(poles, zeros)
        p0, p1 = (mp.mpf(float(np.real(p))) for p in poles)
        r = abs(p0 - p1) / (p0 + p1)
        if b1 < 0 and b2 < 0: b1, b2 = -b1, -b2
        if not (1 / b1 > 1 / b2 and b1 > 0): b1, b2 = b2, b1
        if b1 < 0: b1, b2 = -b1, -b2
        if not (b1 > 0 and 1 / b1 > 1 / b2):
            raise ValueError('coeffs: the weights are not strictly ordered')
        al = b1 + b2 - r * (1 + b1 * b2); be = b2 - b1 + r * (1 - b1 * b2); ga = b2 - b1 - r * (1 - b1 * b2); de = b1 + b2 + r * (1 + b1 * b2)
        mu = (1 - abs(b2)) / (1 + abs(b2))
        return tuple(float(x) for x in (al, be, ga, de, mu, b1, b2, r))

def xbar_of(al, be, ga, de, mu, dma=None):
    """symmetric optimum: smallest y in [mu, 1/mu] with y >= T(y) (fixed point of T), from ga y^2 + (de-al) y - be = 0.
    dma = de - al should be passed as 2 r (1 + b1 b2) (no cancellation). The quadratic is solved without cancellation;
    returns nan if no root lies in [mu, 1/mu] or the residual is not small."""
    B = (de - al) if dma is None else dma
    if ga == 0:
        roots = [be / B]
    else:
        disc = B * B + 4 * ga * be
        if disc < 0:
            if disc < -1e-12 * (B * B + abs(4 * ga * be)): return np.nan
            disc = 0.0
        q = -(B + np.copysign(np.sqrt(disc), B)) / 2
        roots = [q / ga] + ([-be / q] if q != 0 else [])
    cand = [y for y in roots if np.isfinite(y) and mu * (1 - 1e-12) <= y <= (1 + 1e-12) / mu]
    if not cand: return np.nan
    y = min(cand)
    if abs(ga * y * y + B * y - be) > 1e-9 * (abs(ga) * y * y + abs(B) * y + abs(be)): return np.nan
    return y

def rho_exact(poles, zeros, tol=1e-9, n=20001):
    if len(zeros) == 0:                                   # x*_sym = 0: (FL), a tie with both suprema 1
        return 1.0, 1.0, None
    w1, w2 = weights_mp(poles, zeros)
    if w1 == w2:                                          # exactly equal weights: tie (Theorem 2(ii)); nearly equal
        # weights of distinct poles are NOT ties in general and go through the strictly ordered formula below
        b = float(abs(w1)); r = abs(poles[0] - poles[1]) / (poles[0] + poles[1])
        xb = xbar_of(2 * b - r * (1 + b * b), r * (1 - b * b), -r * (1 - b * b), 2 * b + r * (1 + b * b), (1 - b) / (1 + b),
                     dma=2 * r * (1 + b * b))
        if not np.isfinite(xb):
            raise ValueError('equal weights: no finite fixed point')
        rs = min(1.0, 2 - 2 * xb * xb)
        return rs, rs, None
    al, be, ga, de, mu, b1, b2, r = coeffs(poles, zeros)
    T = lambda y: (al * y + be) / (ga * y + de)
    xb = xbar_of(al, be, ga, de, mu, dma=2 * r * (1 + b1 * b2))
    if not np.isfinite(xb):
        raise ValueError('no valid fixed point of T in [mu, 1/mu]')
    rs = min(1.0, 2 - 2 * xb * xb)
    if rs >= 1: return rs, 1.0, None
    dma = 2 * r * (1 + b1 * b2)
    Dy = lambda y: (be - dma * y - ga * y * y) / (ga * y + de)      # T(y) - y without cancellation (clustered poles)
    def feas(c):
        top = min(np.sqrt(c / 2), 1 / mu)
        if top <= mu: return False, None
        yL = np.linspace(mu, top, n); yR2 = c - yL * yL
        yR = np.sqrt(yR2); good = yR <= 1 / mu
        dL, dR = Dy(yL), Dy(yR)                                      # T^2 + T^2 - c = (T-y)(T+y) summed over both channels
        v = np.where(good, dL * (2 * yL + dL) + dR * (2 * yR + dR), 1.0)
        k = np.argmin(v); return v[k] <= 0, (yL[k], yR[k])
    lo, hi = 1.0, 2 * xb * xb; arg = (xb, xb)          # c in [1, 2 xbar^2]; hi is feasible (symmetric)
    f1, a1 = feas(lo)
    if f1: return rs, 1.0, a1
    while hi - lo > tol:
        mid = 0.5 * (lo + hi); f, a = feas(mid)
        if f: hi, arg = mid, a
        else: lo = mid
    return rs, 2 - hi, arg

def curvature_sign_pattern(poles, zeros):
    """returns (D, roots of Qc in (mu, 1/mu)), i.e. where H'' changes sign"""
    al, be, ga, de, mu, b1, b2, r = coeffs(poles, zeros)
    D = al * de - be * ga
    A, B, C = 3 * al * ga, 4 * be * ga, be * de
    rts = []
    if abs(A) > 1e-14:
        disc = B * B - 4 * A * C
        if disc >= 0: rts = sorted((-B + s * np.sqrt(disc)) / (2 * A) for s in (1, -1))
    elif abs(B) > 1e-14: rts = [-C / B]
    return D, [y for y in rts if mu < y < 1 / mu], (A, B, C), mu

if __name__ == '__main__':
    rng = np.random.default_rng(1)
    print('1. curvature formula against finite differences')
    worst = 0
    for _ in range(300):
        p = np.sort(rng.uniform(0.2, 4, 2)); zs = list(rng.uniform(0.1, 6, rng.integers(1, 4)))
        try: al, be, ga, de, mu, b1, b2, r = coeffs(list(p), zs)
        except (ValueError, ZeroDivisionError): continue
        T = lambda y: (al * y + be) / (ga * y + de); H = lambda X: T(np.sqrt(X))**2
        D, rts, (A, B, C), mu = curvature_sign_pattern(list(p), zs)
        for y in np.linspace(mu * 1.05, 0.95 / mu, 7):
            X = y * y; h = 1e-4 * X; fd = (H(X + h) - 2 * H(X) + H(X - h)) / h**2
            pred = -np.sign(D) * np.sign(A * y * y + B * y + C)
            if abs(fd) > 1e-5: worst += int(np.sign(fd) != pred)
    print('   sign mismatches:', worst)

    print('2. exact formula against the engine (random plants, 1-3 real zeros, engine tol 1e-6)')
    dev = []; n_adv = 0
    for k in range(60):
        p = np.sort(rng.uniform(0.3, 3, 2)); zs = list(rng.uniform(0.2, 5, rng.integers(1, 4)))
        if min(abs(z - q) for z in zs for q in p) < 0.05 or p[1] - p[0] < 0.05: continue
        rs, ra, arg = rho_exact(list(p), zs)
        es, ea = rho_pair(list(p), zs, tol=1e-6)
        dev.append(max(abs(rs - es), abs(ra - ea))); n_adv += ra - rs > 1e-6
    print('   plants %d, with an advantage %d, largest deviation %.1e' % (len(dev), n_adv, max(dev)))

    print('3. map C (poles 1 and 2, two real zeros), all grid points with rho_sym < 1')
    ng = sys.argv[1] if len(sys.argv) > 1 else '201'
    fn = os.path.join(DATA, f'map_C_{ng}.npz')
    if not os.path.exists(fn):
        print(f'   skipped (optional): {fn} not found (regenerate with  python3 grid_maps.py C <nproc> {ng})'); sys.exit(0)
    d = np.load(fn); X, Y, rs, ra = d['X'], d['Y'], d['rho_s'], d['rho_a']
    cnt = dict(points=0, tie=0, adv=0, convex=0, concave=0, mixed=0, mixed_tie=0, mixed_adv_local=0, mixed_adv_nonlocal=0, endpoint=0, interior=0)
    worst = 0; worst_at = None
    for i, z2 in enumerate(Y):
        for j, z1 in enumerate(X):
            if np.isnan(rs[i, j]) or rs[i, j] >= 0.9995 or z2 <= z1: continue
            try: xs, xa, arg = rho_exact([1.0, 2.0], [z1, z2], tol=1e-8, n=4001)
            except (ValueError, ZeroDivisionError): continue
            cnt['points'] += 1
            e = max(abs(xs - rs[i, j]), abs(xa - ra[i, j]))
            if e > worst: worst, worst_at = e, (z1, z2, xs, rs[i, j], xa, ra[i, j])
            adv = xa - xs > 1e-7
            cnt['adv' if adv else 'tie'] += 1
            D, rts, (A, B, C), mu = curvature_sign_pattern([1.0, 2.0], [z1, z2])
            al, be, ga, de, mu, b1, b2, r = coeffs([1.0, 2.0], [z1, z2])
            xb = xbar_of(al, be, ga, de, mu, dma=2 * r * (1 + b1 * b2))
            sgn = lambda y: -np.sign(D) * np.sign(A * y * y + B * y + C)
            if not rts:
                cnt['convex' if sgn(1.0 if mu < 1 else mu) > 0 else 'concave'] += 1
            else:
                cnt['mixed'] += 1
                if not adv: cnt['mixed_tie'] += 1
                elif sgn(xb) < 0: cnt['mixed_adv_local'] += 1
                else: cnt['mixed_adv_nonlocal'] += 1
            if adv and arg is not None: cnt['endpoint' if abs(arg[0] - mu) < 2e-3 * (1 / mu - mu) else 'interior'] += 1
    print('  ', cnt)
    print('   largest deviation from the stored map %.1e at' % worst, worst_at)
