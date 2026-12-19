"""Fast numerical test for two unstable poles and ANY right-half-plane zeros (two channels).

The zeros enter only through the weights beta_j = B_z(p_j), B_z the Blaschke product of the zeros.
With g a real Schur function and u_j = beta_j g(p_j), the pole values are a(p_j) = (1-u_j)/(1+u_j).
  two real poles p1 != p2:  (g1, g2) real, |g_j| <= 1, |g1-g2| <= r |1-g1 g2|,  r = |p1-p2|/(p1+p2)
  complex pair p, conj p:   w = g(p) complex, 1-|w|^2 >= cos(phi) |1-w^2|,      cos(phi) = Re p/|p|
A loss rho is tolerated iff two attainable value vectors have squares that add up to 2-rho (Theorem 1).
The search is a grid with zoom on the closed-form region; no Pick matrices are formed.
Used for the grid map of Fig. 5(b) of the long version (maps/grid_maps.py) and as a cross-check of the closed forms.
Self-test:  python3 two_channel_engine.py   (compares with the coupled Nevanlinna-Pick test of coupled_pick.py; slow)"""
import numpy as np

def weights(poles, zeros):
    """poles, zeros: lists of right-half-plane points; give ONE member of each complex pair. A zero with a nonzero
    imaginary part stands for the pair (no tolerance); real zeros must be passed with imaginary part exactly 0."""
    out = []
    for p in poles:
        b = 1.0 + 0j
        for z in zeros:
            b *= (p - z) / (p + np.conj(z))
            if np.imag(z) != 0: b *= (p - np.conj(z)) / (p + z)   # one representative per complex pair: add its conjugate
        out.append(b)
    return out

psi = lambda u: ((1 - u) / (1 + u))**2

# ---------------------------------------------------------------- two real poles
def slack_rr(u1, u2, b1, b2, r):
    g1 = u1 / b1; g2 = u2 / b2
    s = np.minimum(1 - np.abs(g1), 1 - np.abs(g2))
    return np.minimum(s, r * np.abs(1 - g1 * g2) - np.abs(g1 - g2))

def margin_rr(c, b1, b2, r, n=201, zoom=5):
    lo1, hi1, lo2, hi2 = -abs(b1), abs(b1), -abs(b2), abs(b2); best = -1.0
    for _ in range(zoom):
        U1, U2 = np.meshgrid(np.linspace(lo1, hi1, n), np.linspace(lo2, hi2, n), indexing='ij')
        sL = slack_rr(U1, U2, b1, b2, r)
        X1 = c - psi(U1); X2 = c - psi(U2); ok = (X1 > 0) & (X2 > 0)
        a1 = np.sqrt(np.where(ok, X1, 1)); a2 = np.sqrt(np.where(ok, X2, 1))
        m = np.where(ok, np.minimum(sL, slack_rr((1 - a1) / (1 + a1), (1 - a2) / (1 + a2), b1, b2, r)), -1)
        i, j = np.unravel_index(np.argmax(m), m.shape); best = max(best, m[i, j])
        if best > 0: return best
        w1 = (hi1 - lo1) / 8; w2 = (hi2 - lo2) / 8
        lo1, hi1, lo2, hi2 = U1[i, j] - w1, U1[i, j] + w1, U2[i, j] - w2, U2[i, j] + w2
    return best

def sym_rr(c, b1, b2, r):
    a = np.sqrt(c / 2); u = (1 - a) / (1 + a); return slack_rr(u, u, b1, b2, r)

# ---------------------------------------------------------------- complex pair
def slack_c(w, cphi):
    return (1 - np.abs(w)**2) - cphi * np.abs(1 - w * w)

def margin_c(c, b, cphi, n=201, zoom=5):
    lo1, hi1, lo2, hi2 = -1.0, 1.0, -1.0, 1.0; best = -1.0
    for _ in range(zoom):
        A, B = np.meshgrid(np.linspace(lo1, hi1, n), np.linspace(lo2, hi2, n), indexing='ij')
        w = A + 1j * B; sL = slack_c(w, cphi)
        xi = (1 - b * w) / (1 + b * w); xr = np.sqrt(c - xi * xi + 0j)
        wr = (1 - xr) / ((1 + xr) * b)
        m = np.where(xr.real > 1e-12, np.minimum(sL, slack_c(wr, cphi)), -1)
        i, j = np.unravel_index(np.argmax(m), m.shape); best = max(best, m[i, j])
        if best > 0: return best
        w1 = (hi1 - lo1) / 8; w2 = (hi2 - lo2) / 8
        lo1, hi1, lo2, hi2 = A[i, j] - w1, A[i, j] + w1, B[i, j] - w2, B[i, j] + w2
    return best

def sym_c(c, b, cphi):
    a = np.sqrt(c / 2); return slack_c((1 - a) / ((1 + a) * b), cphi)

# ---------------------------------------------------------------- tolerated loss
def _bisect(ok, tol):
    if ok(1.0): return 1.0
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if ok(2 - mid): lo = mid
        else: hi = mid
    return lo

def rho_pair(poles, zeros, tol=1e-4):
    """Returns (rho_sym, rho_all). poles: [p1, p2] real distinct, or [p] with Im p > 0."""
    bw = weights(poles, zeros)
    if len(poles) == 2:
        b1, b2 = bw[0].real, bw[1].real; r = abs(poles[0] - poles[1]) / (poles[0] + poles[1])
        rs = _bisect(lambda c: sym_rr(c, b1, b2, r) > 0, 1e-9)
        ra = rs if rs >= 1 else max(rs, _bisect(lambda c: margin_rr(c, b1, b2, r) > 0, tol))
    else:
        p = poles[0]; b = bw[0]; cphi = p.real / abs(p)
        rs = _bisect(lambda c: sym_c(c, b, cphi) > 0, 1e-9)
        ra = rs if rs >= 1 else max(rs, _bisect(lambda c: margin_c(c, b, cphi) > 0, tol))
    return rs, ra

if __name__ == '__main__':
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from coupled_pick import rho_sup
    wd = lambda s: (s - 1) / (s + 1)
    print('check against the coupled-Pick matrices (zero at 1, Cayley map to the disk)')
    for poles in ([0.47, 0.53], [2.0, 3.0], [0.3, 0.6], [0.5, 2.0], [0.86 + 0.51j], [1.5 + 0.4j], [0.6 + 0.3j]):
        rs, ra = rho_pair(poles, [1.0], tol=1e-6)
        spec = [('r', wd(q)) for q in poles] if len(poles) == 2 else [('c', wd(poles[0]))]
        print(poles, ' engine %.5f %.5f   Pick %.5f %.5f' % (rs, ra, rho_sup([0.0], spec, True, tol=1e-6), rho_sup([0.0], spec, False, tol=1e-6)))
    print('two zeros, against the Pick matrices with two zero nodes')
    for poles, zeros in (([1.0, 3.0], [2.0, 4.0]), ([1.0, 3.0], [1.5, 2.2]), ([1.0, 1.4], [1.9, 2.5]), ([1.0 + 0.4j], [1.6, 2.4]), ([1.0, 1.5], [2.0 + 0.5j])):
        rs, ra = rho_pair(poles, zeros, tol=1e-6)
        m = lambda s: (s - 1.7) / (s + 1.7)
        zn = []
        for z in zeros: zn += [m(z)] if np.imag(z) == 0 else [m(z), m(np.conj(z))]
        spec = [('r', m(q)) for q in poles] if len(poles) == 2 else [('c', m(poles[0]))]
        print(poles, zeros, ' engine %.5f %.5f   Pick %.5f %.5f' % (rs, ra, rho_sup(zn, spec, True, tol=1e-6), rho_sup(zn, spec, False, tol=1e-6)))
