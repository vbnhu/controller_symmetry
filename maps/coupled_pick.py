"""Coupled Nevanlinna-Pick test for one-at-a-time loss tolerance with two identical input channels.

An independent implementation (Pick matrices, local optimisation over the split of the pole values), used only
by the self-test of two_channel_engine.py. Points are given in the unit disk (after a Cayley map).

Class: every LTI internally stabilizing two-row controller (necessity AND sufficiency in
this class, simple poles).  a=sqrt(1-rho*t1), b=sqrt(1-rho*t2) are positive real on the disk,
a(zero)=b(zero)=1, a(pole)^2+b(pole)^2 = 2-rho.
Feasible iff there is a split u_j (a^2=c/2+u_j, b^2=c/2-u_j at pole j) making both
positive-real Pick matrices positive definite.
Self-test:  python3 coupled_pick.py   (near-double pole against the closed forms; one real pole: no advantage)
"""
import numpy as np, itertools, sys
from scipy.optimize import minimize

def pick_min_eig(nodes, vals):
    n = len(nodes)
    M = np.empty((n, n), complex)
    for k in range(n):
        for l in range(n):
            M[k, l] = (vals[k] + np.conj(vals[l])) / (1 - nodes[k] * np.conj(nodes[l]))
    # normalise by diagonal to make the eigenvalue scale-free
    d = np.sqrt(np.abs(np.diag(M).real)) + 1e-300
    M = M / np.outer(d, d)
    return np.linalg.eigvalsh((M + M.conj().T) / 2)[0]

def margin(zeros, poles_spec, c, u):
    """poles_spec: list of ('r', p) real pole or ('c', p) complex pair (upper one given).
    u: real vector, one real per real pole, two reals per complex pair."""
    nodes = list(zeros); va = [1.0] * len(zeros); vb = [1.0] * len(zeros)
    i = 0
    for kind, p in poles_spec:
        if kind == 'r':
            uu = u[i]; i += 1
            A = c / 2 + uu; B = c / 2 - uu
            if A <= 0 or B <= 0: return -1.0
            nodes.append(p); va.append(np.sqrt(A)); vb.append(np.sqrt(B))
        else:
            uu = u[i] + 1j * u[i + 1]; i += 2
            x = np.sqrt(c / 2 + uu + 0j); y = np.sqrt(c / 2 - uu + 0j)
            nodes += [p, np.conj(p)]; va += [x, np.conj(x)]; vb += [y, np.conj(y)]
    return min(pick_min_eig(nodes, va), pick_min_eig(nodes, vb))

def best_margin(zeros, poles_spec, c, sym=False, starts=40, seed=0):
    nu = sum(1 if k == 'r' else 2 for k, _ in poles_spec)
    if sym: return margin(zeros, poles_spec, c, np.zeros(nu)), np.zeros(nu)
    rng = np.random.default_rng(seed); best = (-9, None)
    for s in range(starts):
        u0 = np.zeros(nu) if s == 0 else rng.normal(scale=0.3 * c, size=nu)
        r = minimize(lambda u: -margin(zeros, poles_spec, c, u), u0, method='Nelder-Mead',
                     options=dict(xatol=1e-10, fatol=1e-13, maxiter=4000))
        if -r.fun > best[0]: best = (-r.fun, r.x)
    return best

def rho_sup(zeros, poles_spec, sym, tol=1e-7):
    lo, hi = 0.0, 1.0
    if best_margin(zeros, poles_spec, 1.0, sym)[0] > 0: return 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if best_margin(zeros, poles_spec, 2 - mid, sym)[0] > 0: lo = mid
        else: hi = mid
    return lo

if __name__ == '__main__':
    # 1. reproduce the double-pole family by two close real poles +-e
    print('--- near-double pole vs closed forms')
    for d in (0.2, 0.3, 0.4):
        l = (1 - d) / (1 + d)
        rs = min(1, 8 * d**2 / (1 + d**2)**2); ra = min(1, ((np.sqrt(2 - l**4) - l**2) / (1 + l**2))**2)
        e = 1e-3
        spec = [('r', e), ('r', -e)]
        print(d, 'sym', rho_sup([d], spec, True), rs, 'asym', rho_sup([d], spec, False), ra)
    # 2. one simple real pole: no benefit expected
    print('--- single real pole')
    for d in (0.2, 0.4, 0.6):
        spec = [('r', 0.0)]
        print(d, rho_sup([d], spec, True), rho_sup([d], spec, False))
