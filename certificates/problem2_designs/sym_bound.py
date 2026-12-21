"""Symmetric controllers in Problem 2: Pick tests on the universal cover of the ring (mpmath).

v = 1/(1+Pk) maps the RHP into  Omega_g = {|v|<g} minus {|v| >= g|2-v|},  v(zero)=1, v(pole)=0.
For g > 3 Omega is a ring.  The two boundary circles have common limit points a < b (real):
    a b = g^2,  a + b = (g^2+3)/2.
psi(v) = (v-a)/(v-b) maps the ring onto R_in < |psi| < R_out; real v left of the hole go to psi > 0.
lift: gg = log psi(v) in the strip log R_in < Re < log R_out, width L.   theta = pi (gg - mid)/L, G = exp(i theta) in RHP.
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
import sys
import mpmath as mp
mp.mp.dps = 50

def ring(g):
    g = mp.mpf(g)
    b = ((g * g + 3) + mp.sqrt((g * g - 1) * (g * g - 9))) / 4
    a = g * g / b
    psi = lambda v: (v - a) / (v - b)
    Rout = psi(-g); Rin = psi(2 * g / (g + 1))
    assert abs(abs(psi(g)) / Rout - 1) < mp.mpf(10) ** (-mp.mp.dps // 3)
    L = mp.log(Rout / Rin); mid = (mp.log(Rout) + mp.log(Rin)) / 2
    th = lambda v: mp.pi * (mp.log(psi(v)) - mid) / L
    return L, th(mp.mpf(1)), th(mp.mpf(0))          # L, theta_z, theta_p

def k0_margin(g, Bz):
    """> 0  <=>  sheet k = 0 feasible (all unstable poles lifted to one point, one real zero)"""
    L, tz, tp = ring(g)
    return Bz * abs(mp.cos((tz + tp) / 2)) - abs(mp.sin((tz - tp) / 2))

def Gamma0_ring(gs, lo=mp.mpf(3), hi=None):
    """k = 0 optimum from the ring geometry (k0_margin), bisection in log gamma. Kept as an independent cross-check of
    Gamma0 for moderate gamma*; raises ValueError if [lo, hi] does not bracket the sign change."""
    Bz = 1 / mp.mpf(gs)
    lo = mp.log(lo + mp.mpf(10) ** -30)
    hi = mp.log(10) * 8 if hi is None else mp.log(hi)
    if not (k0_margin(mp.exp(hi), Bz) > 0) or k0_margin(mp.exp(lo), Bz) > 0:
        raise ValueError('Gamma0_ring: the interval does not bracket the optimum for gamma* = %s' % gs)
    for _ in range(400):
        m = (lo + hi) / 2
        if k0_margin(mp.exp(m), Bz) > 0: hi = m
        else: lo = m
    return mp.exp(hi)

def Gamma0(gs):
    """k = 0 optimum for gamma* = gs >= 2 (Proposition 4): gamma = sqrt(4 cosh L + 5), where the modulus L > 0 solves
    sin(pi Theta / (2L)) = 1/gs with Theta = 2 atanh(tanh(L/2)/3). Solving in L stays accurate for very large gamma
    (gamma_circ(80) is about 1.16e19); gs = 2 gives the limit L -> 0, gamma = 3."""
    gs = mp.mpf(gs)
    if gs < 2: raise ValueError('Gamma0: gamma* < 2 is the lune case, not covered here')
    if gs == 2: return mp.mpf(3)
    fL = lambda L: mp.sin(mp.pi * 2 * mp.atanh(mp.tanh(L / 2) / 3) / (2 * L)) - 1 / gs      # decreasing in L, -> 1/2 - 1/gs at 0
    lo, hi = mp.mpf(10) ** -30, mp.mpf(16)
    while fL(hi) > 0:
        hi *= 2
        if hi > mp.mpf(10) ** 12: raise ValueError('Gamma0: no modulus below 1e12 for gamma* = %s' % gs)
    if not fL(lo) > 0: raise ValueError('Gamma0: gamma* = %s too close to 2 for the working precision' % gs)
    for _ in range(mp.mp.prec + 60):
        m = (lo + hi) / 2
        if fL(m) > 0: lo = m
        else: hi = m
    return mp.sqrt(4 * mp.cosh((lo + hi) / 2) + 5)

def pick_min(nodes, vals):
    n = len(nodes)
    M = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            M[i, j] = (vals[i] + mp.conj(vals[j])) / (nodes[i] + mp.conj(nodes[j]))
    d = [mp.sqrt(abs(mp.re(M[i, i]))) for i in range(n)]
    for i in range(n):
        if mp.re(M[i, i]) <= 0: return mp.mpf(-1)
    for i in range(n):
        for j in range(n): M[i, j] = M[i, j] / (d[i] * d[j])
    M = (M + M.H) / 2
    return min(mp.eigh(M, eigvals_only=True))

def sheet_margin(g, zeros, poles, ks):
    """general Pick test. zeros: real RHP zeros; poles: list of real poles or complex p (upper one); ks: sheet per complex pole"""
    L, tz, tp = ring(g)
    nodes, vals = [], []
    for z in zeros: nodes.append(mp.mpf(z)); vals.append(mp.exp(1j * tz))
    it = iter(ks)
    for p in poles:
        if mp.im(p) == 0:
            nodes.append(mp.mpc(p)); vals.append(mp.exp(1j * tp))
        else:
            k = next(it); c = 2 * mp.pi ** 2 * k / L
            nodes += [mp.mpc(p), mp.conj(p)]; vals += [mp.exp(1j * tp - c), mp.exp(1j * tp + c)]
    return pick_min(nodes, vals)

if __name__ == '__main__':
    print('== 1. cosh L = (g^2-5)/4 ?')
    for g in (3.5, 6.2147, 17.55, 20.667, 100):
        L, _, _ = ring(g); print('   g', g, ' cosh L - (g^2-5)/4 =', mp.nstr(mp.cosh(L) - (mp.mpf(g) ** 2 - 5) / 4, 5), ' L =', mp.nstr(L, 10))
    print('== 2. k=0 optimum Gamma0(gamma*):')
    for gs in (2, 2.0001, 3, 4, 5, 6):
        G = Gamma0(gs)
        cross = '' if gs == 2 else '   ring geometry: ' + mp.nstr(Gamma0_ring(gs, hi=G * 4), 12)
        print('   gamma* =', gs, ' Gamma0 =', mp.nstr(G, 12) + cross)
    print('   gamma* = 80: Gamma0 =', mp.nstr(Gamma0(80), 8), '(Proposition 4: about 1.1596e19)')
    print('== 3. same gamma*, different pole sets, full Pick matrix (k = 0 for real poles):')
    # (a) one real pole p=1, zero z=2 (gamma*=3);  (b) two real poles;  (c) double-ish;  (d) complex pair
    def gstar(z, poles):
        B = mp.mpf(1)
        for p in poles:
            B *= abs((z - p) / (z + mp.conj(p)))
            if mp.im(p) != 0: B *= abs((z - mp.conj(p)) / (z + p))
        return 1 / B
    cases = [(2, [mp.mpf(1)]), (3, [mp.mpf(1), mp.mpf('1.5')]), (3, [mp.mpf(4), mp.mpf(8)]), (2, [mp.mpf(1), mp.mpf(5)]),
             (1, [mp.mpc(1, 1)]), (1, [mp.mpc('0.5', 1)]), (1, [mp.mpc('0.3', '0.6'), mp.mpf(3)]), (1, [mp.mpc(1, '0.4')])]
    for z, poles in cases:
        gs = gstar(z, poles); nc = sum(1 for p in poles if mp.im(p) != 0)
        if gs < 2: print('   (lune case, skipped)', z, poles); continue
        G0 = Gamma0(gs)
        # bisection with the full Pick matrix on sheet 0
        lo, hi = mp.mpf(3) + mp.mpf(10) ** -20, G0 * 3
        for _ in range(90):
            m = (lo + hi) / 2
            if sheet_margin(m, [z], poles, [0] * nc) > 0: hi = m
            else: lo = m
        other = ''
        if nc == 1:
            best = max(sheet_margin(G0 * mp.mpf('1.5'), [z], poles, [k]) for k in (1, -1, 2, -2, 3, -3))
            other = '  best k!=0 Pick margin at 1.5*Gamma0: ' + mp.nstr(best, 5)
        print(f'   z={z} poles={[complex(p) for p in poles]}: gamma*={mp.nstr(gs, 8)}  Gamma0(gamma*)={mp.nstr(G0, 10)}  full-Pick threshold={mp.nstr(hi, 10)}{other}')
    print('== 4. Example plant: z=1, p=1+-j, gamma*=5.  Interval-arithmetic check of both sheets at gamma = 351/20:')
    from mpmath import iv
    iv.dps = 40
    def iv_ring(gnum, gden):
        g = iv.mpf(gnum) / iv.mpf(gden)
        b = ((g * g + 3) + iv.sqrt((g * g - 1) * (g * g - 9))) / 4; a = g * g / b
        psi = lambda v: (v - a) / (v - b)
        Rout = (g + a) / (g + b); Rin = psi(2 * g / (g + 1))
        L = iv.log(Rout / Rin); mid = (iv.log(Rout) + iv.log(Rin)) / 2
        th = lambda v: iv.pi * (iv.log(psi(v)) - mid) / L
        return L, th(iv.mpf(1)), th(iv.mpf(0))
    for gnum, gden in ((351, 20), (20667, 1000), (20668, 1000)):
        L, tz, tp = iv_ring(gnum, gden)
        Bz = iv.mpf(1) / 5
        lhs = abs(iv.sin((tz - tp) / 2)); rhs = Bz * abs(iv.cos((tz + tp) / 2))
        # k != 0: two-point Schwarz-Pick between p and conj p:  cosh(2c) <= (|p|^2 + om^2 cos 2 theta_p)/sig^2 = 2 + cos(2 theta_p)
        c = 2 * iv.pi ** 2 / L
        ch = (iv.exp(2 * c) + iv.exp(-2 * c)) / 2; need = 2 + iv.cos(2 * tp)
        print(f'   gamma={gnum}/{gden}: L in {L};  k=0: |sin|={lhs} vs B|cos|={rhs} ->',
              'INFEASIBLE' if lhs.a > rhs.b else ('feasible' if lhs.b < rhs.a else 'undecided'),
              f';  k!=0: cosh(2c) >= {mp.nstr(ch.a, 6)} vs allowed <= {mp.nstr(need.b, 6)} ->', 'INFEASIBLE' if ch.a > need.b else 'not excluded by the 2-point test')
