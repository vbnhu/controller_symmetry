#!/usr/bin/python3
"""Numerical checks of Proposition 4, Appendix H and the values quoted in Section XII (mpmath, 40 digits).
Run: /usr/bin/python3 -B problem2_symmetric_infimum.py > problem2_symmetric_infimum.log
(i)   gamma_circ(gamma*) from (38)/(38') at the quoted plants;
(ii)  the level function l(gamma) recomputed from the geometry alone (Moebius map built from the two
      circles, no closed forms of the paper) and compared with sin(pi Theta / 2L);
(iii) achievability just above the infimum, by pulling a contracted Blaschke product back through the
      covering map and measuring the three peaks on the imaginary axis (P = (s-1)/(s-11) and the example);
(iv)  sheet distances (65) and the range 2 < gamma* <= 80 of part (e);
(v)   the lower bound (39)."""
import mpmath as mp
mp.mp.dps = 40

def L_of(g):   return mp.acosh((g * g - 5) / 4)
def Th_of(g):  return 2 * mp.atanh(mp.sqrt((g * g - 9) / (9 * (g * g - 1))))
def Lh_of(g):  return mp.acos((g * g - 5) / 4)
def Thh_of(g): return 2 * mp.atan(mp.sqrt((9 - g * g) / (9 * (g * g - 1))))
def ell(g):
    g = mp.mpf(g)
    if g > 3:  return mp.sin(mp.pi * Th_of(g) / (2 * L_of(g)))
    if g == 3: return mp.mpf(1) / 2
    return mp.sin(mp.pi * Thh_of(g) / (2 * Lh_of(g)))
def gcirc(gs):
    gs = mp.mpf(gs)
    if gs == 2: return mp.mpf(3)
    lo, hi = (mp.mpf(3) + mp.mpf(10) ** -30, mp.mpf(10) ** 6) if gs > 2 else (mp.mpf(1) + mp.mpf(10) ** -30, mp.mpf(3) - mp.mpf(10) ** -30)
    return mp.findroot(lambda g: ell(g) - 1 / gs, (lo, hi), solver="anderson", tol=1e-32)
def gcirc_bis(gs):                       # plain bisection, as a second solver
    gs = mp.mpf(gs)
    lo, hi = (mp.mpf(3), mp.mpf(10) ** 4) if gs > 2 else (mp.mpf(1) + mp.mpf(10) ** -20, mp.mpf(3))
    for _ in range(200):
        mid = (lo + hi) / 2
        if ell(mid) > 1 / gs: lo = mid
        else: hi = mid
    return (lo + hi) / 2

ok = True
print("(i) gamma_circ(gamma*)")
quoted = [("6/5  [P=(s-1)/(s-11)]", mp.mpf(6) / 5, "1.3452", 4), ("2", 2, "3.00", 2), ("3", 3, "6.21472", 5), ("4", 4, "11.58", 2),
          ("5  [Sec. XII example]", 5, "20.66704798", 8), ("6", 6, "36.19", 2), ("2.6 [0.5+-j]", mp.mpf("1.25") / mp.mpf("3.25") ** -1 if False else mp.mpf("3.25") / mp.mpf("1.25"), "4.73266", 5),
          ("2.44/1.64 [0.2+-j]", mp.mpf("2.44") / mp.mpf("1.64"), "1.87308", 5), ("2.69/1.49 [0.3+-j]", mp.mpf("2.69") / mp.mpf("1.49"), "2.53920", 5)]
for name, gs, q, nd in quoted:
    g = gcirc_bis(gs)
    good = abs(g - mp.mpf(q)) <= mp.mpf(10) ** (-nd) * mp.mpf("0.5000001")
    ok &= bool(good)
    print(f"   gamma* = {name:24s} -> {mp.nstr(g, 12):>16s}   paper {q:>12s}   {'ok' if good else 'MISMATCH'}")
g5 = gcirc_bis(5)
print("   gamma_circ(5) to 12 digits:", mp.nstr(g5, 14), "  gamma_circ(6/5):", mp.nstr(gcirc_bis(mp.mpf(6) / 5), 10))
print("   11.2 % claim: 1 - 18.344231/20.66704798 =", mp.nstr(1 - mp.mpf("18.344231") / g5, 6))

print("(ii) level function from the geometry alone")
def ell_geom(g):
    """pseudo-hyperbolic 'distance datum' of w=0 and w=1 in R_gamma, built from the circles only."""
    g = mp.mpf(g)
    c = 2 * g * g / (g * g - 1); rh = 2 * g / (g * g - 1)        # exclusion circle |w| = g|2-w|
    if g > 3:
        # common inverse points a<b of |w|=g and of the exclusion circle: a b = g^2, (a-c)(b-c)=rh^2
        S = (g * g + c * c - rh * rh) / c                        # a + b
        a = (S - mp.sqrt(S * S - 4 * g * g)) / 2; b = g * g / a
        J = lambda w: (b - w) / (a - w)
        r_out, r_in = abs(J(-g)), abs(J(c - rh))                 # images of the two circles
        lo, hi = sorted([mp.log(r_out), mp.log(r_in)])
        width = hi - lo
        h0 = (mp.log(abs(J(0))) - lo) / width; h1 = (mp.log(abs(J(1))) - lo) / width
        y0, y1 = mp.expj(mp.pi * h0), mp.expj(mp.pi * h1)        # strip -> upper half-plane
        return abs(y0 - y1) / abs(y0 - mp.conj(y1)), width
    # lune: vertices = crossing points of the two circles
    x = (g * g + c * c - rh * rh) / (2 * c); yv = mp.sqrt(g * g - x * x)
    wp, wm = mp.mpc(x, yv), mp.mpc(x, -yv)
    J = lambda w: (wp - w) / (wm - w)
    a0, a1 = mp.arg(J(-g)), mp.arg(J(c - rh))                    # the two boundary rays
    ang = lambda w: (mp.arg(J(w) * mp.expj(-a0))) % (2 * mp.pi)
    width = ang(c - rh)
    y0, y1 = mp.expj(mp.pi * ang(0) / width), mp.expj(mp.pi * ang(1) / width)
    return abs(y0 - y1) / abs(y0 - mp.conj(y1)), width
for g in ["1.05", "1.3452", "2", "2.9", "3.1", "5", "20.667", "100"]:
    lg, width = ell_geom(g); lf = ell(g)
    wf = L_of(mp.mpf(g)) if mp.mpf(g) > 3 else Lh_of(mp.mpf(g))
    good = abs(lg - lf) < mp.mpf(10) ** -25 and abs(width - wf) < mp.mpf(10) ** -25
    ok &= bool(good)
    print(f"   gamma={g:>7s}: l geom = {mp.nstr(lg, 15)}  l formula = {mp.nstr(lf, 15)}  modulus/angle {mp.nstr(width, 10)} vs {mp.nstr(wf, 10)}  {'ok' if good else 'MISMATCH'}")
print("   limits: l(1.0001) =", mp.nstr(ell("1.0001"), 8), " l(2.9999) =", mp.nstr(ell("2.9999"), 8), " l(3.0001) =", mp.nstr(ell("3.0001"), 8), " l(1e5) =", mp.nstr(ell(10 ** 5), 5))
gg = [mp.mpf(1) + mp.mpf(k) / 50 for k in range(1, 1000)]
vals = [ell(g) for g in gg]
mono = all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))
ok &= mono
print("   strictly decreasing on a grid of (1, 21):", mono)

print("(iii) achievability above the infimum (covering map pulled back; peaks on the imaginary axis)")
mp.mp.dps = 25
def cover(g):
    g = mp.mpf(g)
    disc = mp.sqrt(mp.mpc((g * g + 3) ** 2 / 4 - 4 * g * g) / 4 * 4) / 2 if False else mp.sqrt(mp.mpc(((g * g + 3) / 2) ** 2 - 4 * g * g)) / 2
    wp = (g * g + 3) / 4 + disc; wm = (g * g + 3) / 4 - disc
    Jinv = lambda v: (wm * wp - g * v * wm) / (wm - g * v)       # inverse of J(w) = wm (wp - w) / (g (wm - w))
    if g > 3:
        L, Th = L_of(g), Th_of(g); ph = mp.tan(mp.pi * Th / (4 * L))
        return lambda f: Jinv(mp.exp(L / 2 + (2 * L / mp.pi) * mp.atan((f - ph) / (1 - ph * f))))
    Lh, Th = Lh_of(g), Thh_of(g); ph = mp.tan(mp.pi * Th / (4 * Lh))
    return lambda f: Jinv(mp.exp(1j * Lh / 2 + (2j * Lh / mp.pi) * mp.atan((f - ph) / (1 - ph * f))))
def peaks(poles, z, g1, name):
    Bp = lambda s: mp.fprod([(s - p) / (s + mp.conj(p)) for p in poles])
    U = cover(g1); u = ell(g1); cu = u / mp.re(Bp(z))
    SL = lambda s: U(cu * Bp(s))
    e0 = abs(SL(z) - 1); ep = max(abs(SL(p)) for p in poles)
    om = [mp.mpf(10) ** (mp.mpf(k) / 400) for k in range(-1600, 1601)]
    om = [0] + om + [-x for x in om]
    pL = p0 = 0
    for w in om:
        v = SL(1j * w); pL = max(pL, abs(v)); p0 = max(p0, abs(v / (2 - v)))
    vinf = U(cu)                                               # value at infinity (biproper plant)
    pL = max(pL, abs(vinf)); p0 = max(p0, abs(vinf / (2 - vinf)))
    print(f"   {name}: level gamma_1 = {mp.nstr(g1, 9)}, |c_u| = {mp.nstr(abs(cu), 8)} < 1, S_L(z)-1 = {mp.nstr(e0, 3)}, max|S_L(p_i)| = {mp.nstr(ep, 3)}")
    print(f"      peaks on the axis: |S_L| <= {mp.nstr(pL, 10)}, |S_0| <= {mp.nstr(p0, 10)}  (both must be < gamma_1)")
    return abs(cu) < 1 and e0 < 1e-18 and ep < 1e-18 and pL < g1 and p0 < g1
ok &= bool(peaks([mp.mpf(11)], mp.mpf(1), mp.mpf("1.3453"), "P=(s-1)/(s-11), gamma*=6/5, lune"))
ok &= bool(peaks([mp.mpc(1, 1), mp.mpc(1, -1)], mp.mpf(1), mp.mpf("20.6671"), "P=(s-1)/(s^2-2s+2), gamma*=5, ring"))
ok &= bool(peaks([mp.mpf(1)], mp.mpf(2), mp.mpf("6.2148"), "pole 1, zero 2, gamma*=3, ring"))
# just below the infimum the same construction needs |c_u| > 1
for (gs, g1) in [(mp.mpf(6) / 5, "1.3451"), (5, "20.6670")]:
    print(f"   gamma* = {mp.nstr(mp.mpf(gs), 4)}, level {g1}: required |c_u| = l(gamma)*gamma* = {mp.nstr(ell(g1) * gs, 10)}  (> 1: infeasible on sheet zero)")
    ok &= bool(ell(g1) * gs > 1)
# constant controller k = -11/6 for P = (s-1)/(s-11)
SLc = lambda s: mp.mpf(-6) / 5 * (s - 11) / (s + 11)
pk = max(max(abs(SLc(1j * w)), abs(SLc(1j * w) / (2 - SLc(1j * w)))) for w in [0] + [mp.mpf(10) ** (mp.mpf(k) / 100) for k in range(-400, 401)])
print("   constant controller k=-11/6 for (s-1)/(s-11): worst peak on the grid =", mp.nstr(pk, 8), "(paper 3/2)")
ok &= bool(abs(pk - mp.mpf(3) / 2) < 1e-12)

print("(iv) sheets")
mp.mp.dps = 40
g = gcirc_bis(5); L = L_of(g); Th = Th_of(g)
d1 = mp.sqrt((mp.cosh(2 * mp.pi ** 2 / L) - mp.cos(mp.pi * Th / L)) / (mp.cosh(2 * mp.pi ** 2 / L) + 1))
print(f"   example gamma*=5: L = {mp.nstr(L, 8)}, d_1 = {mp.nstr(d1, 8)}, tanh(pi^2/L) = {mp.nstr(mp.tanh(mp.pi ** 2 / L), 8)}, beta_hat = 1/sqrt5 = {mp.nstr(1 / mp.sqrt(5), 8)}")
ok &= bool(mp.tanh(mp.pi ** 2 / L) > 1 / mp.sqrt(5))
def L_at(gs):                                    # modulus L at gamma = gamma_circ(gamma*), solved in L (gamma_circ is astronomically large for large gamma*)
    gs = mp.mpf(gs); lo, hi = mp.mpf(10) ** -12, mp.mpf(10) ** 4
    fL = lambda L: mp.sin(mp.pi * 2 * mp.atanh(mp.tanh(L / 2) / 3) / (2 * L)) - 1 / gs      # decreasing in L
    for _ in range(200):
        mid = (lo + hi) / 2
        if fL(mid) > 0: lo = mid
        else: hi = mid
    return (lo + hi) / 2
def margin(gs):
    return mp.tanh(mp.pi ** 2 / L_at(gs)) - 1 / mp.sqrt(mp.mpf(gs))
ms = [margin(mp.mpf(k) / 4) for k in range(9, 321)]            # gamma* = 2.25 .. 80
print("   min over gamma* in [2.25, 80] of tanh(pi^2/L) - 1/sqrt(gamma*) =", mp.nstr(min(ms), 6), " at gamma*=80:", mp.nstr(margin(80), 6))
ok &= bool(min(ms) > 0)
lo, hi = mp.mpf(80), mp.mpf(90)
for _ in range(80):
    mid = (lo + hi) / 2
    if margin(mid) > 0: lo = mid
    else: hi = mid
cross = (lo + hi) / 2
print("   the test changes sign at gamma* =", mp.nstr(cross, 6), "(paper: about 81.5)")
ok &= bool(abs(cross - mp.mpf("81.5")) < mp.mpf("0.1"))
Lc = L_at(80); print("   at gamma*=80: L =", mp.nstr(Lc, 8), " i.e. gamma_circ(80) ~ sqrt(2) exp(L/2) =", mp.nstr(mp.sqrt(2) * mp.exp(Lc / 2), 5), "; gamma_circ(10) ~", mp.nstr(mp.sqrt(4 * mp.cosh(L_at(10)) + 5), 8), "; gamma_circ(20) ~", mp.nstr(mp.sqrt(4 * mp.cosh(L_at(20)) + 5), 8))
x = 1 / mp.sqrt(80)
print("   x(1-x^2) at 1/sqrt(80) =", mp.nstr(x * (1 - x * x), 8), " log2/(2pi) =", mp.nstr(mp.log(2) / (2 * mp.pi), 8))
ok &= bool(x * (1 - x * x) > mp.log(2) / (2 * mp.pi))

print("(v) lower bound (39): gamma^3/(gamma-2) >= gamma*^3 at gamma*=5 ->", mp.nstr(mp.findroot(lambda t: t ** 3 / (t - 2) - 125, 9), 12))
print("ALL PASS" if ok else "FAIL")
