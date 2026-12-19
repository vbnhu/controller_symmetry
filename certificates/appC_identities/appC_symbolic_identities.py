"""Checks for the proof of Theorem 5 (two real poles, arbitrary zeros; Appendix C of the paper).
Run: /usr/bin/python3 -B appC_symbolic_identities.py > appC_symbolic_identities.log
Part A: exact symbolic identities used in Appendix C (sympy). Item A7 is the identity for N_9, the only step
        of the proof that is not carried out by hand; in A7, a = b_1, c = b_2, p = 1-a, q = 1-c, Q = U_3, and
        E = N_9.
Part B: the corner formula (27), 2-rho* = max{1, min(2X*, mu_2^2+y_e^2)} (A = mu_2^2 below), against an
        independent direct optimisation over the Pick region (numpy/scipy), for both signs
        sigma = sgn B_z(p_1), and against Theorem 4 when n_z = 1.
Part C: sign pattern of Upsilon in (55) on random data.
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
import math, random
import sympy as sp
import numpy as np
from scipy.optimize import minimize, brentq

print('=== Part A: symbolic identities ===')
b1, b2, r, y, g2 = sp.symbols('beta1 beta2 r y g2', positive=True)
k1 = b2 + b1 - r*(1 + b1*b2)
k2 = b2 - b1 + r*(1 - b1*b2)
k3 = b1 - b2 + r*(1 - b1*b2)
k4 = b2 + b1 + r*(1 + b1*b2)
T = (k1*y + k2)/(k4 - k3*y)
# A1: T is the composition  y -> g2 -> (g2+r)/(1+r g2) -> x
G2 = (1 - y)/(b2*(1 + y))
G1 = (G2 + r)/(1 + r*G2)
assert sp.simplify((1 - b1*G1)/(1 + b1*G1) - T) == 0
print('A1  T(y) = M1((g2+r)/(1+r g2)), g2 = (1-y)/(beta2(1+y))            : ok')
# A2: determinant and the two decompositions used for positivity
assert sp.expand(k1*k4 + k2*k3 - 4*b1*b2*(1 - r**2)) == 0
assert sp.expand((k4 - k3*y) - ((1 + y)*b2*(1 + r*b1) + (1 - y)*(r + b1))) == 0
assert sp.expand((k1*y + k2) - ((1 + y)*b2*(1 - r*b1) + (1 - y)*(r - b1))) == 0
print('A2  k1k4+k2k3 = 4 b1 b2 (1-r^2); numerator/denominator decompositions : ok')
# A3: end-point values T(mu2)=mu1, T(1/mu2)=1/mu1, T(1)<1
mu1, mu2 = (1 - b1)/(1 + b1), (1 - b2)/(1 + b2)
assert sp.simplify(T.subs(y, mu2) - mu1) == 0
assert sp.simplify(T.subs(y, 1/mu2) - 1/mu1) == 0
assert sp.simplify(T.subs(y, 1) - (1 - b1*r)/(1 + b1*r)) == 0
print('A3  T(mu2)=mu1, T(1/mu2)=1/mu1, T(1)=(1-b1 r)/(1+b1 r)               : ok')
# A4: F(A)+F(1/A) = (mu1^2-mu2^2)(1 - 1/(mu1^2 mu2^2))
m1, m2 = sp.symbols('mu1 mu2', positive=True)
assert sp.simplify((m1**2 - m2**2) + (m1**-2 - m2**-2) - (m1**2 - m2**2)*(1 - 1/(m1**2*m2**2))) == 0
print('A4  F(A)+F(1/A) = (mu1^2-mu2^2)(1-1/(mu1 mu2)^2)                     : ok')
# A5: H'(X) = c_H f(b),  H''(X) = c_H (k3/k4)^2 f'(b)/(2b),  b = k3 y/k4
X = sp.symbols('X', positive=True)
K1, K2, K3, K4 = sp.symbols('kappa1:5', positive=True)   # generic (K1 may be negative; identity is rational)
Tg = (K1*sp.sqrt(X) + K2)/(K4 - K3*sp.sqrt(X))
H = Tg**2
t, k0 = sp.symbols('t kappa0')
f = (1 + k0*t)/(t*(1 - t)**3)
cH = K2*K3*(K1*K4 + K2*K3)/K4**4
bX = K3*sp.sqrt(X)/K4
subs0 = {k0: K1*K4/(K2*K3), t: bX}
assert sp.simplify(sp.diff(H, X) - cH*f.subs(subs0)) == 0
assert sp.simplify(sp.diff(H, X, 2) - cH*(K3/K4)**2*(sp.diff(f, t)/(2*t)).subs(subs0)) == 0
assert sp.simplify(sp.diff(f, t) - (3*k0*t**2 + 4*t - 1)/(t**2*(1 - t)**4)) == 0
print("A5  H' = c_H f(b), H'' = c_H (k3/k4)^2 f'(b)/(2b), f' = (3k0 b^2+4b-1)/(b^2(1-b)^4) : ok")
# A6: Upsilon(y) of (55) in the scaled variable
Ups = 3*K1*K3*y**2 + 4*K2*K3*y - K2*K4
assert sp.simplify(Ups.subs(y, K4*t/K3) - K2*K4*(3*(K1*K4/(K2*K3))*t**2 + 4*t - 1)) == 0
print('A6  Upsilon(y) = k2 k4 (3 k0 b^2 + 4 b - 1)                           : ok')
# A7: the elimination.  a=b_1, c=b_2, f(a)=f(c).
a, c = sp.symbols('a c')
p, q = 1 - a, 1 - c
k0sol = (a*p**3 - c*q**3)/(a*c*(q**3 - p**3))
assert sp.simplify(f.subs({t: a, k0: k0sol}) - f.subs({t: c, k0: k0sol})) == 0
Q = p**2 + p*q + q**2
assert sp.expand(q**3 - p**3 - (a - c)*Q) == 0
N = lambda s: 3*k0sol*s**2 + 4*s - 1
Na = p*(p**2*(3*a**2 - 4*a*c + c) - c*q**3)/(c*(a - c)*Q)
Nc = -q*(q**2*(3*c**2 - 4*a*c + a) - a*p**3)/(a*(a - c)*Q)
assert sp.simplify(N(a) - Na) == 0 and sp.simplify(N(c) - Nc) == 0
E = c**2*q**3*(p**2*(3*a**2 - 4*a*c + c) - c*q**3) - a**2*p**3*(q**2*(3*c**2 - 4*a*c + a) - a*p**3)
U1 = (2 - a - c)*(1 - a - c)
U2 = (1 - a)*(1 - c)
W = U1**2 - U1*U2 + U2**2
assert sp.expand(E - (a - c)**3*(a*(a - 1) + c*(c - 1))*W) == 0
total = (sp.diff(f, t)/t).subs(t, a) + (sp.diff(f, t)/t).subs(t, c)
target = (a - c)**2*(a*(a - 1) + c*(c - 1))*W/(a**3*c**3*p**3*q**3*Q)
assert sp.simplify(total.subs(k0, k0sol) - target) == 0
print("A7  E = (a-c)^3 [a(a-1)+c(c-1)] (U1^2-U1U2+U2^2);")
print("    f'(a)/a + f'(c)/c = (a-c)^2 [a(a-1)+c(c-1)] (U1^2-U1U2+U2^2) / (a^3 c^3 (1-a)^3 (1-c)^3 Q) : ok")
print('    factor of (U1^2-U1U2+U2^2):', sp.factor(sp.simplify(total.subs(k0, k0sol)/W)))

print()
print('=== Part B: corner formula against direct optimisation ===')
J = lambda u: (1 - u)/(1 + u)


def formula(B1, B2, rr):
    """B1 = B_z(p_1), B2 = B_z(p_2) (same sign, different modulus), rr = |p1-p2|/(p1+p2).
    Returns c* = min(2X*, A + y_e^2) and its two candidates."""
    sig = 1.0 if B1 > 0 else -1.0
    be1, be2 = sorted([abs(B1), abs(B2)])
    kk1 = be2 + be1 - rr*(1 + be1*be2); kk2 = be2 - be1 + rr*(1 - be1*be2)
    kk3 = be1 - be2 + rr*(1 - be1*be2); kk4 = be2 + be1 + rr*(1 + be1*be2)
    assert kk3 >= -1e-13, 'Schwarz-Pick violated: not a Blaschke weight pair'
    Tf = lambda yy: (kk1*yy + kk2)/(kk4 - kk3*yy)
    A = J(be2)**2
    F = lambda XX: Tf(math.sqrt(XX))**2 - XX
    FA = F(A)
    assert abs(FA - (J(be1)**2 - A)) < 1e-12 and FA > 0
    # X* = zero of F in (A, 1): F>0 on [A,X*), F(1)<0; first zero by a fine scan + brentq
    xs = np.linspace(A, 1, 20001)
    vals = np.array([F(v) for v in xs])
    i = int(np.argmax(vals <= 0))
    Xs = brentq(F, xs[i-1], xs[i], xtol=1e-15)
    # y_e^2 = first zero of F + FA after X*
    xs2 = np.linspace(Xs, 1/A, 40001)
    vals2 = np.array([F(v) + FA for v in xs2])
    i2 = int(np.argmax(vals2 <= 0))
    Xe = brentq(lambda v: F(v) + FA, xs2[i2-1], xs2[i2], xtol=1e-15)
    return min(2*Xs, A + Xe), 2*Xs, A + Xe, sig


def direct(B1, B2, rr, n=241, iters=34):
    """Independent value of c*: bisection on c of the feasibility of
       (x_L,y_L) and (sqrt(c-x_L^2), sqrt(c-y_L^2)) both in the CLOSED Pick region,
    in the ORIGINAL g-coordinates (no sign normalisation, no map T).  For each c the
    largest min-slack over channel L is found on an n x n grid of (g_1,g_2) in [-1,1]^2
    and refined by Nelder-Mead from the best grid points."""
    gs = np.linspace(-1, 1, n)
    G1, G2 = np.meshgrid(gs, gs, indexing='ij')
    def slack_g(g1, g2):
        return np.minimum(np.minimum(1 - np.abs(g1), 1 - np.abs(g2)), rr*np.abs(1 - g1*g2) - np.abs(g1 - g2))
    def both(g1, g2, cc):
        x = (1 - B1*g1)/(1 + B1*g1); yv = (1 - B2*g2)/(1 + B2*g2)
        x2 = cc - x*x; y2 = cc - yv*yv
        ok = (x2 > 0) & (y2 > 0)
        xr = np.sqrt(np.where(ok, x2, 1.0)); yr = np.sqrt(np.where(ok, y2, 1.0))
        h1 = (1 - xr)/(B1*(1 + xr)); h2 = (1 - yr)/(B2*(1 + yr))
        return np.where(ok, np.minimum(slack_g(g1, g2), slack_g(h1, h2)), -1.0)
    def feasible(cc):
        val = both(G1, G2, cc)
        if val.max() >= 0:
            return True
        idx = np.argsort(val.ravel())[-6:]
        for k in idx:
            v0 = [G1.ravel()[k], G2.ravel()[k]]
            res = minimize(lambda v: -float(both(np.clip(v[0], -1, 1), np.clip(v[1], -1, 1), cc)), v0,
                           method='Nelder-Mead', options={'xatol': 1e-12, 'fatol': 1e-14, 'maxiter': 600,
                                                          'initial_simplex': [v0, [v0[0] + 2/n, v0[1]], [v0[0], v0[1] + 2/n]]})
            if -res.fun >= 0:
                return True
        return False
    lo, hi = 0.0, 2.0
    assert feasible(hi)
    for _ in range(iters):
        mid = (lo + hi)/2
        if feasible(mid): hi = mid
        else: lo = mid
    return hi


def weights(poles, zeros):
    out = []
    for pp in poles:
        v = 1.0
        for zz in zeros:
            v *= (pp - zz)/(pp + zz.conjugate() if isinstance(zz, complex) else pp + zz)
        out.append(v.real if isinstance(v, complex) else v)
    return out

cases = [
    ('poles 1.5,2.25; zero 1 (sigma=+1)',  [1.5, 2.25], [1.0]),
    ('poles .47,.53; zero 1 (sigma=-1)',   [.47, .53],  [1.0]),
    ('poles 1,2; zeros .75,4 (tie)',       [1.0, 2.0],  [.75, 4.0]),
    ('poles 1,2; zeros .32,2.6 (gap, Q>0)', [1.0, 2.0],  [.32, 2.6]),
    ('poles 1,3; zeros 57s^2-115s+108',    [1.0, 3.0],  list(np.roots([57, -115, 108]))),
    ('poles 1,3; zero pair 4.95*sqrt3, psi=.3', [1.0, 3.0], [4.95*math.sqrt(3)*complex(math.cos(.3), math.sin(.3)), 4.95*math.sqrt(3)*complex(math.cos(.3), -math.sin(.3))]),
    ('poles 1,2; zeros 5,7,9 (sigma=-1)',  [1.0, 2.0],  [5.0, 7.0, 9.0]),
    ('poles 2,5; zeros 0.3,0.4,9 (sigma=-1)', [2.0, 5.0], [.3, .4, 9.0]),
]
worst = 0.0
for name, poles, zeros in cases:
    B = weights(poles, zeros)
    assert B[0]*B[1] > 0 and abs(abs(B[0]) - abs(B[1])) > 1e-9
    rr = abs(poles[0] - poles[1])/(poles[0] + poles[1])
    cst, sym2, corner, sig = formula(B[0], B[1], rr)
    cdir = direct(B[0], B[1], rr)
    worst = max(worst, abs(cst - cdir))
    line = '%-44s sigma=%+d  2X*=%.9f  A+ye^2=%.9f  c*=%.9f  direct=%.9f  rho*=%.6f' % (
        name, sig, sym2, corner, cst, cdir, min(1, 2 - cst))
    if len(zeros) == 1:   # cross-check with Theorem 4
        s_, t_ = poles[0]/zeros[0], poles[1]/zeros[0]
        if s_*t_ > 1: s_, t_ = 1/s_, 1/t_
        v = s_*t_; D = (1 - s_*s_)*(1 - t_*t_)
        th = (1 - v*math.sqrt(2 - v*v))/(1 - v*v)
        line += '  Thm4 raw=%.9f' % (D*(1 + th*th))
        assert abs((2 - cst) - D*(1 + th*th)) < 1e-8
        assert abs((2 - sym2) - 2*D/(1 + v)**2) < 1e-8
    print(line)
print('fixed cases: max |formula - direct| = %.2e' % worst)
assert worst < 2e-6, worst

rng = random.Random(13)
n, worst, ncorner, nfl = 0, 0.0, 0, 0
while n < 40:
    p1 = rng.uniform(.3, 3); p2 = p1*rng.uniform(1.15, 4)
    nz = rng.choice([1, 2, 2, 3])
    zeros = [rng.uniform(.05, 8) for _ in range(nz)]
    B = weights([p1, p2], zeros)
    if B[0]*B[1] <= 0 or abs(abs(B[0]) - abs(B[1])) < 1e-3 or min(abs(B[0]), abs(B[1])) < .02:
        continue
    rr = (p2 - p1)/(p2 + p1)
    cst, sym2, corner, sig = formula(B[0], B[1], rr)
    cdir = direct(B[0], B[1], rr)
    worst = max(worst, abs(cst - cdir))
    ncorner += corner < sym2 - 1e-9
    nfl += cst < 1
    n += 1
print('random plants: %d, corner binding in %d, complete loss feasible (c*<1) in %d, max |formula - direct| = %.2e' % (n, ncorner, nfl, worst))
assert worst < 2e-6, worst

print()
print('=== Part C: shape of F (single switch of F\'\' from - to +; strict crossing at y_e^2) ===')
bad = 0
for _ in range(2000):
    be1 = rng.uniform(.01, .9); be2 = rng.uniform(be1 + .01, .99)
    rmin = (be2 - be1)/(1 - be1*be2)
    rr = rng.uniform(rmin, 1)*0.999 + 0.001*rmin
    if rr < rmin: continue
    kk1 = be2 + be1 - rr*(1 + be1*be2); kk2 = be2 - be1 + rr*(1 - be1*be2)
    kk3 = be1 - be2 + rr*(1 - be1*be2); kk4 = be2 + be1 + rr*(1 + be1*be2)
    ys = np.linspace(J(be2), 1/J(be2), 4001)
    ups = 3*kk1*kk3*ys**2 + 4*kk2*kk3*ys - kk2*kk4
    sgn = np.sign(ups)
    switches = np.count_nonzero(np.diff(sgn[sgn != 0]))
    if switches > 1 or (switches == 1 and sgn[sgn != 0][0] > 0):
        bad += 1
    if not (kk4 - kk3*ys > 0).all() or not (kk1*ys + kk2 > 0).all():
        bad += 1
print('2000 random (beta1,beta2,r): violations of "Upsilon switches sign at most once, from - to +" and of T>0:', bad)
assert bad == 0
print('ALL CHECKS PASSED')
