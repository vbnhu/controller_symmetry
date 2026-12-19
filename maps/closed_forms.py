"""Closed form for two real simple unstable poles on the SAME side of the single right-half-plane zero,
checked against the exact engine; limit p1 -> p2 against the double-pole formula of Theorem 4;
and the exact one-dimensional test for two real poles with any zeros (same-sign weights).
rho_same_side() is also used by figures/fig_geometry_real_poles.py (Fig. 2 of the long version, Fig. 1 of the letter).
Self-test:  python3 closed_forms.py"""
import numpy as np
from two_channel_engine import rho_pair, weights

def rho_same_side(p1, p2, z):
    b = sorted(abs((p - z) / (p + z)) for p in (p1, p2)); bs, bl = b
    m2 = (1 - bl) / (1 + bl); sg = bs * (1 - bl**2) / (bl * (1 - bs**2))
    ast = (1 - bs * bl) / (1 + bs * bl); tau = ast * (1 - sg)
    A = 1 - sg**2; B = -2 * sg * tau; C = A * m2**2 - 2 * sg * tau * m2 - 2 * tau**2
    y = (-B + np.sqrt(B * B - 4 * A * C)) / (2 * A)
    return min(1.0, 2 - 2 * ast**2), min(1.0, 2 - (y * y + m2 * m2)), y, 1 / m2

def rho_double(gs):
    l = (np.sqrt(gs) - 1) / (np.sqrt(gs) + 1)
    return min(1.0, 2 - 2 * l * l * (2 + l * l + np.sqrt(2 - l**4)) / (1 + l * l)**2)

# exact 1-D test, any zeros, two real poles with same-sign weights 0 < b1 < b2 (after sorting, absolute values)
def rho_1d(poles, zeros, tol=1e-7, n=20001):
    bw = [abs(x.real) for x in weights(poles, zeros)]; r = abs(poles[0] - poles[1]) / (poles[0] + poles[1])
    b1, b2 = sorted(bw)
    A = lambda x: (1 - x) / (1 + x)
    Tlo = lambda a: A(b1 * (A(a) + r * b2) / (b2 + r * A(a)))          # a1 >= Tlo(a2): g1 <= (g2+r)/(1+r g2)
    Thi = lambda a: A(b1 * (A(a) - r * b2) / (b2 - r * A(a)))          # a1 <= Thi(a2): g1 >= (g2-r)/(1-r g2)
    m2 = (1 - b2) / (1 + b2); m1 = (1 - b1) / (1 + b1)
    def ok(c):
        x = np.linspace(m2, min(np.sqrt(c / 2), 1 / m2), n); y = np.sqrt(c - x * x)
        good = y <= 1 / m2
        lo = np.maximum(Tlo(x), m1)**2 + np.maximum(Tlo(y), m1)**2
        hi = np.minimum(Thi(x), 1 / m1)**2 + np.minimum(Thi(y), 1 / m1)**2
        return np.any(good & (lo <= c) & (c <= hi))
    if ok(1.0): return 1.0
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if ok(2 - mid): lo = mid
        else: hi = mid
    return lo

if __name__ == '__main__':
    print('one zero at 1, both poles on one side:  closed form (sym, all)   engine (sym, all)')
    worst = 0
    for p1, p2 in ((0.47, 0.53), (0.3, 0.6), (0.2, 0.7), (0.1, 0.5), (0.6, 0.9), (1.5, 2.5), (1.3, 1.6), (2.0, 3.0), (1.2, 4.0), (1.954, 1.987), (0.05, 0.3), (1.1, 1.15)):
        cs, ca, y, ymax = rho_same_side(p1, p2, 1.0); es, ea = rho_pair([p1, p2], [1.0], tol=1e-7)
        worst = max(worst, abs(cs - es), abs(ca - ea))
        print(f'  poles {p1}, {p2}: {cs:.6f} {ca:.6f}   {es:.6f} {ea:.6f}   (y = {y:.4f} <= {ymax:.4f})')
    print('  largest deviation %.1e' % worst)
    print('limit p1 -> p2 against the double-pole formula')
    for p in (0.5, 0.55, 2.0, 1.8):
        gs = ((p + 1) / (p - 1))**2
        print(f'  double pole at {p}: gamma* {gs:.3f}; closed form at 0.01 % split {rho_same_side(p*0.99995, p*1.00005, 1.0)[1]:.6f}; Theorem 4 {rho_double(gs):.6f}')
    print('two zeros, same-sign weights: 1-D test against the engine')
    for poles, zeros in (([1.0, 1.4], [1.9, 2.5]), ([1.0, 2.0], [3.0, 5.0]), ([1.0, 2.0], [1.3, 1.7]), ([1.0, 2.0], [0.3, 0.6]), ([1.0, 2.0], [0.5, 4.0]), ([1.0, 2.0], [3.0 + 2j]), ([1.0, 2.0], [0.4 + 0.3j])):
        es, ea = rho_pair(poles, zeros, tol=1e-7)
        print(f'  poles {poles} zeros {zeros}: 1-D {rho_1d(poles, zeros):.6f}   engine sym {es:.6f} all {ea:.6f}')
