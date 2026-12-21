"""Example of Section XII: exact certification of the two order-eight designs for P = (s-1)/(s^2-2s+2)
(non-symmetric pair: worst peak in [18.344230, 18.344231); symmetric controller of the same order: 25.04).
Routh arrays in rational arithmetic and Sturm root counts (SymPy) of
gamma^2 |chi(j w)|^2 - |d(j w) Y(j w)|^2  as a polynomial in x = w^2 on [0, inf)
(no root at the upper end of the bracket, at least one root at the lower end); the bound of 100 rad/s on the
closed-loop pole magnitudes is checked exactly by a Moebius substitution and a Routh array.
The last check is a comparison, not an enclosure of the symmetric infimum: the exact upper end 18.344231 of the
non-symmetric worst peak is compared with 20.66704798, the symmetric infimum of Proposition 4 as evaluated
numerically (to 8 decimals) by ../problem2_symmetric_infimum/problem2_symmetric_infimum.py.
The controller coefficients are read as decimal text from example_order8.m (same folder) and taken as exact
rationals. In the printed lines, "L out" and "R out" are the loops with a complete loss of the left and of the
right channel.
Run: /usr/bin/python3 -B verify_order8_exact.py > verify_order8_exact.log
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
import re
from fractions import Fraction as Fr
from pathlib import Path
import sympy as sp
import numpy as np
ok = True
def check(name, cond):
    global ok
    ok = ok and bool(cond)
    print(('PASS  ' if cond else 'FAIL  ') + name)

raw = Path(__file__).resolve().parent.joinpath('example_order8.m').read_text()
def coeff(name):
    vals = re.search('^' + name + r'\s*=\s*\[([^\]]+)\]', raw, re.M)[1].split()
    return [Fr(v) for v in vals]                       # exact decimal -> rational, highest power first
s, x = sp.symbols('s x')
P = lambda c: sp.Poly([sp.Rational(v.numerator, v.denominator) for v in c], s)
d = sp.Poly(s**2 - 2*s + 2, s); n = sp.Poly(s - 1, s)

def routh_hurwitz(p):
    """exact Routh array; True iff all roots lie in the open left half-plane
    (all n+1 first-column entries nonzero and of one sign)"""
    c = [Fr(int(v.p), int(v.q)) for v in p.all_coeffs()]
    nn = len(c) - 1
    r1, r2 = c[0::2], c[1::2]
    first = [r1[0]]
    for _ in range(nn):
        if not r2 or r2[0] == 0: return False
        first.append(r2[0])
        r2p = r2 + [Fr(0)]*(len(r1) - len(r2))
        new = [r1[i + 1] - r1[0]*r2p[i + 1]/r2[0] for i in range(len(r1) - 1)]
        r1, r2 = r2, new
    return len(first) == nn + 1 and (all(v > 0 for v in first) or all(v < 0 for v in first))
def inside_disk(p, R):
    """all roots in |s| < R: substitute s = R (zeta+1)/(zeta-1), then Routh"""
    z = sp.symbols('zeta')
    nn = p.degree()
    q = sp.Poly(sp.expand(sum(ck*R**k*(z + 1)**k*(z - 1)**(nn - k) for k, ck in enumerate(reversed(p.all_coeffs())))), z)
    return q.degree() == nn and routh_hurwitz(q)
def mag2(p):
    """|p(j w)|^2 as a polynomial in x = w^2"""
    e = sp.Poly(sp.expand(p.as_expr()*p.as_expr().subs(s, -s)), s)
    out = 0
    for (k,), ck in e.terms():
        assert k % 2 == 0
        out += ck*(-1)**(k//2)*x**(k//2)
    return sp.Poly(out, x)
def peak_bracket(num, chi, lo, hi):
    """certify lo <= sup_w |num/chi| < hi  (lo, hi rationals)"""
    A, B = mag2(chi), mag2(num)
    f_hi = hi**2*A - B
    up = f_hi.count_roots(0, None) == 0 and f_hi.eval(0) > 0 and f_hi.LC() > 0     # positive on [0, inf)
    f_lo = lo**2*A - B
    # sup >= lo: the lo-polynomial has a root on [0, inf) (Sturm), i.e. |S(j w)| = lo at some frequency
    low = f_lo.count_roots(0, None) >= 1
    w = np.r_[0, np.logspace(-3, 3, 200001)]
    cn = np.array([float(v) for v in num.all_coeffs()]); cc = np.array([float(v) for v in chi.all_coeffs()])
    k = int(np.argmax(np.abs(np.polyval(cn, 1j*w)/np.polyval(cc, 1j*w))))
    return up, low, w[k]

# self-test of the Routh routine
check('Routh self-test: (s+1)^3(s+2) stable; s^3+s^2+s+6, s^4+2s^2+1, (s-1)(s+2)^2, d(s) unstable',
      routh_hurwitz(sp.Poly((s + 1)**3*(s + 2), s)) and not routh_hurwitz(sp.Poly(s**3 + s**2 + s + 6, s))
      and not routh_hurwitz(sp.Poly(s**4 + 2*s**2 + 1, s)) and not routh_hurwitz(sp.Poly((s - 1)*(s + 2)**2, s)) and not routh_hurwitz(d))
check('disk self-test: roots of (s+99)(s^2+2s+50) inside |s| < 100, not inside |s| < 98',
      inside_disk(sp.Poly((s + 99)*(s**2 + 2*s + 50), s), 100) and not inside_disk(sp.Poly((s + 99)*(s**2 + 2*s + 50), s), 98))

for tag in ('ns', 's'):
    Y = P(coeff('Y_' + tag))
    XL, XR = (P(coeff('XL_ns')), P(coeff('XR_ns'))) if tag == 'ns' else (P(coeff('X_s')),)*2
    print('--- %s design (order %d)' % ('non-symmetric' if tag == 'ns' else 'symmetric', Y.degree()))
    g3 = sp.gcd(sp.gcd(XL, XR), Y)
    check('controller column [X_L; X_R]/Y jointly coprime (gcd degree %d)' % g3.degree(), g3.degree() == 0)
    check('controller denominator Y Hurwitz (exact Routh): stable controller', routh_hurwitz(Y))
    yr = np.roots([float(v) for v in Y.all_coeffs()])
    in100 = inside_disk(Y, 100)
    print('      controller poles: max modulus %.4f ; all inside |s| < 100 (exact): %s' % (np.abs(yr).max(), in100))
    dY = d*Y
    brackets = {'ns': {'nominal': ('18.332953', '18.332954'), 'L out': ('18.344230', '18.344231'), 'R out': ('18.331362', '18.331363')},
                's': {'nominal': ('25.040797', '25.040798'), 'L out': ('25.040292', '25.040293'), 'R out': ('25.040292', '25.040293')}}[tag]
    for name, X in (('nominal', XL + XR), ('L out', XR), ('R out', XL)):
        chi = dY + n*X
        check('%-8s closed loop Hurwitz (exact Routh), degree %d' % (name, chi.degree()), routh_hurwitz(chi))
        check('%-8s all closed-loop poles in |s| < 100 (exact)' % name, inside_disk(chi, 100))
        lo, hi = (sp.Rational(v) for v in brackets[name])
        up, low, wpk = peak_bracket(dY, chi, lo, hi)
        check('%-8s sensitivity peak in [%s, %s)  (Sturm: hi^2|chi|^2-|dY|^2 has no root on [0,inf), lo^2|chi|^2-|dY|^2 has one; peak near w = %.6f)'
              % (name, brackets[name][0], brackets[name][1], wpk), up and low)
gs = sp.Rational('20.66704798')
check('comparison: 18.344231 (exact upper end of the non-symmetric worst-peak enclosure above) < 20.66704798 (symmetric infimum of Proposition 4, '
      'a numerical evaluation to 8 decimals by ../problem2_symmetric_infimum/, not enclosed by this certificate)', sp.Rational('18.344231') < gs)
print('      ratio 18.344231/20.66704798 = %.6f, i.e. %.2f %% below the symmetric infimum' % (18.344231/20.66704798, 100*(1 - 18.344231/20.66704798)))
print('      lower bound for all controllers: gamma^3/(gamma-2) >= gamma*^3 = 125 gives gamma >= 10 (bound (39))')
print('ALL PASS' if ok else 'SOME FAILED')
