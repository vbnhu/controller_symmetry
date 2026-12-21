"""Section V-D: the curvature test Gamma < 0 is not necessary for a gap. Exact rational arithmetic.
Pole p = 2 - j (and its conjugate), zeros 1.55 and 7.4: Gamma > 0.00106 and rho*_sym < 0.46856920, whereas
the pole values a_L(p) = 0.73633 + 0.14447j, a_R(p) = 1.01048 + j Im a_R(p) are images of points strictly
inside the lens (27) ('disc slack' > 0) and satisfy (9) with the loss rho := 2 - Re(a_L(p)^2 + a_R(p)^2), an exact
rational number printed as 0.46870256409863625 (the paper's 0.46870256 is this value rounded).
u* is bracketed by bisection in rationals; 'Gamma lower' and 'sym upper' are rigorous one-sided bounds.
Run: /usr/bin/python3 -B curvature_counterexample_complex_pair.py
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
from fractions import Fraction as F
def mul(u,v):
    x,y=u
    a,b=v
    return x*a-y*b,x*b+y*a
def div(u,v):
    x,y=v
    return mul(u,(x/(x*x+y*y),-y/(x*x+y*y)))
def cay(u):
    x,y=u
    return div((1-x,-y),(1+x,y))
b=mul(*[div((2-z,-1),(2+z,-1)) for z in (F('1.55'),F('7.4'))])
print('p=2-i, beta',b)
a,d=b
assert d>0
lo,hi=F(0),F(1)
for _ in range(60):
    u=(lo+hi)/2
    if u*u+4*d*u<a*a+d*d:lo=u
    else:hi=u
G=1-2*(2-lo)*(hi+2*d)/(1-hi*hi)
sy=8*hi/(1+hi)**2
x,y=F('.73633'),F('.14447')
v=F('1.01048')
w=-x*y/v
loss=2-x*x+y*y-v*v+w*w
assert x*y+v*w==0 and G>0 and sy<loss<1
for z in ((x,y),(v,w)):
    r,s=div(cay(z),b)
    slack=1-r*r-s*s-4*abs(s)
    assert slack>0
    print('w',z,'g',float(r),float(s),'disc slack',float(slack))
print('Gamma lower, sym upper, witness',float(G),float(sy),float(loss))
