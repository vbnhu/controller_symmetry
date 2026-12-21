"""Section V-C, same example as curvature_counterexample_real_poles.py (poles 1, 2; zeros 8/25, 13/5), in exact
rational arithmetic with rigorous square-root enclosures: x*_sym is bracketed by bisection in rationals,
Upsilon(x*_sym) > 0.0068 (so H''(X*) > 0 and Q(e) > 0), rho*_sym < 0.349007868 < 0.349195, and the two channels
with the squared pole values (0.6847205, 0.3937273) and (0.9660845, 1.2570777) at the poles (2, 1) satisfy the
strict Pick conditions ('minimum strict slacks' > 0) and (9) with rho = 0.349195.
Run: /usr/bin/python3 -B curvature_counterexample_real_poles_exact.py
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
from fractions import Fraction as F
from math import isqrt
def interval(x):
    n=10**18
    k=isqrt(int(x*n*n))
    return F(k,n),F(k+1,n)
a,b=sorted(abs((p-F(8,25))*(p-F(13,5))/(p+F(8,25))/(p+F(13,5))) for p in (1,2))
r=F(1,3)
k=a+b-r*(1+a*b)
l=b-a+r*(1-a*b)
m=a-b+r*(1-a*b)
n=a+b+r*(1+a*b)
print('weights (sign reversed)',a,b,'kappas',k,l,m,n)
f=lambda y:k*y+l-y*(n-m*y)
U=lambda y:3*k*m*y*y+4*l*m*y-l*n
lo,hi=F(9,10),F(92,100)
assert f(lo)>0>f(hi) and f(1)<0 and m>0
for _ in range(60):
    y=(lo+hi)/2
    if f(y)>0:lo=y
    else:hi=y
assert k<0 and min(U(lo),U(hi))>0
print('x',float(lo),float(hi),'Upsilon lower',float(min(U(lo),U(hi))))
rho=F('0.349195')
assert 2-2*lo**2<rho
print('sym upper',float(2-2*lo**2), 'witness',rho)
def g(t,w):
    d,e=interval(t)
    return (1-e)/(1+e)/w,(1-d)/(1+d)/w
x,y=F('0.6847205'),F('0.3937273')
for X,Y in [(x,y),(2-rho-x,2-rho-y)]:
    s,t=g(X,a),g(Y,b)
    slack=min(1-abs(i) for i in s+t)
    pick=min(r*(1-i*j)-abs(i-j) for i in s for j in t)
    print('squared values',X,Y,'minimum strict slacks',float(slack),float(pick))
    assert min(slack,pick)>0
