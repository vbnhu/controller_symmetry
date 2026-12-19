"""Section VII (after Proposition 6): poles 0.6, 1.6 and a zero at 1, loss and over-effectiveness.
Exact rational arithmetic with rigorous square-root enclosures. One channel has g = 0.9999999 (or g = 1, the
extreme function) in (10), and (35) forces the pole values of the other channel; these satisfy the strict Pick
condition ('Pick slack' > 0) at (epsilon, rho) = (48/125, 27/250) and (1/2, 19/200), whereas
rho*_sym(epsilon) = 40752/378125 and 19/1210. The first line prints the bound epsilon <= 0.045 of Proposition 6.
Run: /usr/bin/python3 -B overeffectiveness_witnesses.py
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
from fractions import Fraction as F
from math import isqrt
p,q=F(3,5),F(8,5)
b=lambda p:(p-1)/(p+1)
u=-b(p)*b(q)
X=((1-u)/(1+u))**2
print('largest epsilon covered by Proposition 6 (3 eps <= mu^2 rho*_sym(eps)):',float((2-2*X)*p*p/(3+p*p*X)))
for eps,rho in [(F(48,125),F(27,250)),(F(1,2),F(19,200))]:
    print('eps, rho, sym',eps,rho,2-(2+eps)*X)
    assert 2-(2+eps)*X<rho
    for g in (1,F(9999999,10000000)):
        vals=[]
        for s in (p,q):
            a=(1-b(s)*g)/(1+b(s)*g)
            t=1-(1-a*a)/(rho+eps*a*a)
            x=(1-rho*t)/(1+eps*t)
            assert x>0
            N=10**18
            k=isqrt(int(x*N*N))
            vals.append([F(N-h,N+h)/b(s) for h in (k,k+1)])
        margin=min((q-p)/(q+p)*(1-i*j)-abs(i-j) for i in vals[0] for j in vals[1])
        print('gL, gR, Pick slack',g,[float(a[0]) for a in vals],float(margin))
        assert margin>0 and max(abs(i) for row in vals for i in row)<1
