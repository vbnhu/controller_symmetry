"""Exact arithmetic for two examples of Section IV with the unstable poles 9 +- 40j and the zeros 41/2, 82.
(1) Discussion of Theorem 2(ii): both weights equal -169/241 and (x*_sym)^2 = 1296/42025, yet two points of
    V have the mean c 1 with c < 0, so no multiplier exists (the two channels have g(p) = 3j/4 and
    g(p) = -3j/4, which lie strictly inside the lens (29): 'lens slack' > 0).
(2) Remark 1 (Section IX): the same pole data admit a level rho = 2(1-c) > 2, which a plant pole at s = 0 forbids.
The last two lines illustrate gamma* = 0 for P = (s+1)/(s-1) (Section II) and the closed perturbation set
(Section III).
Run: /usr/bin/python3 -B multiplier_and_axis_pole_examples.py
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
from fractions import Fraction as F
# p=9+40i, |p|=41. The real zeros have product |p|^2.
z,w=F(41,2),F(82)
assert z*w==9**2+40**2
b=(18-z-w)/(18+z+w)
k=F(3,4)
slack=1-k*k-2*F(9,40)*k
s=(b*k)**2
c=(1-6*s+s*s)/(1+s)**2
X=((1-abs(b))/(1+abs(b)))**2
print('beta, lens slack, mean of squared a, symmetric X, rho uncapped',b,slack,c,X,2*(1-c))
assert slack>0 and c<0<X<F(1,2)
# At s=0 an additional plant pole forces 2-rho=sum a_j(0)^2>0.
# Biproper minimum phase plant S=d/P makes gamma* tend to zero.
# kL=kR=2 gives a strictly stable pole for every aggregate gain G in [2,4].
print('P=(s+1)/(s-1), kL=kR=2: pole -(G-1)/(G+1), endpoint values',-F(1,3),-F(3,5))
print('closed disk counterexample P=1, k=(1,-1): fault denominator at L loss 1 =',1+0-1)
