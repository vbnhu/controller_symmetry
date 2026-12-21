"""Exact polynomial helpers (python Fractions; coefficient lists lowest power first)."""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
from fractions import Fraction as F
def trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0: p.pop()
    return p
def add(a, b):
    n = max(len(a), len(b)); return trim([(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)])
def sc(a, c): return trim([c * x for x in a])
def sub(a, b): return add(a, sc(b, -1))
def mul(a, b):
    r = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b): r[i + j] += x * y
    return trim(r)
def divmod_(a, b):
    a = list(a); q = [F(0)] * max(1, len(a) - len(b) + 1)
    while len(a) >= len(b) and any(a):
        c = a[-1] / b[-1]; k = len(a) - len(b); q[k] = c
        for i, y in enumerate(b): a[i + k] -= c * y
        a.pop()
    return trim(q), trim(a if a else [F(0)])
def ev(p, x):
    r = F(0)
    for c in reversed(p): r = r * x + c
    return r
def deg(p): return len(trim(p)) - 1

def routh_hurwitz(p):
    """all roots in the open left half plane  <=>  first Routh column all positive (leading coeff > 0)"""
    p = trim(p)
    if len(p) == 1:                          # a constant: no roots; nonzero and positive by the convention above
        return p[0] > 0, [p[0]]
    c = p[::-1]; n = len(c) - 1
    r0 = c[0::2]; r1 = c[1::2]
    col = [r0[0], r1[0]]
    for _ in range(n - 1):
        if r1[0] == 0: return False, col
        new = []
        for i in range(len(r0) - 1):
            b = r1[i + 1] if i + 1 < len(r1) else F(0)
            new.append((r1[0] * r0[i + 1] - r0[0] * b) / r1[0])
        r0, r1 = r1, (new if new else [F(0)])
        col.append(r1[0])
    return all(x > 0 for x in col), col

def axis_sq(p):
    """|p(jw)|^2 as a polynomial in x = w^2 (lowest first)"""
    pm = [c * (-1) ** i for i, c in enumerate(p)]           # p(-s)
    e = mul(p, pm)                                          # even in s
    assert all(e[i] == 0 for i in range(1, len(e), 2))
    return trim([e[2 * i] * (-1) ** i for i in range((len(e) + 1) // 2)])

def sturm_count_pos(q):
    """number of distinct real roots of q in (0, +inf); q(0) != 0 assumed"""
    dq = trim([i * q[i] for i in range(1, len(q))])
    chain = [q, dq]
    while deg(chain[-1]) > 0:
        _, r = divmod_(chain[-2], chain[-1])
        if all(c == 0 for c in r): break
        chain.append(sc(r, -1))
    def changes(vals):
        v = [x for x in vals if x != 0]; return sum(1 for a, b in zip(v, v[1:]) if (a > 0) != (b > 0))
    at0 = [ev(c, F(0)) for c in chain]; atinf = [c[-1] for c in chain]
    return changes(at0) - changes(atinf)
