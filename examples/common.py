"""Closed forms shared by the engineering examples (Section XI of the paper).

For a plant with exactly two unstable poles p1, p2 (two real poles, a real double pole, or a complex-conjugate pair)
and exactly one simple zero z in the open right half-plane:

  gamma*  = 1/|B_p(z)|,  B_p(s) = prod_i (s - p_i)/(s + conj(p_i))          optimal sensitivity level
  x*_sym  = (gamma* - 1)/(gamma* + 1)                                        threshold (eq:ux)
  rho*_sym(m) = min{1, m (1 - x*_sym^2)}                                     symmetric supremum, m channels (Cor. 1(b))
  Theorem 4 (m = 2, B_p(z) > 0):  v = hp1 hp2, D = (1 - hp1^2)(1 - hp2^2),
     hp_i = p_i/z if |p1 p2| <= z^2 else z/p_i,  theta = (1 - v^2)/(1 + v sqrt(2 - v^2)),
     rho*_sym = min{1, 2D/(1+v)^2},  rho* = min{1, D (1 + theta^2)}
  If B_p(z) < 0 (two real poles with z between them), the plant is a tie (Cor. 2(c)).

One fault at a time with m channels (Cor. 2, Sec. IX): unless the plant is a tie by Cor. 2(c), it is a tie iff (FL) holds,
i.e. gamma* < (sqrt(m) + sqrt(m-1))^2; at equality some asymmetric controller, but no symmetric one, tolerates a
complete loss (an advantage at a complete loss, both suprema 1); above it rho* > rho*_sym (a gap).
Any k of m channels at once (Sec. X): equal sharing tolerates the complete loss of k channels iff
x*_sym^2 < (m - k)/m; whether an asymmetric controller does better for a given plant is not decided by this test.
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
import numpy as np


def blaschke_at(poles, z):
    """B_p(z) for the unstable poles (each complex pole listed together with its conjugate)."""
    b = 1.0 + 0j
    for p in poles:
        b *= (z - p) / (z + np.conj(p))
    return b


def twopole_one_zero(p1, p2, z):
    """Return a dict with B_p(z), gamma*, x*_sym, the Theorem 4 thresholds before the cap and the suprema (m = 2)."""
    B = blaschke_at([p1, p2], z)
    assert abs(B.imag) < 1e-12 * max(1.0, abs(B)), B
    B = B.real
    gamma = 1.0 / abs(B)
    x = (gamma - 1.0) / (gamma + 1.0)
    out = dict(B=B, gamma=gamma, x=x, rho_sym=min(1.0, 2 * (1 - x * x)),
               straddle=B < 0,                   # two real poles with the zero between them: tie (Cor. 2(c))
               fl=2 * (1 - x * x) > 1)           # (FL): some symmetric controller tolerates a complete loss: tie
    out['tie'] = out['straddle'] or out['fl']
    if out['straddle']:
        out.update(rho=out['rho_sym'], hat_rho_sym=None, hat_rho=None, gap=False, endpoint=False)
        return out
    if abs(p1 * p2) <= z * z:
        h1, h2 = p1 / z, p2 / z
    else:
        h1, h2 = z / p1, z / p2
    v = (h1 * h2).real
    D = ((1 - h1 * h1) * (1 - h2 * h2)).real
    theta = (1 - v * v) / (1 + v * np.sqrt(2 - v * v))
    hat_sym, hat = 2 * D / (1 + v) ** 2, D * (1 + theta ** 2)
    assert abs(min(1.0, hat_sym) - out['rho_sym']) < 1e-9, (hat_sym, out['rho_sym'])   # Thm 4 vs Cor. 1(b)
    out.update(v=v, D=D, theta=theta, hat_rho_sym=hat_sym, hat_rho=hat, rho=min(1.0, hat))
    # Cor. 2 / Thm 4: not straddling and not (FL) -> a gap if hat_rho_sym < 1 (rho*_sym < 1 < or = rho*, strictly larger),
    # and an advantage at a complete loss if hat_rho_sym = 1 exactly (both suprema 1)
    out['gap'] = (not out['tie']) and hat_sym < 1
    out['endpoint'] = (not out['tie']) and hat_sym >= 1
    if out['endpoint'] and not (out['rho_sym'] == 1.0 and out['rho'] == 1.0):
        raise SystemExit('inconsistent classification: endpoint advantage requires both suprema equal to one')
    return out


def classify(o):
    return ('tie (zero between the poles)' if o['straddle'] else 'tie (FL)' if o['fl'] else
            'gap' if o['gap'] else 'advantage at a complete loss')


def expect(label, value, target, tol):
    """Assert a value printed in the paper; raises AssertionError (exit status 1) on a mismatch."""
    ok = abs(value - target) <= tol
    print('  check %-55s %12.6f  paper %-10s %s' % (label, value, target, 'ok' if ok else 'MISMATCH'))
    if not ok:                                   # an explicit exit, independent of assertions (python -O)
        raise SystemExit('MISMATCH: %s = %r, paper %r' % (label, value, target))


def fl_threshold(m):
    """gamma* below which some symmetric controller tolerates a complete loss of one of m channels."""
    return (np.sqrt(m) + np.sqrt(m - 1)) ** 2


def rho_sym_m(x, m):
    return min(1.0, m * (1 - x * x))


def k_of_m_complete_loss_ok(x, m, k):
    """True iff equal sharing tolerates the complete loss of any k of m channels (symmetric limit > 1)."""
    return x * x < (m - k) / m


def engine_check(p1, p2, z, tol=1e-7):
    """Cross-check with the numerical two-channel engine (maps/two_channel_engine.py)."""
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'maps'))
    from two_channel_engine import rho_pair
    poles = [p1] if abs(np.imag(p1)) > 0 else sorted([p1.real if np.iscomplexobj(p1) else p1,
                                                       p2.real if np.iscomplexobj(p2) else p2])
    if abs(np.imag(p1)) > 0 and np.imag(p1) < 0:
        poles = [np.conj(p1)]
    return rho_pair(poles, [z], tol=tol)
