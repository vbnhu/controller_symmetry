"""Engineering example: the unstable chemical reactor REA1 of the COMPleib collection (Section VIII of the paper).

Model: F. Leibfritz, "COMPleib: COnstrained Matrix-optimization Problem library", entry REA1 ("The Chemical Reactor
Example", from Y. S. Hung and A. G. J. MacFarlane, "Multivariable Feedback: A Quasi-Classical Approach", Lecture
Notes in Control and Information Sciences 40, Springer, 1982); matrices A and B as listed in COMPleib.m, release 1.1
(http://www.friedemann-leibfritz.de/COMPlib_Data/Matlab_COMPlib_r1_1.zip). Variant REA2 differs in A by rounding.
Channel used here: input 1 -> output y2 = x2. The two identical channels are IMPOSED by duplicating input column b1;
the physical meaning of the inputs is not documented in the source. The example shows that a large gamma* does not
imply a large difference between the two suprema: the two unstable poles are far apart.
Run: python3 rea1.py
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
import os, sys
import numpy as np
from scipy.signal import ss2tf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import twopole_one_zero, fl_threshold, rho_sym_m, engine_check, expect

MODELS = {
    'REA1': np.array([[1.38, -0.2077, 6.715, -5.676], [-0.5814, -4.29, 0, 0.675],
                      [1.067, 4.273, -6.654, 5.893], [0.048, 4.273, 1.343, -2.104]]),
    'REA2': np.array([[1.4, -0.208, 6.715, -5.676], [-0.581, -4.29, 0, 0.675],
                      [1.067, 4.273, -6.654, 5.893], [0.048, 4.273, 1.343, -2.104]]),
}
Bm = np.array([[0, 0], [5.679, 0], [1.136, -3.146], [1.136, 0]])
c2 = np.array([[0.0, 1.0, 0.0, 0.0]])


def analyse(A):
    num, den = ss2tf(A, Bm[:, [0]], c2, np.zeros((1, 1)))
    num = np.trim_zeros(np.round(num[0], 14), 'f')
    zeros, poles = np.roots(num), np.roots(den)
    up = sorted(p.real for p in poles if p.real > 0 and abs(p.imag) < 1e-9)
    rz = [z.real for z in zeros if z.real > 0 and abs(z.imag) < 1e-9]
    assert len(up) == 2 and len(rz) == 1, (poles, zeros)
    o = twopole_one_zero(up[0], up[1], rz[0])
    o.update(poles=poles, zeros=zeros, up=up, z=rz[0], rho_sym3=rho_sym_m(o['x'], 3))
    return o


if __name__ == '__main__':
    for name, A in MODELS.items():
        o = analyse(A)
        print('%s: unstable poles %.4f, %.4f; RHP zero %.4f (above both: %s); other zeros %s' % (
            name, o['up'][0], o['up'][1], o['z'], o['z'] > max(o['up']),
            np.array2string(np.sort_complex(o['zeros'][o['zeros'].real <= 0]), precision=4)))
        print('   gamma* %.3f (thresholds 5.83 / 9.90): rho*_sym %.4f  rho* %.4f  gap %.2f points;  rho*_sym(m=3) %.4f' % (
            o['gamma'], o['rho_sym'], o['rho'], 100 * (o['rho'] - o['rho_sym']), o['rho_sym3']))
    o = analyse(MODELS['REA1']); rs, ra = engine_check(o['up'][0], o['up'][1], o['z'])
    print('REA1 numerical engine: rho*_sym %.6f rho* %.6f' % (rs, ra))
    print('\nvalues printed in the paper (Section VIII, Table III):')
    for lab, val, tgt, tol in (('poles: larger', o['up'][1], 1.991, 5e-4), ('poles: smaller', o['up'][0], 0.0635, 5e-5),
                               ('zero', o['z'], 2.156, 5e-4), ('gamma*', o['gamma'], 26.69, 0.0051),
                               ('rho*_sym [%]', 100 * o['rho_sym'], 27.9, 0.051), ('rho* [%]', 100 * o['rho'], 28.3, 0.051),
                               ('rho*_sym, m=3 [%]', 100 * o['rho_sym3'], 41.8, 0.051),
                               ('engine vs closed form, rho*_sym', rs - o['rho_sym'], 0.0, 1e-6),
                               ('engine vs closed form, rho*', ra - o['rho'], 0.0, 5e-4)):
        expect(lab, val, tgt, tol)
