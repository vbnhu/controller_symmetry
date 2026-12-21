"""Engineering example: compressor surge (Section VIII of the paper).

Model: the Greitzer surge model in the nondimensional form of Moore and Greitzer, as used by J. T. Gravdahl,
"Modeling and Control of Surge and Rotating Stall in Compressors", Dr.ing. thesis, NTNU, 1998
(https://tomgra.folk.ntnu.no/papers/thesis.pdf), eqs. (2.6), (2.8), (2.203) and Table D.1:
  dPhi/dxi = (psi_c(Phi) - Psi)/l_c,     dPsi/dxi = (Phi - Phi_T(Psi))/(4 B^2 l_c),
  psi_c(Phi) = psi_c0 + H (1 + 1.5 (Phi/W - 1) - 0.5 (Phi/W - 1)^3),   Phi_T(Psi) = gamma_T sqrt(Psi),
  H = 0.18, W = 0.25, psi_c0 = 0.3, l_c = l_I + 1/a + l_E = 2 + 1/0.3 + 8, B = 1.8 (Sec. 2.5.1).
Input: a perturbation of the throttle (bleed) valve gain, u = delta gamma_T, made by m identical parallel valves.
Output: the plenum pressure coefficient Psi. Linearized at the equilibrium psi_c(Phi0) = Psi0, Phi0 = gamma_T sqrt(Psi0)
on the positive-slope (surge-prone) side of the characteristic, the channel has the zero s = psi_c'(Phi0)/l_c.

The thesis simulates gamma_T = 0.61 (unstable equilibrium). Smaller throttle gains move the equilibrium further up the
positive-slope branch; gamma_T = 0.50 is a CONSTRUCTED operating point, not one published in the thesis.
Time is the nondimensional time of the thesis (eq. (2.5)); the loss margins do not depend on the time scale.
Run: python3 compressor_surge.py
"""
import os, sys
import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import twopole_one_zero, fl_threshold, rho_sym_m, engine_check, classify, expect

H, W, PSI0, B = 0.18, 0.25, 0.3, 1.8
LC = 2.0 + 1.0 / 0.3 + 8.0


def psi_c(phi):
    return PSI0 + H * (1 + 1.5 * (phi / W - 1) - 0.5 * (phi / W - 1) ** 3)


def dpsi_c(phi):
    return H * (1.5 / W - 1.5 * (phi / W - 1) ** 2 / W)


def equilibrium(gT):
    """Intersection of psi_c with the throttle line Psi = (Phi/gT)^2 on the positive-slope branch 0 < Phi < 2W."""
    f = lambda phi: psi_c(phi) - (phi / gT) ** 2
    return brentq(f, 1e-6, 2 * W - 1e-9)


def linearize(gT):
    phi0 = equilibrium(gT); Psi0 = psi_c(phi0)
    A = np.array([[dpsi_c(phi0) / LC, -1 / LC],
                  [1 / (4 * B * B * LC), -gT / (2 * np.sqrt(Psi0)) / (4 * B * B * LC)]])
    b = np.array([0.0, -np.sqrt(Psi0) / (4 * B * B * LC)])
    z = dpsi_c(phi0) / LC          # zero of c (sI - A)^{-1} b with c = [0, 1]
    return phi0, Psi0, A, b, z


def margins(gT):
    phi0, Psi0, A, b, z = linearize(gT)
    ev = np.linalg.eigvals(A)
    up = ev[ev.real > 0]
    if len(up) != 2 or z <= 0:
        return dict(gT=gT, phi0=phi0, slope=dpsi_c(phi0), poles=ev, z=z, two_unstable=False)
    p1, p2 = (complex(up[0]), complex(np.conj(up[0]))) if abs(up[0].imag) > 1e-14 else (float(up[0].real), float(up[1].real))
    o = twopole_one_zero(p1, p2, z)
    o.update(gT=gT, phi0=phi0, slope=dpsi_c(phi0), poles=(p1, p2), z=z, two_unstable=True, rho_sym3=rho_sym_m(o['x'], 3),
             peak_fraction=phi0 / (2 * W))
    return o


if __name__ == '__main__':
    print('l_c = %.4f, B = %.2f; peak of the characteristic at Phi = 2W = %.2f' % (LC, B, 2 * W))
    print('\n gamma_T  Phi0     slope    poles                              zero      gamma*    rho*_sym  rho*    rho*_sym(m=3)')
    for gT in (0.61, 0.58, 0.56, 0.55, 0.54, 0.53, 0.52, 0.50):
        o = margins(gT)
        if not o['two_unstable']:
            print(' %.3f   %.4f  %.4f  %s  (not two unstable poles with an RHP zero)' % (gT, o['phi0'], o['slope'], o['poles'])); continue
        p = o['poles']; ps = ('%.5f +- %.5fj' % (p[0].real, abs(p[0].imag))) if isinstance(p[0], complex) else ('%.5f, %.5f' % p)
        print(' %.3f   %.4f  %.4f  %-34s %.5f  %8.3f   %6.4f   %6.4f  %6.4f%s' % (gT, o['phi0'], o['slope'], ps, o['z'], o['gamma'],
              o['rho_sym'], o['rho'], o['rho_sym3'], '  ' + classify(o)))
    for thr, lab in ((2 + np.sqrt(3), '2 of 3, complete loss (3.73)'), (fl_threshold(2), 'm=2 (5.83)'), (fl_threshold(3), 'm=3 (9.90)')):
        g = brentq(lambda gT: margins(gT)['gamma'] - thr, 0.50, 0.60)
        print('gamma* = %.3f (%s) at gamma_T = %.4f, Phi0 = %.3f of the peak flow' % (thr, lab, g, margins(g)['peak_fraction']))
    # pole type along the range
    gs = np.linspace(0.50, 0.61, 1101)
    cplx = [g for g in gs if margins(g)['two_unstable'] and isinstance(margins(g)['poles'][0], complex)]
    print('complex unstable pair for gamma_T in [%.4f, %.4f]' % (min(cplx), max(cplx)) if cplx else 'no complex pair in [0.50, 0.61]')
    o = margins(0.50); rs, ra = engine_check(o['poles'][0], o['poles'][1], o['z'])
    print('\nat gamma_T = 0.50: closed form rho*_sym %.6f rho* %.6f; numerical engine %.6f %.6f' % (o['rho_sym'], o['rho'], rs, ra))
    print('\nvalues printed in the paper (Section VIII, Table III):')
    a, b, c = margins(0.61), margins(0.54), margins(0.50)
    expect('gamma_T = 0.61: gamma*', a['gamma'], 1.01, 0.0051)
    if not a['fl']: raise SystemExit('MISMATCH: gamma_T = 0.61 should satisfy (FL)')
    for lab, val, tgt in (('0.54: gamma*', b['gamma'], 7.22), ('0.54: rho*_sym [%]', 100 * b['rho_sym'], 85.5),
                          ('0.54: rho* [%]', 100 * b['rho'], 99.3), ('0.54: rho*_sym, m=3 [%]', 100 * b['rho_sym3'], 100),
                          ('0.50: gamma*', c['gamma'], 14.24), ('0.50: rho*_sym [%]', 100 * c['rho_sym'], 49.1),
                          ('0.50: rho* [%]', 100 * c['rho'], 52.4), ('0.50: rho*_sym, m=3 [%]', 100 * c['rho_sym3'], 73.6),
                          ('0.54: flow, % of the peak flow', 100 * b['peak_fraction'], 87), ('0.50: flow, % of the peak flow', 100 * c['peak_fraction'], 79),
                          ('0.54: gain [points]', 100 * (b['rho'] - b['rho_sym']), 13.8), ('0.50: gain [points]', 100 * (c['rho'] - c['rho_sym']), 3.3)):
        expect(lab, val, tgt, 0.51 if 'flow' in lab else (0.051 if ('%' in lab or 'points' in lab) else 0.0051))
    if not (isinstance(b['poles'][0], complex) and not isinstance(c['poles'][0], complex)):
        raise SystemExit('MISMATCH: pole types at gamma_T = 0.54 (complex) and 0.50 (real)')
    # Table III poles and zeros (four decimals)
    expect('0.54: unstable pole, real part', b['poles'][0].real, 0.0179, 5.1e-5)
    expect('0.54: unstable pole, |imaginary part|', abs(b['poles'][0].imag), 0.0064, 5.1e-5)
    expect('0.54: zero', b['z'], 0.0377, 5.1e-5)
    expect('0.50: larger unstable pole', max(c['poles']), 0.0453, 5.1e-5)
    expect('0.50: smaller unstable pole', min(c['poles']), 0.0074, 5.1e-5)
    expect('0.50: zero', c['z'], 0.0545, 5.1e-5)
    expect('engine vs closed form, rho*_sym (0.50)', rs - c['rho_sym'], 0.0, 1e-6)
    expect('engine vs closed form, rho* (0.50)', ra - c['rho'], 0.0, 5e-4)
