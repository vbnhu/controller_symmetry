"""Engineering example: the Whipple benchmark bicycle (Section VIII of the paper, Fig. 6, file fig_bicycle.pdf).

Model: J. P. Meijaard, J. M. Papadopoulos, A. Ruina and A. L. Schwab, "Linearized dynamics equations for the balance
and steer of a bicycle: a benchmark and review", Proc. R. Soc. A 463:1955-1982, 2007 (doi:10.1098/rspa.2007.1857).
  M q'' + v C1 q' + (g K0 + v^2 K2) q = [T_phi, T_delta]^T,   q = [roll phi, steer delta]^T.
The canonical matrices are computed from the 25 benchmark parameters of Table 1 of that paper with the formulas of
its Appendix A, and checked against the matrices printed in the paper (as listed in the open-source DynamicistToolKit,
dtk.bicycle.benchmark_matrices) and against the published weave speed 4.292 m/s and capsize speed 6.024 m/s.

Third-party code: the function canonical() below is adapted from the function benchmark_par_to_canonical of the
open-source package BicycleParameters (https://github.com/moorepants/BicycleParameters, revision de4386b6),
Copyright (c) 2011-2026, BicycleParameters Authors, distributed under the BSD 2-Clause license, whose full text,
including the copyright notice, the conditions and the disclaimer, is in third_party/BicycleParameters-LICENSE.txt.

Channel used here: steer torque T_delta -> steer angle delta. Its numerator is M11 s^2 + g K0_11 (C1_11 = K2_11 = 0),
so it has the speed-independent zeros +-sqrt(-g K0_11/M11) = +-3.1347 rad/s. Two identical steer actuators
(steer-by-wire) or, dually, two identical steer-angle sensors make the two channels; one of them loses a constant
fraction of its gain.

Run:  python3 bicycle.py            (prints the table and writes fig_bicycle.pdf next to this script)
      env FIG_OUT=path python3 bicycle.py
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
import os, sys
import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import twopole_one_zero, fl_threshold, rho_sym_m, engine_check, classify, expect

# Table 1 of Meijaard et al. (2007): benchmark parameters (SI units)
PAR = dict(w=1.02, c=0.08, lam=np.pi / 10, g=9.81,
           rR=0.3, mR=2.0, IRxx=0.0603, IRyy=0.12,
           xB=0.3, zB=-0.9, mB=85.0, IBxx=9.2, IByy=11.0, IBzz=2.8, IBxz=2.4,
           xH=0.9, zH=-0.7, mH=4.0, IHxx=0.05892, IHyy=0.06, IHzz=0.00708, IHxz=-0.00756,
           rF=0.35, mF=3.0, IFxx=0.1405, IFyy=0.28)

# matrices as printed in Meijaard et al. (2007) (listed in dtk.bicycle.benchmark_matrices)
PRINTED = dict(M=[[80.81722, 2.31941332208709], [2.31941332208709, 0.29784188199686]],
               C1=[[0., 33.86641391492494], [-0.85035641456978, 1.68540397397560]],
               K0=[[-80.95, -2.59951685249872], [-2.59951685249872, -0.80329488458618]],
               K2=[[0., 76.59734589573222], [0., 2.65431523794604]])


def canonical(p):
    """Meijaard et al. (2007), Appendix A. Adapted from BicycleParameters (benchmark_par_to_canonical),
    Copyright (c) 2011-2026, BicycleParameters Authors, BSD 2-Clause license (third_party/BicycleParameters-LICENSE.txt)."""
    s, c_ = np.sin(p['lam']), np.cos(p['lam'])
    mT = p['mR'] + p['mB'] + p['mH'] + p['mF']
    xT = (p['xB'] * p['mB'] + p['xH'] * p['mH'] + p['w'] * p['mF']) / mT
    zT = (-p['rR'] * p['mR'] + p['zB'] * p['mB'] + p['zH'] * p['mH'] - p['rF'] * p['mF']) / mT
    ITxx = (p['IRxx'] + p['IBxx'] + p['IHxx'] + p['IFxx'] + p['mR'] * p['rR'] ** 2 + p['mB'] * p['zB'] ** 2
            + p['mH'] * p['zH'] ** 2 + p['mF'] * p['rF'] ** 2)
    ITxz = p['IBxz'] + p['IHxz'] - p['mB'] * p['xB'] * p['zB'] - p['mH'] * p['xH'] * p['zH'] + p['mF'] * p['w'] * p['rF']
    IRzz, IFzz = p['IRxx'], p['IFxx']
    ITzz = IRzz + p['IBzz'] + p['IHzz'] + IFzz + p['mB'] * p['xB'] ** 2 + p['mH'] * p['xH'] ** 2 + p['mF'] * p['w'] ** 2
    mA = p['mH'] + p['mF']
    xA = (p['xH'] * p['mH'] + p['w'] * p['mF']) / mA
    zA = (p['zH'] * p['mH'] - p['rF'] * p['mF']) / mA
    IAxx = p['IHxx'] + p['IFxx'] + p['mH'] * (p['zH'] - zA) ** 2 + p['mF'] * (p['rF'] + zA) ** 2
    IAxz = p['IHxz'] - p['mH'] * (p['xH'] - xA) * (p['zH'] - zA) + p['mF'] * (p['w'] - xA) * (p['rF'] + zA)
    IAzz = p['IHzz'] + IFzz + p['mH'] * (p['xH'] - xA) ** 2 + p['mF'] * (p['w'] - xA) ** 2
    uA = (xA - p['w'] - p['c']) * c_ - zA * s
    IAll = mA * uA ** 2 + IAxx * s ** 2 + 2 * IAxz * s * c_ + IAzz * c_ ** 2
    IAlx = -mA * uA * zA + IAxx * s + IAxz * c_
    IAlz = mA * uA * xA + IAxz * s + IAzz * c_
    mu = p['c'] / p['w'] * c_
    SR, SF = p['IRyy'] / p['rR'], p['IFyy'] / p['rF']
    ST, SA = SR + SF, mA * uA + mu * mT * xT
    M = np.array([[ITxx, IAlx + mu * ITxz], [IAlx + mu * ITxz, IAll + 2 * mu * IAlz + mu ** 2 * ITzz]])
    K0 = np.array([[mT * zT, -SA], [-SA, -SA * s]])
    K2 = np.array([[0.0, (ST - mT * zT) / p['w'] * c_], [0.0, (SA + SF * s) / p['w'] * c_]])
    C1 = np.array([[0.0, mu * ST + SF * c_ + ITxz / p['w'] * c_ - mu * mT * zT],
                   [-(mu * ST + SF * c_), IAlz / p['w'] * c_ + mu * (SA + ITzz / p['w'] * c_)]])
    return M, C1, K0, K2


M, C1, K0, K2 = canonical(PAR)
G = PAR['g']
for name, A in (('M', M), ('C1', C1), ('K0', K0), ('K2', K2)):
    dev = np.max(abs(A - np.array(PRINTED[name])))
    assert dev < 1e-10, (name, dev)


def poles(v):
    """Roots of det(M s^2 + v C1 s + g K0 + v^2 K2)."""
    coeff = np.zeros(5)
    # det of a 2x2 polynomial matrix: build with numpy polynomials (highest degree first)
    P = [[np.array([M[i, j], v * C1[i, j], G * K0[i, j] + v * v * K2[i, j]]) for j in range(2)] for i in range(2)]
    det = np.polysub(np.polymul(P[0][0], P[1][1]), np.polymul(P[0][1], P[1][0]))
    return np.roots(det)


Z = np.sqrt(-G * K0[0, 0] / M[0, 0])          # RHP zero of T_delta -> delta, independent of speed


def cancellation_speed():
    """Positive speed at which H12(Z, v) = 0: the zero Z then cancels an unstable pole (det H(Z) = -H12 H21)."""
    r = np.roots([K2[0, 1], C1[0, 1] * Z, M[0, 1] * Z * Z + G * K0[0, 1]])
    return min(x.real for x in r if abs(x.imag) < 1e-12 and x.real > 0)


def margins(v):
    r = poles(v)
    if np.min(np.abs(r - Z)) < 1e-9 * Z:          # the zero cancels a pole: not a coprime plant, no margins
        return None
    up = r[r.real > 1e-12]
    if len(up) != 2:
        return None
    p1, p2 = up
    if abs(p1.imag) > 1e-12:
        p1, p2 = complex(p1), complex(np.conj(p1))
    else:
        p1, p2 = float(p1.real), float(p2.real)
    out = twopole_one_zero(p1, p2, Z)
    out.update(poles=(p1, p2), rho_sym3=rho_sym_m(out['x'], 3))
    return out


def weave_speed():
    f = lambda v: max(poles(v).real[np.abs(poles(v).imag) > 1e-9]) if np.any(np.abs(poles(v).imag) > 1e-9) else 1.0
    return brentq(f, 4.0, 4.5)


def capsize_speed():
    f = lambda v: max(r.real for r in poles(v) if abs(r.imag) < 1e-9)
    return brentq(f, 5.5, 6.5)


if __name__ == '__main__':
    print('canonical matrices equal the printed ones (max deviation < 1e-10)')
    vw, vc = weave_speed(), capsize_speed()
    print('weave speed %.4f m/s (published 4.292), capsize speed %.4f m/s (published 6.024)' % (vw, vc))
    print('RHP zero of steer torque -> steer angle: %.6f rad/s (speed independent)' % Z)
    print('\n  v [m/s]   unstable poles                      gamma*    rho*_sym  rho*     rho*_sym(m=3)')
    for v in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        o = margins(v)
        if o is None:
            print('  %4.1f      (not two unstable poles)' % v); continue
        p = o['poles']; ps = ('%.4f +- %.4fj' % (p[0].real, abs(p[0].imag))) if isinstance(p[0], complex) else ('%.4f, %.4f' % p)
        print('  %4.1f      %-34s %8.3f   %6.4f   %6.4f   %6.4f   %s' % (v, ps, o['gamma'], o['rho_sym'], o['rho'],
              o['rho_sym3'], classify(o)))
    # speeds at which gamma* crosses the thresholds (complex-pair range)
    g = lambda v, thr: margins(v)['gamma'] - thr
    for thr, lab in ((fl_threshold(3), 'm=3, one fault (9.90)'), (fl_threshold(2), 'm=2, one fault (5.83)'),
                     (2 + np.sqrt(3), '2 of 3 complete loss (3.73)')):
        print('gamma* = %.4f (%s) at v = %.4f m/s' % (thr, lab, brentq(g, 1.0, 4.2, args=(thr,))))
    o = margins(2.0); rs, ra = engine_check(o['poles'][0], o['poles'][1], Z)
    print('\nat 2 m/s: closed form rho*_sym %.6f rho* %.6f (threshold before the cap %.4f); numerical engine %.6f %.6f'
          % (o['rho_sym'], o['rho'], o['hat_rho'], rs, ra))
    print('\nvalues printed in the paper (Section VIII, Table III, Fig. 6):')
    expect('weave speed [m/s]', vw, 4.292, 5e-4); expect('capsize speed [m/s]', vc, 6.024, 5e-4)
    expect('zero of steer torque -> steer angle [1/s]', Z, 3.135, 5e-4)
    o2, o15 = margins(2.0), margins(1.5)
    for lab, val, tgt in (('2 m/s: gamma*', o2['gamma'], 12.10), ('2 m/s: rho*_sym [%]', 100 * o2['rho_sym'], 56.4),
                          ('2 m/s: rho* [%]', 100 * o2['rho'], 100), ('2 m/s: rho*_sym, m=3 [%]', 100 * o2['rho_sym3'], 84.6),
                          ('1.5 m/s: gamma*', o15['gamma'], 23.83), ('1.5 m/s: rho*_sym [%]', 100 * o15['rho_sym'], 30.9),
                          ('1.5 m/s: rho* [%]', 100 * o15['rho'], 54.5), ('1.5 m/s: rho*_sym, m=3 [%]', 100 * o15['rho_sym3'], 46.4)):
        expect(lab, val, tgt, 0.051 if '%' in lab else 0.0051)
    expect('2 m/s: threshold before the cap, hat rho', o2['hat_rho'], 1.107, 5e-4)
    expect('2 m/s: hat rho_sym', o2['hat_rho_sym'], 0.564, 5e-4)
    for thr, tgt in ((fl_threshold(2), 2.629), (fl_threshold(3), 2.165), (2 + np.sqrt(3), 3.039)):
        expect('speed where gamma* = %.4f [m/s]' % thr, brentq(g, 1.0, 4.2, args=(thr,), xtol=1e-12), tgt, 5.1e-4)
    for lab, o, re_, im_ in (('2 m/s', o2, 2.68, 1.68), ('1.5 m/s', o15, 3.11, 1.31)):     # Table III poles and zero
        p = o['poles'][0]
        expect(lab + ': unstable pole, real part', p.real, re_, 5.1e-3); expect(lab + ': unstable pole, |imaginary part|', abs(p.imag), im_, 5.1e-3)
    expect('zero (Table III, two decimals)', Z, 3.13, 5.1e-3)
    expect('engine vs closed form, rho*_sym (2 m/s)', rs - o2['rho_sym'], 0.0, 1e-6)
    expect('engine vs closed form, rho* (2 m/s)', ra - o2['rho'], 0.0, 5e-4)
    vc0 = cancellation_speed()
    print('  at %.5f m/s the zero %.4f cancels an unstable pole (roll mode not controllable by the steer torque)' % (vc0, Z))
    expect('cancellation speed [m/s]', vc0, 0.025, 5e-4)
    r0 = poles(0.0); up0 = sorted(r.real for r in r0 if r.real > 0)
    print('  near zero speed: unstable poles %s, zero %.4f between them: %s' % (np.round(up0, 4), Z, up0[0] < Z < up0[1]))
    assert len(up0) == 2 and up0[0] < Z < up0[1]
    # figure
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 8, 'font.family': 'STIXGeneral',
                         'mathtext.fontset': 'stix', 'axes.linewidth': 0.6})
    NAVY, ACC, BLU, MUT = '#14213D', '#D9772B', '#2F6DB3', '#4A5568'
    vv = np.linspace(0.75, vw - 1e-3, 600); data = [margins(v) for v in vv]
    keep = [i for i, o in enumerate(data) if o is not None and isinstance(o['poles'][0], complex)]   # complex weave pair
    vv = vv[keep]; data = [data[i] for i in keep]
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    ax.plot(vv, [100 * o['rho'] for o in data], color=ACC, lw=1.2, label=r'$\rho^*$, two channels')
    ax.plot(vv, [100 * o['rho_sym'] for o in data], color=NAVY, lw=1.2, label=r'$\rho^*_{\rm sym}$, two channels')
    ax.plot(vv, [100 * o['rho_sym3'] for o in data], color=BLU, lw=1.0, ls=(0, (4, 2)), label=r'$\rho^*_{\rm sym}$, three channels')
    ax.set_xlabel('forward speed (m/s)', labelpad=1); ax.set_ylabel('supremal loss (%)', labelpad=1)
    ax.set_ylim(0, 105); ax.set_xlim(vv[0], vw)
    ax2 = ax.twinx(); ax2.semilogy(vv, [o['gamma'] for o in data], color=MUT, lw=0.8, ls=':')
    for thr in (fl_threshold(2), fl_threshold(3)):
        ax2.axhline(thr, color=MUT, lw=0.5, ls=(0, (1, 2)))
    ax2.set_ylabel(r'$\gamma^*$ (dotted)', labelpad=1, color=MUT); ax2.tick_params(colors=MUT, labelsize=7)
    for a in (ax,):
        a.tick_params(labelsize=7, length=2, pad=1.5)
    ax.legend(loc='upper right', bbox_to_anchor=(0.995, 0.87), fontsize=6.5, frameon=False, handlelength=1.8)
    for thr in (fl_threshold(2), fl_threshold(3)):
        ax2.text(vw - 0.03, thr * 1.06, r'$\gamma^*=%.2f$' % thr, ha='right', va='bottom', fontsize=5.5, color=MUT)
    out = os.environ.get('FIG_OUT', os.path.join(HERE, 'fig_bicycle.pdf'))
    fig.savefig(out, bbox_inches='tight', pad_inches=0.02); print('wrote', out)
