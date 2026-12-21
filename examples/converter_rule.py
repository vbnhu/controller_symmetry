"""Engineering example: the design rule for an m-phase interleaved boost converter feeding a constant-power load
(Section VIII of the paper, eq. (32)).

Lossless averaged model, voltage-mode duty control, m identical phases of inductance L each (parallel inductance
L_b = L/m), output capacitance C, output voltage V, duty ratio D = 1 - V_in/V, load power P. From duty perturbations to
output voltage the plant has the unstable poles, roots of L_b C s^2 - (P L_b/V^2) s + (1-D)^2, and the zero
z = (1-D)^2 V^2/(P L_b) = p1 p2/(p1 + p2). Then (|zeta| = (P/V^2) sqrt(L_b/C) / (2 (1-D)))
     gamma* = 1/|B_p(z)| = 1 + 8 zeta^2 = 1 + 2 W_L/W_C,   W_L = L_b I_in^2/2 (all phases),  W_C = C V^2/2,
for real and complex poles alike. For one phase at a time, unequal duty sharing does better than equal sharing (a gap, or
an advantage at a complete loss at equality) iff gamma* >= (sqrt(m) + sqrt(m-1))^2, i.e. W_L/W_C >= 1 + sqrt(2) (m = 2)
or >= 2 + sqrt(6) (m = 3); a gap rho* > rho*_sym needs the strict inequality. Equal sharing tolerates the complete loss
of any 2 of 3 phases iff W_L/W_C < (1 + sqrt(3))/2.

Published parameter sets (simulation values as printed in the sources), at the nominal load and at the load steps:
  Wang, Dong, He, Song, Energies 17(21):5377, 2024 (doi:10.3390/en17215377), Table 1: 3 phases, 200 V -> 400 V,
      L = 1.5 mH per phase, C = 470 uF, nominal P = 10 kW, step to 20 kW.
  Al-Shammaa et al., Symmetry 17(10):1585, 2025 (doi:10.3390/sym17101585): 2 phases, 90 V -> 200 V, L = 1.125 mH,
      C = 670 uF, nominal P = 1 kW, steps between 0.5 and 2.5 kW.
The load multiplier printed for each source is relative to its nominal load.
Run: python3 converter_rule.py
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import blaschke_at, fl_threshold, expect

SETS = [('Wang et al. 2024', 3, 200.0, 400.0, 1.5e-3, 470e-6, 10e3, (10e3, 20e3)),
        ('Al-Shammaa et al. 2025', 2, 90.0, 200.0, 1.125e-3, 670e-6, 1e3, (0.5e3, 1e3, 2.5e3))]


def plant(m, Vin, V, L, C, P):
    D = 1 - Vin / V; Lb = L / m
    poles = np.roots([Lb * C, -P * Lb / V ** 2, (1 - D) ** 2])
    z = (1 - D) ** 2 * V ** 2 / (P * Lb)
    zeta = (P / V ** 2) * np.sqrt(Lb / C) / (2 * (1 - D))
    WL, WC = 0.5 * Lb * (P / Vin) ** 2, 0.5 * C * V ** 2
    gamma = 1 / abs(blaschke_at(list(poles), z))
    return dict(D=D, poles=poles, z=z, zeta=zeta, ratio=WL / WC, gamma=gamma)


if __name__ == '__main__':
    print('thresholds on W_L/W_C: one fault of 2: %.4f; one fault of 3: %.4f; complete loss of 2 of 3: %.4f'
          % (1 + np.sqrt(2), 2 + np.sqrt(6), (1 + np.sqrt(3)) / 2))
    for thr, lab in ((fl_threshold(2), 'm=2'), (fl_threshold(3), 'm=3'), (2 + np.sqrt(3), '2 of 3')):
        print('   gamma* threshold %s: %.4f = 1 + 2 * %.4f' % (lab, thr, (thr - 1) / 2))
    print('\n source                    m   P [kW]  poles [1/s]               zero [1/s]  |zeta|   W_L/W_C   gamma*  (1+8zeta^2, 1+2W_L/W_C)')
    lo, hi = [], []
    for name, m, Vin, V, L, C, Pnom, Ps in SETS:
        for P in Ps:
            o = plant(m, Vin, V, L, C, P)
            p = o['poles'][0]
            assert abs(o['gamma'] - (1 + 8 * o['zeta'] ** 2)) < 1e-9 and abs(o['gamma'] - (1 + 2 * o['ratio'])) < 1e-9
            print(' %-24s  %d  %6.1f   %8.1f +- %-8.1fj   %9.1f   %.4f   %.5f   %.4f' % (name, m, P / 1e3, p.real, abs(p.imag),
                  o['z'], o['zeta'], o['ratio'], o['gamma']))
            lo.append(o); hi.append(o)
        # load power at which the one-fault threshold of the published phase count would be reached (same hardware)
        o = plant(m, Vin, V, L, C, Pnom); thr = fl_threshold(m)
        print('     one-fault threshold for %d phases (gamma* = %.2f) would need P = %.1f kW (%.0f x the nominal %.1f kW)'
              % (m, thr, Pnom * np.sqrt((thr - 1) / 8) / o['zeta'] / 1e3, np.sqrt((thr - 1) / 8) / o['zeta'], Pnom / 1e3))
    rmin, rmax = min(o['ratio'] for o in lo), max(o['ratio'] for o in hi)
    gmin, gmax = min(o['gamma'] for o in lo), max(o['gamma'] for o in hi)
    print('\nrange over all listed operating points: W_L/W_C %.5f .. %.5f, gamma* %.4f .. %.4f' % (rmin, rmax, gmin, gmax))
    print('\nvalues printed in the paper (Section VIII):')
    expect('W_L/W_C, smallest (x 1e4)', 1e4 * rmin, 6.5, 0.051); expect('W_L/W_C, largest', rmax, 0.066, 5e-4)
    expect('gamma*, smallest', gmin, 1.001, 5.1e-4); expect('gamma*, largest', gmax, 1.13, 5.1e-3)
    for (name, m, Vin, V, L, C, Pnom, Ps), tgt in zip(SETS, (16, 31)):
        o = plant(m, Vin, V, L, C, Pnom)
        expect('load multiplier, %s' % name, np.sqrt((fl_threshold(m) - 1) / 8) / o['zeta'], tgt, 0.51)
    expect('threshold W_L/W_C, m = 2', (fl_threshold(2) - 1) / 2, 2.41, 5.1e-3)
    expect('threshold W_L/W_C, m = 3', (fl_threshold(3) - 1) / 2, 4.45, 5.1e-3)
    expect('2 of 3 phases: W_L/W_C limit', (1 + np.sqrt(3)) / 2, 1.37, 5.1e-3)
