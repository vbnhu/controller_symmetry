"""Fig. 7 of the long version (Section XII, Problem 2): sensitivity magnitudes of the nominal loop and of the two
complete-loss loops, for the asymmetric order-8 design and the symmetric design of the same order (same bound,
100 rad/s, on the closed-loop pole magnitudes).

Data: plant P = (s-1)/(s^2-2s+2); controller coefficients from certificates/problem2_designs/designs_order8.json
(keys nonsym / sym with Y, XL, XR as exact rationals; k_j = X_j / Y; descending powers of s).
Loops: nominal S0 = 1/(1+P(kL+kR)); left channel lost S_L = 1/(1+P kR); right channel lost S_R = 1/(1+P kL).
Checks: worst peaks 18.344 (asymmetric) and 25.04 (symmetric) as stated in the text; the symmetric infimum
gamma_sym = 20.66704798 (Proposition 4) is drawn as the dashed line.

usage: python3 fig_sensitivity_order8.py
env:   OUT_DIR  output folder (default: figures/out);  FIG_OUT  output file;  FIG_PNG  also write a 300-dpi PNG
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
NAVY, ACC, BLU, MUT = '#14213D', '#D9772B', '#2F6DB3', '#4A5568'
FS = 8.0
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': FS, 'font.family': 'STIXGeneral',
                     'mathtext.fontset': 'stix', 'axes.linewidth': 0.6, 'text.color': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': MUT, 'ytick.color': MUT})
nP, dP = np.array([1.0, -1.0]), np.array([1.0, -2.0, 2.0])
GSYM = 20.66704798
OUT_DIR = os.environ.get('OUT_DIR', os.path.join(HERE, 'out'))
DESIGNS = os.path.join(HERE, '..', 'certificates', 'problem2_designs', 'designs_order8.json')
d = json.load(open(DESIGNS))
w = np.logspace(-2, 3, 40001); s = 1j * w

def loops(c):
    from fractions import Fraction
    Y, XL, XR = (np.array([float(Fraction(x)) for x in c[k]]) for k in ('Y', 'XL', 'XR'))   # exact rationals stored as strings
    Pn, Pd, y, xl, xr = (np.polyval(v, s) for v in (nP, dP, Y, XL, XR))
    # S = 1/(1+P k) = Pd*Y / (Pd*Y + Pn*X)
    S0 = Pd * y / (Pd * y + Pn * (xl + xr))
    SL = Pd * y / (Pd * y + Pn * xr)      # left channel lost: only k_R acts
    SR = Pd * y / (Pd * y + Pn * xl)      # right channel lost: only k_L acts
    return [np.abs(S0), np.abs(SL), np.abs(SR)]

res = {k: loops(d[k]) for k in ('nonsym', 'sym')}
worst = {k: max(v.max() for v in res[k]) for k in res}
print('worst peaks: asymmetric %.4f, symmetric %.4f' % (worst['nonsym'], worst['sym']))
assert abs(worst['nonsym'] - 18.344) < 0.01 and abs(worst['sym'] - 25.04) < 0.01, worst

fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.9), sharey=True)
for ax, k, ttl in zip(axs, ('nonsym', 'sym'),
                      ('(a) asymmetric pair\nworst peak %.2f' % worst['nonsym'],
                       '(b) symmetric, same order and pole bound\nworst peak %.2f' % worst['sym'])):
    for v, col, ls, lab in zip(res[k], (NAVY, ACC, BLU), ('-', '-', (0, (3, 1.5))),
                               ('nominal', 'left channel lost', 'right channel lost')):
        ax.loglog(w, v, color=col, lw=0.9, ls=ls, label=lab)
    ax.axhline(GSYM, color=MUT, lw=0.7, ls=(0, (4, 2)))
    ax.set_title(ttl, fontsize=FS - 0.5, pad=3)
    ax.set_xlabel('frequency (rad/s)', labelpad=1)
    ax.set_xlim(1e-2, 1e3); ax.set_ylim(0.5, 60); ax.set_xticks([1e-2, 1e0, 1e2])
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=FS - 1, length=2, pad=1.5)
axs[0].set_ylabel('sensitivity magnitude', labelpad=1)
axs[0].text(1.3e-2, GSYM * 1.12, 'symmetric infimum %.2f' % GSYM, fontsize=FS - 1.5, color=MUT, va='bottom', ha='left')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, fontsize=FS - 1, frameon=False, handlelength=1.8, columnspacing=1.2, bbox_to_anchor=(0.5, -0.17))
fig.subplots_adjust(wspace=0.12)
os.makedirs(OUT_DIR, exist_ok=True)
out = os.environ.get('FIG_OUT', os.path.join(OUT_DIR, 'fig_sens.pdf'))
fig.savefig(out, bbox_inches='tight', pad_inches=0.02)
if os.environ.get('FIG_PNG'):
    fig.savefig(os.environ['FIG_PNG'], dpi=300, bbox_inches='tight', pad_inches=0.02)
print('wrote', out)
