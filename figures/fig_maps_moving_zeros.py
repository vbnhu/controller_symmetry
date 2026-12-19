"""Fig. 5 of the long version (fig_maps2.pdf): difference rho* - rho*_sym of the two suprema for two channels, fixed
unstable poles and two real zeros z1 < z2 that move.
Colour (one scale for both panels, square-root spacing): difference rho* - rho*_sym of the two suprema.
Navy line: boundary of complete-loss tolerance over all controllers; dashed blue: over symmetric controllers.
(a) poles 1 and 2: exact. Data maps/data/map_C_exact_<ngrid>.npz from maps/exact_map_real_poles.py (Theorem 2(i),
    Theorem 5 and the closed form of rho*_sym; no fallback to the engine); grey = equal suprema below one,
    white = (FL) (symmetric value before the cap > 1), contours = level 1 of the values before the cap.
(b) poles 1 +- 0.5j: the engine map maps/data/map_E_<ngrid>.npz from maps/grid_maps.py (rho*_sym to 1e-9; rho* a LOWER
    estimate from a grid search): coloured = a difference of at least TOL = 2e-4 (0.02 percentage points) found by the
    search; grey = no such difference found (not a proof of equality); white = (FL), i.e. rho_sym == 1 exactly (the
    engine returns 1.0 only when a complete loss is tolerated); contours = boundaries of the cells with rho == 1.
Every cell above the diagonal must be classified; otherwise the script stops. Grids other than 201 are written to
out/fig_maps2_grid<ngrid>.pdf, never to the publication file.
Fig. 4 of the long version (fig_maps.pdf: one zero, poles move) is drawn from closed forms by fig_maps_moving_poles.py.

usage: python3 fig_maps_moving_zeros.py [ngrid]      (default 201)
env:   OUT_DIR  output folder (default: figures/out);  FIG_OUT  output file;
       SCALE=log  logarithmic colour scale (writes fig_maps2_log.pdf)"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, LogNorm, ListedColormap
import os
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'maps', 'data')
OUT_DIR = os.environ.get('OUT_DIR', os.path.join(HERE, 'out'))
NG = sys.argv[1] if len(sys.argv) > 1 else '201'
NAVY, ACC, BLU, MUT, TIE = '#14213D', '#D9772B', '#2F6DB3', '#4A5568', '#D3D9E3'
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 8, 'font.family': 'STIXGeneral', 'axes.linewidth': 0.6,
                     'text.color': NAVY, 'axes.labelcolor': NAVY, 'xtick.color': MUT, 'ytick.color': MUT, 'mathtext.fontset': 'stix'})
cmap = LinearSegmentedColormap.from_list('adv', ['#FBEBDD', '#F3C79F', '#E9A566', '#D9772B', '#A85A1E', '#6E3410'])
SCALE = os.environ.get('SCALE', 'sqrt')          # 'sqrt' (square-root spacing) or 'log'
SUF = '' if SCALE == 'sqrt' else '_' + SCALE
norm = PowerNorm(0.5, vmin=0, vmax=50) if SCALE == 'sqrt' else LogNorm(vmin=0.1, vmax=50)
TICKS = [0, 1, 5, 10, 20, 30, 40, 50] if SCALE == 'sqrt' else [0.1, 0.3, 1, 3, 10, 30]
TOL = 2e-4

def panel(ax, k):
    if k == 'C':                                          # exact (Theorems 2(i), 5): values before the cap
        fn = os.path.join(DATA, f'map_C_exact_{NG}.npz')
        if not os.path.exists(fn): sys.exit(f'{fn} missing: run maps/exact_map_real_poles.py {NG} first')
        e = np.load(fn); X, Y, s_raw, a_raw = e['X'], e['Y'], e['rho_s_raw'], e['rho_a_raw']
        rs, ra = np.minimum(1, s_raw), np.minimum(1, a_raw); adv = ra - rs; ok = ~np.isnan(rs)
        tie = ok & (s_raw < 1) & (adv <= 1e-9); gap = ok & (adv > 1e-9); fl = ok & (s_raw > 1)
        cs, ca, lev = s_raw, a_raw, 1.0
    else:                                                 # engine map: rho*_sym == 1.0 exactly under (FL)
        fn = os.path.join(DATA, f'map_{k}_{NG}.npz')
        if not os.path.exists(fn): sys.exit(f'{fn} missing: run maps/grid_maps.py {k} <nproc> {NG} first')
        d = np.load(fn); X, Y, rs, ra = d['X'], d['Y'], d['rho_s'], d['rho_a']
        adv = ra - rs; ok = ~np.isnan(rs)
        tie = ok & (rs < 1) & (adv < TOL); gap = ok & (adv >= TOL); fl = ok & (rs >= 1)
        cs, ca, lev = (rs >= 1).astype(float), (ra >= 1).astype(float), 0.5
    XX, YY = np.meshgrid(X, Y)
    if k in 'CE':                                         # every cell above the diagonal is classified exactly once
        up = YY - XX >= 1e-6; cls = tie.astype(int) + gap.astype(int) + fl.astype(int)
        bad = int(np.sum(up & (cls != 1)))
        if bad: sys.exit(f'map {k}: {bad} cells above the diagonal unclassified or doubly classified')
    ax.pcolormesh(X, Y, np.ma.masked_where(~tie, np.ones_like(rs)), cmap=ListedColormap([TIE]), shading='nearest', rasterized=True)
    pm = ax.pcolormesh(X, Y, np.ma.masked_where(~gap, 100 * adv), cmap=cmap, norm=norm, shading='nearest', rasterized=True)
    ax.contour(XX, YY, np.ma.masked_where(~ok, ca), levels=[lev], colors=[NAVY], linewidths=1.1)
    ax.contour(XX, YY, np.ma.masked_where(~ok, cs), levels=[lev], colors=[BLU], linewidths=1.0, linestyles=[(0, (4, 2))])
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=7, length=2); ax.set_aspect('equal')
    return pm, X, Y, rs, ra

def colourbar(fig, pm, axs):
    cb = fig.colorbar(pm, ax=axs, fraction=0.035, pad=0.02, ticks=TICKS)
    cb.set_label('difference $\\rho^*-\\rho^*_{\\rm sym}$ (percentage points)', fontsize=7); cb.ax.tick_params(labelsize=7)
    if SCALE == 'log': cb.ax.set_yticklabels(['$\\leq$0.1', '0.3', '1', '3', '10', '30'])

def legend(ax, loc):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Patch(fc=TIE, ec='none', label='equal suprema below one (in (b): no\ndifference \u2265 0.02 percentage points found)'),
         Patch(fc='white', ec=MUT, lw=0.4, label='(FL)'),
         Line2D([], [], color=BLU, lw=1.0, ls=(0, (4, 2)), label='threshold of (FL)'),
         Line2D([], [], color=NAVY, lw=1.1, label='threshold of a complete loss, all controllers')]
    ax.legend(handles=h, loc=loc, fontsize=6.3, frameon=False, handlelength=1.8, borderaxespad=0.2, labelspacing=0.3)

# ---------------------------------------------------------------- Fig. 5: poles fixed, two real zeros move
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
for ax, k, ttl in zip(axs, 'CE', ('(a) real poles at $1$ and $2$', '(b) complex poles at $1\\pm0.5j$')):
    pm, X, Y, rs, ra = panel(ax, k)
    lo, hi = X[0], X[-1]
    ax.plot([lo, hi], [lo, hi], color=MUT, lw=0.5)
    ax.set_xlim(0, hi); ax.set_ylim(0, hi)
    ax.set_xlabel('smaller real zero $z_1$'); ax.set_ylabel('larger real zero $z_2$'); ax.set_title(ttl, fontsize=8)
for q in (1, 2):
    axs[0].axvline(q, color=MUT, lw=0.4, ls=':'); axs[0].axhline(q, color=MUT, lw=0.4, ls=':')
axs[0].annotate('exactly one zero\nbetween the poles', xy=(1.5, 3.4), xytext=(6.2, 2.6), fontsize=7, ha='center', va='center', arrowprops=dict(arrowstyle='-', lw=0.5, color=MUT))
axs[0].annotate('no zero between\nthe poles, yet\nequal suprema', xy=(0.75, 4.9), xytext=(6.9, 4.7), fontsize=7, ha='center', va='center', arrowprops=dict(arrowstyle='-', lw=0.5, color=MUT))
axs[0].annotate('both zeros between', xy=(1.38, 1.68), xytext=(5.6, 0.5), fontsize=7, ha='center', va='center', arrowprops=dict(arrowstyle='-', lw=0.5, color=MUT))
legend(axs[1], 'lower right')
colourbar(fig, pm, axs)
os.makedirs(OUT_DIR, exist_ok=True)
out = os.path.join(OUT_DIR, f'fig_maps2{SUF}.pdf' if NG == '201' else f'fig_maps2_grid{NG}{SUF}.pdf')
if NG == '201' and os.environ.get('FIG_OUT'): out = os.environ['FIG_OUT']
fig.savefig(out, bbox_inches='tight', pad_inches=0.02, dpi=300)
print('wrote', out)
