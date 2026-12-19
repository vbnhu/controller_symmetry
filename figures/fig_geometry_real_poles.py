"""Fig. 2 of the long version and Fig. 1 of the letter: the set V of attainable squared pole values (Corollary 1)
for two real poles and one zero at 1.
(a) zero between the poles: the diagonal leaves V through a convex part of the boundary -> a tie.
(b) both poles above the zero: the boundary is concave there -> the midpoint of two boundary points lies
    on the diagonal beyond the symmetric limit (Theorem 4 of the long version: one point is the corner g = 1).
Tick marks on the diagonal: rho = 0 at (1, 1) and rho = 1 at (1/2, 1/2).

The two versions differ only in size, lettering and legend:
  long    3.5 x 1.95 in, 7.5 pt lettering, legend below the panels         -> out/fig_geometry.pdf
  letter  3.42 in wide (env FIG_WIDTH_IN), 8 pt lettering at the printed size, no legend
          (the caption names the markers)                                   -> out/fig_geometry_letter.pdf
Fonts: STIX, embedded TrueType (no Type 3).

usage: python3 fig_geometry_real_poles.py [long|letter]      (default: both)
env:   OUT_DIR  output folder (default: figures/out)
       FIG_OUT  output file (only when one version is selected)
       FIG_PNG  also write a 300-dpi PNG to this path (only when one version is selected)"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'maps'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from two_channel_engine import rho_pair
from closed_forms import rho_same_side

NAVY, ACC, BLU, MUT, TIE = '#14213D', '#D9772B', '#2F6DB3', '#4A5568', '#D3D9E3'
OUT_DIR = os.environ.get('OUT_DIR', os.path.join(HERE, 'out'))
STYLE = {
    'long': dict(fs=7.5, size=(3.5, 1.95), lab=6.5, title=7.5, ticks=dict(labelsize=6.5, length=2),
                 wspace=0.28, legend=True, name='fig_geometry.pdf', png_pad={}),
    'letter': dict(fs=8.0, lab=7.0, title=8.0, ticks=dict(labelsize=8.0, length=2, pad=2),
                   wspace=0.32, legend=False, name='fig_geometry_letter.pdf', png_pad=dict(pad_inches=0.02)),
}
psi = lambda u: ((1 - u) / (1 + u))**2


def region(p1, p2, z=1.0, n=400):
    b1, b2 = (p1 - z) / (p1 + z), (p2 - z) / (p2 + z); r = abs(p1 - p2) / (p1 + p2)
    g2 = np.linspace(-1, 1, n); up = (g2 + r) / (1 + r * g2); lo = (g2 - r) / (1 - r * g2)
    g1 = np.concatenate([up, lo[::-1]]); gg2 = np.concatenate([g2, g2[::-1]])
    return psi(b1 * g1), psi(b2 * gg2), b1, b2, r


def draw(version, out, png=None):
    st = STYLE[version]
    plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': st['fs'], 'font.family': 'STIXGeneral',
                         'mathtext.fontset': 'stix', 'axes.linewidth': 0.6, 'text.color': NAVY,
                         'axes.labelcolor': NAVY, 'xtick.color': MUT, 'ytick.color': MUT})
    if version == 'letter':
        w = float(os.environ.get('FIG_WIDTH_IN', '3.42'))   # column width 3.5 in; tight bounding box about 250 pt
        size = (w, w * 0.52)
    else:
        size = st['size']
    fig, axs = plt.subplots(1, 2, figsize=size)
    for ax, (p1, p2), ttl in zip(axs, ((0.5, 2.0), (1.5, 2.25)), ('(a) poles $0.5$, $2$', '(b) poles $1.5$, $2.25$ (detail)')):
        X1, X2, b1, b2, r = region(p1, p2)
        ax.fill(X1, X2, fc=TIE, ec=NAVY, lw=0.8, zorder=1)
        ax.plot([0, 3], [0, 3], color=MUT, lw=0.5, ls=(0, (2, 2)), zorder=2)
        rs, ra = rho_pair([p1, p2], [1.0], tol=1e-7); Xs, Xa = 1 - rs / 2, 1 - ra / 2
        ax.plot([Xs], [Xs], 'o', ms=4.5, mfc=BLU, mec='white', mew=0.6, zorder=6)
        if ra - rs > 1e-4:
            # Theorem 4: one point at the corner g = (1, 1), the other on the line x = T(y)
            c = 2 - ra; A = np.array([psi(b1), psi(b2)]); B = c - A
            ax.plot([A[0], B[0]], [A[1], B[1]], '-', color=ACC, lw=0.9, zorder=4)
            ax.plot([A[0], B[0]], [A[1], B[1]], 'o', ms=3.2, mfc=ACC, mec='white', mew=0.5, zorder=5)
            ax.plot([Xa], [Xa], 'o', ms=4.5, mfc='white', mec=ACC, mew=1.1, zorder=6)
            print(ttl, 'sym', rs, 'all', ra, 'closed form', rho_same_side(p1, p2, 1.0)[:2], 'A', A, 'B', B)
        else:
            print(ttl, 'sym', rs, 'all', ra)
        zoom = ax is axs[1]                               # (b): detail where the boundary crosses the diagonal
        d = 0.035                                         # half-length of the rho tick marks, perpendicular to the diagonal
        for x0, lab, off in ((1.0, '$\\rho=0$', (0.045, -0.02, 'left', 'top')), (0.5, '$\\rho=1$', (-0.04, 0.04, 'right', 'bottom'))):
            ax.plot([x0 - d, x0 + d], [x0 + d, x0 - d], color=MUT, lw=0.7, zorder=3)
            if zoom and x0 == 1.0:                        # (b): clear pocket below the tick, between the diagonal and the boundary
                ax.text(1.0, 0.875, lab, fontsize=st['lab'], ha='center', va='center', color=MUT, zorder=7)
            else:                                         # rho=0 below-right of the tick, rho=1 above-left; both off the diagonal
                ax.text(x0 + off[0], x0 + off[1], lab, fontsize=st['lab'], ha=off[2], va=off[3], color=MUT, zorder=7)
        lo, hi = (0.15, 1.2) if zoom else (0, 1.5)
        ax.text(*((0.87, 0.69) if zoom else (1.05, 1.32)), '$\\mathcal{V}$', fontsize=9, ha='center', va='center')
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal'); ax.set_title(ttl, fontsize=st['title'], pad=3)
        tk = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2] if zoom else [0, 0.5, 1, 1.5]
        ax.set_xlabel('$a(p_1)^2$', labelpad=1); ax.set_xticks(tk); ax.set_yticks(tk)
        for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
        ax.tick_params(**st['ticks'])
    axs[0].set_ylabel('$a(p_2)^2$', labelpad=1)
    fig.subplots_adjust(wspace=st['wspace'])
    if st['legend']:
        h = [Line2D([], [], ls='', marker='o', ms=4.5, mfc=BLU, mec='white', mew=0.6, label='symmetric limit'),
             Line2D([], [], ls='-', color=ACC, lw=0.9, marker='o', ms=3.2, mfc=ACC, mec='white', mew=0.5, label='two boundary points'),
             Line2D([], [], ls='', marker='o', ms=4.5, mfc='white', mec=ACC, mew=1.1, label='their midpoint')]
        fig.legend(handles=h, loc='lower center', ncol=3, fontsize=6.3, frameon=False, bbox_to_anchor=(0.5, -0.13),
                   columnspacing=1.0, handletextpad=0.4)
    fig.savefig(out, bbox_inches='tight', pad_inches=0.02)
    if png:
        fig.savefig(png, dpi=300, bbox_inches='tight', **st['png_pad'])
    plt.close(fig)
    print('wrote', out)


if __name__ == '__main__':
    versions = sys.argv[1:] or ['long', 'letter']
    if any(v not in STYLE for v in versions):
        sys.exit('usage: fig_geometry_real_poles.py [long|letter]')
    single = len(versions) == 1
    if not single and (os.environ.get('FIG_OUT') or os.environ.get('FIG_PNG')):
        sys.exit('FIG_OUT / FIG_PNG need one version: fig_geometry_real_poles.py long|letter')
    os.makedirs(OUT_DIR, exist_ok=True)
    for v in versions:
        out = os.environ.get('FIG_OUT') if single and os.environ.get('FIG_OUT') else os.path.join(OUT_DIR, STYLE[v]['name'])
        draw(v, out, os.environ.get('FIG_PNG') if single else None)
