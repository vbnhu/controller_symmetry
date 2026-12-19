"""Fig. 4 of the long version and Fig. 2 of the letter: maps of the gap rho* - rho*_sym against the location of two
unstable poles, one simple zero at z = 1. Drawn from closed forms; no stored grid is plotted.

Thresholds before the cap at a complete loss (S0 symmetric, R0 all controllers):
  same-side real poles, double pole, complex pair (B_p(z) > 0), long version Theorem 4:
      ph = p/z if |p1 p2| <= z^2 else z/p,  v = ph1 ph2,  D = (1 - ph1^2)(1 - ph2^2),
      tau = (1 - v^2)/(1 + v sqrt(2 - v^2)),  S0 = 2 D/(1 + v)^2,  R0 = D (1 + tau^2)
  real poles with the zero between them (B_p(z) < 0), tie:  S0 = R0 = 8u/(1 + u)^2,  u = |B_p(1)|
Then rho*_sym = min(1, S0), rho* = min(1, R0); a complete loss is tolerated by some symmetric
controller iff S0 > 1 (FL) and by some controller iff R0 > 1.

Drawing rules:
  colour  100 (min(1, R0) - min(1, S0)) where S0 < 1 and R0 > S0 (a gap), square-root colour scale
  grey    tie with S0 < 1 (zero between the poles)
  white   (FL), S0 > 1, inside the valid domain only
  solid   R0 = 1, dashed  S0 = 1, contours of the UNCAPPED fields (each region contoured separately)
  hatched (b): p1 > p2, not part of the domain; dotted lines p1 = z, p2 = z: a pole at the zero, excluded
  (a): bottom edge = double real pole (limit); dotted circle |p| = z; star at z e^{j pi/6}

Output: out/fig_maps.pdf (long version, two columns, with legend) and out/fig_maps_letter.pdf (letter, single column,
3.42 x 1.68 in). Fonts: STIX, embedded TrueType (pdf.fonttype 42, no Type 3).

usage: python3 fig_maps_moving_poles.py [long|letter]   (default: both)
       python3 fig_maps_moving_poles.py --check         compare the closed forms with the engine maps
                                                         maps/data/map_A_201.npz and map_B_201.npz (shipped;
                                                         regenerate with  python3 maps/grid_maps.py A|B <nproc> 201)
env:   OUT_DIR  output folder (default: figures/out);  FIG_OUT  output file (only when one version is selected)"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'maps', 'data')
OUT_DIR = os.environ.get('OUT_DIR', os.path.join(HERE, 'out'))
NAVY, BLU, MUT, TIE, HATCH = '#14213D', '#2F6DB3', '#4A5568', '#D3D9E3', '#B8C0CC'
cmap = LinearSegmentedColormap.from_list('adv', ['#FBEBDD', '#F3C79F', '#E9A566', '#D9772B', '#A85A1E', '#6E3410'])
norm = PowerNorm(0.5, vmin=0, vmax=50)


# ---------------------------------------------------------------- closed forms (z = 1)
def raw(v, D):
    """S0, R0 of Theorem 4 of the long version from v in (0, 1] and D."""
    tau = (1 - v * v) / (1 + v * np.sqrt(2 - v * v))
    return 2 * D / (1 + v) ** 2, D * (1 + tau * tau)


def pair(x, y):
    """Complex pair p = x + jy (y = 0: double real pole). Returns S0, R0."""
    p = x + 1j * y
    ph = np.where(np.abs(p) <= 1, p, 1 / np.where(p == 0, 1, p))
    return raw(np.abs(ph) ** 2, np.abs(1 - ph * ph) ** 2)


def real(p1, p2):
    """Two real poles. Returns S0, R0 and the mask of the zero lying between the poles (tie)."""
    between = (p1 - 1) * (p2 - 1) < 0
    inv = p1 * p2 > 1
    h1, h2 = np.where(inv, 1 / p1, p1), np.where(inv, 1 / p2, p2)
    S0, R0 = raw(h1 * h2, (1 - h1 * h1) * (1 - h2 * h2))
    u = np.abs((1 - p1) * (1 - p2) / ((1 + p1) * (1 + p2)))
    T = 8 * u / (1 + u) ** 2
    return np.where(between, T, S0), np.where(between, T, R0), between


# ---------------------------------------------------------------- drawing
def draw(ax, X, Y, S0, R0, tie, valid, regions, lw):
    """Fills and threshold contours. regions: masks contoured separately (the fields have kinks or change
    formula between them)."""
    gap = 100 * (np.minimum(1, R0) - np.minimum(1, S0))
    ext = [X[0], X[-1], Y[0], Y[-1]]
    kw = dict(origin='lower', extent=ext, interpolation='nearest', aspect='equal', rasterized=True)
    ax.imshow(np.ma.masked_where(~(valid & tie & (S0 < 1)), np.ones_like(S0)), cmap=ListedColormap([TIE]), **kw)
    pm = ax.imshow(np.ma.masked_where(~(valid & ~tie & (S0 < 1)), gap), cmap=cmap, norm=norm, **kw)
    XX, YY = np.meshgrid(X, Y)
    for reg in regions:
        m = ~(valid & reg)
        ax.contour(XX, YY, np.ma.masked_where(m, R0), levels=[1.0], colors=[NAVY], linewidths=lw)
        ax.contour(XX, YY, np.ma.masked_where(m, S0), levels=[1.0], colors=[BLU], linewidths=lw - 0.1,
                   linestyles=[(0, (4, 2))])
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    return pm


def panel_a(ax, lim, n, lw, ms):
    X = np.linspace(0, lim, n)
    Y = np.linspace(0, lim, n)
    XX, YY = np.meshgrid(X, Y)
    S0, R0 = pair(XX, YY)
    valid = XX > 0
    inside = XX ** 2 + YY ** 2 <= 1
    pm = draw(ax, X, Y, S0, R0, np.zeros_like(valid), valid, [inside, ~inside], lw)
    t = np.linspace(0, np.pi / 2, 200)
    ax.plot(np.cos(t), np.sin(t), color=MUT, lw=0.6, ls=':')
    ax.plot([1], [0], marker='o', ms=ms, mfc='white', mec=NAVY, mew=0.9, zorder=6, clip_on=False)
    ax.plot([np.cos(np.pi / 6)], [np.sin(np.pi / 6)], marker='*', ms=1.6 * ms, mfc='white', mec=NAVY, mew=0.7,
            zorder=7)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    return pm


def panel_b(ax, lim, n, lw, ms):
    X = np.linspace(0, lim, n)
    Y = np.linspace(0, lim, n)
    XX, YY = np.meshgrid(X, Y)
    with np.errstate(divide='ignore', invalid='ignore'):
        S0, R0, between = real(np.where(XX > 0, XX, np.nan), np.where(YY > 0, YY, np.nan))
    valid = (XX > 0) & (YY > XX)
    below, above = (XX < 1) & (YY < 1), (XX > 1) & (YY > 1)
    pm = draw(ax, X, Y, S0, R0, between, valid, [below, above, between], lw)
    # p1 > p2 is not part of the domain: hatched, so that it cannot be read as (FL)
    ax.add_patch(Polygon([[0, 0], [lim, 0], [lim, lim]], closed=True, fc='none', ec=HATCH, hatch='////', lw=0,
                         zorder=1))
    ax.plot([0, lim], [0, lim], color=MUT, lw=0.5, zorder=3)
    # a pole at the zero is excluded (pole-zero cancellation)
    ax.plot([1, 1], [1, lim], color=MUT, lw=0.5, ls=':', zorder=3)
    ax.plot([0, 1], [1, 1], color=MUT, lw=0.5, ls=':', zorder=3)
    ax.plot([1], [1], marker='o', ms=ms, mfc='white', mec=NAVY, mew=0.9, zorder=6)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    return pm


def rc(fs):
    plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': fs, 'font.family': 'STIXGeneral',
                         'mathtext.fontset': 'stix', 'axes.linewidth': 0.6, 'text.color': NAVY,
                         'axes.labelcolor': NAVY, 'xtick.color': MUT, 'ytick.color': MUT, 'hatch.linewidth': 0.35})


def letter_figure(out, n=801):
    FS = 7.5
    rc(FS)
    fig = plt.figure(figsize=(3.42, 1.68))
    ax1 = fig.add_axes([0.075, 0.17, 0.37, 0.70])
    ax2 = fig.add_axes([0.525, 0.17, 0.37, 0.70])
    cax = fig.add_axes([0.915, 0.17, 0.018, 0.70])
    pm = panel_a(ax1, 2.5, n, 1.0, 4)
    ax1.set_xticks([0, 1, 2]); ax1.set_yticks([0, 1, 2])
    ax1.set_xlabel(r'$\mathrm{Re}\,p$', labelpad=1); ax1.set_ylabel(r'$\mathrm{Im}\,p$', labelpad=1)
    ax1.set_title(r'(a) complex pair $p,\bar p$', fontsize=FS, pad=3)
    panel_b(ax2, 4.0, n, 1.0, 4)
    ax2.set_xticks([0, 1, 2, 3, 4]); ax2.set_yticks([0, 1, 2, 3, 4])
    ax2.set_xlabel(r'$p_1$', labelpad=1); ax2.set_ylabel(r'$p_2$', labelpad=1)
    ax2.set_title(r'(b) real poles $p_1<p_2$', fontsize=FS, pad=3)
    ax2.text(0.6, 2.5, 'zero between the poles', fontsize=FS - 1, ha='center', va='center', rotation=90)   # one vertical line inside the strip p1 < 1 < p2, clear of the curves
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=FS - 0.5, length=2, pad=1.5)
    cb = fig.colorbar(pm, cax=cax, ticks=[0, 5, 10, 20, 30, 50])
    cb.ax.tick_params(labelsize=FS - 0.5, length=2, pad=1.5)
    cb.outline.set_linewidth(0.5)
    fig.savefig(out, bbox_inches='tight', pad_inches=0.01, dpi=300)
    plt.close(fig)
    print('wrote', out)


def paper_figure(out, n=1201):
    FS = 8
    rc(FS)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
    pm = panel_a(axs[0], 3.0, n, 1.1, 5)
    axs[0].set_xlabel('real part of the pole pair'); axs[0].set_ylabel('imaginary part of the pole pair')
    axs[0].set_title(r'(a) complex pair $p,\bar p$ (bottom edge: double real pole)', fontsize=FS)
    axs[0].text(1.0, 0.07, 'zero', fontsize=6.5, ha='center', va='bottom')
    h = [Patch(fc=TIE, ec='none', label=r'tie, $\rho^*_{\rm sym}<1$'),
         Patch(fc='white', ec=MUT, lw=0.4, label='(FL): complete loss, symmetric'),
         Patch(fc='white', ec=HATCH, lw=0, hatch='////', label=r'not in the domain ($p_1>p_2$)'),
         Line2D([], [], color=BLU, lw=1.0, ls=(0, (4, 2)), label='threshold of (FL)'),
         Line2D([], [], color=NAVY, lw=1.1, label='threshold of a complete loss,\nall controllers'),
         Line2D([], [], color=MUT, lw=0.6, ls=':', label=r'$|p|=z$; in (b): a pole at $z$')]
    axs[0].legend(handles=h, loc='upper right', fontsize=6.3, frameon=False, handlelength=1.8, borderaxespad=0.2,
                  labelspacing=0.3)
    panel_b(axs[1], 4.0, n, 1.1, 5)
    axs[1].set_xlabel('smaller real pole $p_1$'); axs[1].set_ylabel('larger real pole $p_2$')
    axs[1].set_title('(b) two real poles $p_1<p_2$', fontsize=FS)
    axs[1].text(0.5, 2.3, 'zero\nbetween\nthe poles', fontsize=7, ha='center', va='center')
    box = dict(fc='white', ec='none', pad=1.5)
    axs[1].annotate('both poles\nabove the zero', xy=(1.75, 2.1), xytext=(3.1, 1.6), fontsize=7, ha='center',
                    va='center', bbox=box, arrowprops=dict(arrowstyle='-', lw=0.5, color=MUT))
    axs[1].annotate('both poles\nbelow the zero', xy=(0.45, 0.62), xytext=(2.4, 0.5), fontsize=7, ha='center',
                    va='center', bbox=box, arrowprops=dict(arrowstyle='-', lw=0.5, color=MUT))
    for ax in axs:
        ax.tick_params(labelsize=7, length=2)
    cb = fig.colorbar(pm, ax=axs, fraction=0.035, pad=0.02, ticks=[0, 1, 5, 10, 20, 30, 40, 50])
    cb.set_label(r'difference $\rho^*-\rho^*_{\rm sym}$ of the two suprema' + '\n(percentage points)', fontsize=7)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(out, bbox_inches='tight', pad_inches=0.02, dpi=300)
    plt.close(fig)
    print('wrote', out)


def check():
    """Closed forms against the grids of the exact engine (maps/grid_maps.py, maps/two_channel_engine.py)."""
    for k in 'AB':
        fn = os.path.join(DATA, f'map_{k}_201.npz')
        if not os.path.exists(fn):
            sys.exit(f'{fn} not found: regenerate with  python3 maps/grid_maps.py {k} <nproc> 201')
        d = np.load(fn)
        XX, YY = np.meshgrid(d['X'], d['Y'])
        rs, ra = d['rho_s'], d['rho_a']
        ok = np.isfinite(rs) & np.isfinite(ra)
        if k == 'A':
            S0, R0 = pair(XX, YY)
            tie = np.zeros_like(ok)
        else:
            S0, R0, tie = real(XX, YY)
        es = np.abs(rs - np.minimum(1, S0))[ok]
        ea = np.abs(ra - np.minimum(1, R0))[ok]
        eg = np.abs((ra - rs) - (np.minimum(1, R0) - np.minimum(1, S0)))[ok]
        print(f'map {k}: {ok.sum()} stored points; max |rho_sym - min(1,S0)| = {es.max():.3e}, '
              f'max |rho* - min(1,R0)| = {ea.max():.3e}, max gap difference = {eg.max():.3e} '
              f'({100 * eg.max():.4f} points)')
        # cells whose class differs between tolerance rules on the engine grid and the exact rules
        tol_white = ok & ~((rs < 0.9995) & (ra - rs < 2e-4)) & (ra - rs < 2e-4)
        tol_grey = ok & (rs < 0.9995) & (ra - rs < 2e-4)
        print(f'   tolerance rules: white but not (FL) (S0 <= 1): {(tol_white & (S0 <= 1)).sum()};  '
              f'grey but a gap (not a tie, S0 < 1): {(tol_grey & ~tie & (S0 < 1) & (R0 > S0)).sum()};  '
              f'solid-curve test (rho* >= 0.9995) with R0 <= 1: {(ok & (ra >= 0.9995) & (R0 <= 1)).sum()};  '
              f'dashed-curve test with S0 <= 1: {(ok & (rs >= 0.9995) & (S0 <= 1)).sum()}')


if __name__ == '__main__':
    if '--check' in sys.argv:
        check()
        sys.exit(0)
    versions = sys.argv[1:] or ['long', 'letter']
    if any(v not in ('long', 'letter') for v in versions):
        sys.exit('usage: fig_maps_moving_poles.py [long|letter] | --check')
    single = len(versions) == 1
    if not single and os.environ.get('FIG_OUT'):
        sys.exit('FIG_OUT needs one version: fig_maps_moving_poles.py long|letter')
    os.makedirs(OUT_DIR, exist_ok=True)
    name = dict(long='fig_maps.pdf', letter='fig_maps_letter.pdf')
    for v in ('letter', 'long'):                     # drawing order as in the published build
        if v in versions:
            out = os.environ.get('FIG_OUT') if single and os.environ.get('FIG_OUT') else os.path.join(OUT_DIR, name[v])
            (letter_figure if v == 'letter' else paper_figure)(out)
