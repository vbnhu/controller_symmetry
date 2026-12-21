"""Fig. 3 of the long version: the set V of attainable squared pole values for a complex pair p, conj(p).
V = {a(p)^2 : a in A}; the value at conj(p) is the conjugate, so one point in the complex plane describes one channel.
Loss rho is tolerated iff v_L + v_R = 2 - rho for two points of V (Corollary 1): the imaginary parts cancel and the
midpoint lies on the real axis at 1 - rho/2. The symmetric limit is the point where the real axis leaves V.
(a) poles 1 +- 0.5j, zeros 0.8 and 2.5: no advantage (a point of the complex-pair map, Fig. 5(b)).
(b) poles 0.9 e^{+-j pi/6}, zero 1: symmetric controllers stop at 51.65 % loss; the channel values 0.746 - 0.679j and
    0.454 + 0.679j have midpoint 0.6, i.e., an 80 % loss (Theorem 4: rho* = 87.3 %). V is not symmetric about the
    real axis here; it is only for |p| = z.
Fonts: STIX, embedded TrueType (no Type 3).

usage: python3 fig_geometry_complex_pair.py
env:   OUT_DIR  output folder (default: figures/out);  FIG_OUT  output file;  FIG_PNG  also write a 300-dpi PNG
"""
import sys as _sys
if _sys.flags.optimize:   # the checks below are assertions; python -O would remove them
    _sys.exit('run without python -O and without PYTHONOPTIMIZE: the checks of this script are assertions')
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.environ.get('OUT_DIR', os.path.join(HERE, 'out'))
NAVY, ACC, BLU, MUT, TIE = '#14213D', '#D9772B', '#2F6DB3', '#4A5568', '#D3D9E3'
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 7.5, 'font.family': 'STIXGeneral', 'axes.linewidth': 0.6, 'text.color': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': MUT, 'ytick.color': MUT, 'mathtext.fontset': 'stix'})
psi = lambda u: ((1 - u) / (1 + u))**2

def setup(p, zeros):
    beta = np.prod([(p - z) / (p + np.conj(z)) for z in zeros])
    cphi = p.real / abs(p)
    return beta, cphi

def in_lens(g, cphi, strict=True):
    s = 1 - abs(g)**2 - cphi * abs(1 - g * g)
    return s > 1e-12 if strict else s >= -1e-12

def to_g(v, beta):
    a = np.sqrt(v.astype(complex))                # principal root, Re a >= 0
    return (1 - a) / ((1 + a) * beta)

def boundary(beta, cphi, n=800):
    phi = np.arccos(cphi); cot, csc = 1 / np.tan(phi), 1 / np.sin(phi)
    th = np.linspace(-np.pi / 2 - phi, -np.pi / 2 + phi, n)
    lower = 1j * cot + csc * np.exp(1j * th)       # lower arc of the lens, from -1 to +1
    g = np.concatenate([lower, np.conj(lower[::-1])])
    slack = 1 - abs(g)**2 - cphi * abs(1 - g * g)
    assert np.max(np.abs(slack)) < 1e-9, np.max(np.abs(slack))   # the drawn curve is the lens boundary
    return psi(beta * g)

def xstar_sq(beta, cphi):
    lo, hi = 0.0, 1.0                              # x: common value a(p); feasible iff g = u/beta in the lens
    for _ in range(100):
        x = 0.5 * (lo + hi); u = (1 - x) / (1 + x)
        if in_lens(np.array([u / beta]), cphi)[0]: hi = x
        else: lo = x
    return hi**2

def best_midpoint(beta, cphi, n=500):
    """smallest real c with v and 2c - v both in V (grid over the lens); rho* = 2 - 2c before the cap."""
    t = np.linspace(-1, 1, n); G = (t[:, None] + 1j * t[None, :]).ravel()
    G = G[in_lens(G, cphi)]; V = psi(beta * G)
    lo, hi = 0.0, xstar_sq(beta, cphi)
    for _ in range(40):
        c = 0.5 * (lo + hi)
        if in_lens(to_g(2 * c - V, beta), cphi).any(): hi = c
        else: lo = c
    return hi

fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.55), gridspec_kw={'width_ratios': [1.25, 1]})
cases = [(1 + 0.5j, [0.8, 2.5], '(a) poles $1\\pm0.5\\mathrm{j}$, zeros $0.8$, $2.5$', None),
         (0.9 * np.exp(1j * np.pi / 6), [1.0], '(b) poles $0.9e^{\\pm\\mathrm{j}\\pi/6}$, zero $1$', 0.746 - 0.679j)]
for ax, (p, zeros, ttl, vL) in zip(axs, cases):
    beta, cphi = setup(p, zeros)
    B = boundary(beta, cphi)
    ax.fill(B.real, B.imag, fc=TIE, ec=NAVY, lw=0.8, zorder=1)
    ax.axhline(0, color=MUT, lw=0.5, ls=(0, (2, 2)), zorder=2)
    Xs = xstar_sq(beta, cphi); cmin = best_midpoint(beta, cphi)
    print(ttl, ' beta =', np.round(beta, 5), ' x*^2 =', round(Xs, 5), ' rho*_sym =', round(min(1, 2 - 2 * Xs), 5),
          ' best midpoint =', round(cmin, 5), ' rho* (grid, uncapped) =', round(2 - 2 * cmin, 5))
    ax.plot([Xs], [0], 'o', ms=4.5, mfc=BLU, mec='white', mew=0.6, zorder=6)
    if vL is not None:
        vR = 2 * 0.6 - vL
        ok = in_lens(to_g(np.array([vL, vR]), beta), cphi)
        assert ok.all()
        print('   points', vL, vR, 'in V:', ok, '  shares t_j(p) at rho = 0.8:', (1 - vL) / 0.8, (1 - vR) / 0.8)
        ax.plot([vL.real, vR.real], [vL.imag, vR.imag], '-', color=ACC, lw=0.9, zorder=4)
        ax.plot([vL.real, vR.real], [vL.imag, vR.imag], 'o', ms=3.2, mfc=ACC, mec='white', mew=0.5, zorder=5)
        ax.plot([0.6], [0], 'o', ms=4.5, mfc='white', mec=ACC, mew=1.1, zorder=6)
        ax.text(vL.real + 0.06, vL.imag, '$a_L(p)^2$', fontsize=6.5, va='center'); ax.text(vR.real - 0.06, vR.imag, '$a_R(p)^2$', fontsize=6.5, va='center', ha='right')
    xr = np.array([B.real.min(), B.real.max()]); yr = np.array([B.imag.min(), B.imag.max()])
    pad = 0.08 * max(np.ptp(xr), np.ptp(yr))
    ax.set_xlim(min(0, xr[0]) - pad, xr[1] + pad); ax.set_ylim(yr[0] - pad, yr[1] + pad); ax.set_aspect('equal')
    ax.set_title(ttl, fontsize=7.0, pad=3)
    ax.set_xlabel('$\\mathrm{Re}\\,a(p)^2$', labelpad=1)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=6.5, length=2)
    ax.text(*((0.75 * xr[1], 0.7 * yr[1]) if vL is None else (1.15, -0.35)), '$\\mathcal{V}$', fontsize=9, ha='center')
axs[0].set_ylabel('$\\mathrm{Im}\\,a(p)^2$', labelpad=1)
fig.subplots_adjust(wspace=0.22)
os.makedirs(OUT_DIR, exist_ok=True)
out = os.environ.get('FIG_OUT', os.path.join(OUT_DIR, 'fig_geometry_complex.pdf'))
fig.savefig(out, bbox_inches='tight', pad_inches=0.02)
if os.environ.get('FIG_PNG'):
    fig.savefig(os.environ['FIG_PNG'], dpi=300, bbox_inches='tight')
print('wrote', out)
