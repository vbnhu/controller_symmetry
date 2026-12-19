"""Maps of the tolerated loss (symmetric, all controllers) from the numerical engine two_channel_engine.py.
  A  one zero at 1, complex pole pair x +- jy            (y = 0 row: two poles 0.1 % apart)
  B  one zero at 1, two real poles (p1, p2)
  C  two real poles fixed, two real zeros (z1, z2)
  D  two real poles fixed, complex zero pair x +- jy
  E  complex pole pair fixed, two real zeros (z1, z2)
  F  complex pole pair fixed, complex zero pair x +- jy
Map E at ngrid 201 (data/map_E_201.npz) is Fig. 5(b) of the long version and the grid of the extreme-function check
(checks/extreme_function/). Maps A, B, C serve as optional cross-checks of the closed forms (figures/fig_maps_moving_poles.py
--check, exact_two_real.py, exact_map_real_poles.py) and are shipped in data/. D and F are not used in the paper.
Output: data/map_<map>_<ngrid>.npz with X, Y, rho_s (symmetric supremum), rho_a (all controllers; for complex poles with
several zeros a lower estimate from the grid search), PR, PC; cells next to a pole-zero cancellation are NaN.
usage: python3 grid_maps.py <map> <nproc> <ngrid>     e.g.  python3 grid_maps.py E 8 201"""
import os, sys, time
import numpy as np
from multiprocessing import Pool
from two_channel_engine import rho_pair
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
PR = [1.0, 2.0]            # fixed real poles for C, D
PC = [1.0 + 0.5j]          # fixed complex pair for E, F
def point(a):
    kind, x, y = a
    try:
        if kind == 'A':
            if abs(complex(x, y) - 1) < 0.03: return (np.nan, np.nan)
            return rho_pair([complex(x, y)] if y > 1e-9 else [x * 1.0005, x * 0.9995], [1.0])
        if kind == 'B':
            if min(abs(x - 1), abs(y - 1)) < 0.02 or y - x < 1e-6: return (np.nan, np.nan)
            return rho_pair([x, y], [1.0])
        poles = PR if kind in 'CD' else PC
        if kind in 'CE':
            if y - x < 1e-6: return (np.nan, np.nan)
            zeros = [x, y]
        else:
            zeros = [complex(x, y)] if y > 1e-9 else [x * 1.0005, x * 0.9995]
        if min(abs(z - p) for z in zeros for p in poles + [np.conj(q) for q in poles]) < 0.02: return (np.nan, np.nan)
        return rho_pair(poles, zeros)
    except Exception as e:
        return (np.nan, np.nan)
GRID = dict(A=((0.03, 3.0), (0.0, 3.0)), B=((0.04, 4.0), (0.04, 4.0)), C=((0.05, 9.0), (0.05, 9.0)), D=((0.05, 5.0), (0.0, 3.0)),
            E=((0.05, 6.0), (0.05, 6.0)), F=((0.05, 5.0), (0.0, 3.0)))
if __name__ == '__main__':
    which = sys.argv[1]; nproc = int(sys.argv[2]); ng = int(sys.argv[3]); t0 = time.time()
    (x0, x1), (y0, y1) = GRID[which]
    X = np.linspace(x0, x1, ng); Y = np.linspace(y0, y1, ng)
    with Pool(nproc) as pool:
        res = pool.map(point, [(which, x, y) for y in Y for x in X], chunksize=8)
    R = np.array(res, float).reshape(len(Y), len(X), 2)
    np.savez(os.path.join(DATA, f'map_{which}_{ng}.npz'), X=X, Y=Y, rho_s=R[:, :, 0], rho_a=R[:, :, 1], PR=PR, PC=np.array(PC))
    adv = R[:, :, 1] - R[:, :, 0]; k = np.nanargmax(adv); i, j = np.unravel_index(k, adv.shape)
    tie = np.sum((R[:, :, 0] < 0.995) & (adv < 2e-4)); pos = np.sum(adv >= 2e-4)
    print(f'map {which} ng {ng}: {time.time()-t0:.0f} s; max advantage {adv[i,j]:.4f} at x={X[j]:.3f} y={Y[i]:.3f} (sym {R[i,j,0]:.4f}, all {R[i,j,1]:.4f}); points with advantage {pos}, ties with rho_sym<1 {tie}', flush=True)
