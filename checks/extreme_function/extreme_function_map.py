"""Extreme-function check on the complex-pair map of Fig. 5(b) of the long version (poles 1 +- 0.5j, two real zeros
z1 < z2, 201 x 201 grid): a numerical estimate of the two-channel optimum (own boundary search, boundary_search.py) against the
extreme-function candidates (one channel with g = +1 or -1, i.e. a = (1 -+ B_z)/(1 +- B_z)).
Grid points: those of maps/data/map_E_201.npz with z1 < z2 and rho*_sym < 0.9995 (15 405 points).

Output: extreme_function_map.npz in this folder (overwrites the stored result), one entry per grid point:
  i, j          row and column of the point in map E
  z1, z2        the two zeros
  c_sym         2 - rho*_sym before the cap (symmetric optimum)
  c_exact       2 - rho* from the boundary search (restricted to c >= 1)
  c_extreme     better of the symmetric optimum and the extreme-function candidates (restricted to c >= 1)
  extreme_sign  +1 or -1: sign of g of the best extreme-function candidate; 0: none better than the symmetric optimum
  dist_L/_R     distance of g(p) of each channel of the computed optimal pair from the corners +-1 (NaN if no gap)
The stored result is analysed by extreme_function_analysis.py. Rerunning this map is optional.

usage: python3 extreme_function_map.py <nproc>"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from multiprocessing import Pool
from boundary_search import weights, exact_c, corner_c, boundary_samples, slackK, sym_c
MAP_E = os.path.join(HERE, '..', '..', 'maps', 'data', 'map_E_201.npz')
OUT = os.path.join(HERE, 'extreme_function_map.npz')
P = 1.0 + 0.5j
def work(a):
    i, j, z1, z2 = a
    beta = weights([P], [z1, z2])[0]
    ce, cs = exact_c(P, beta, n=3000, tol=1e-11, clo=1.0)
    cc, which = corner_c(P, beta, clo=1.0)
    # where is the optimal pair?  (distance of g(p) of each channel from the corners +-1)
    dL = dR = np.nan
    if ce > 1.0 and ce < cs - 1e-12:
        xi, tau, eps = boundary_samples(P, beta, 3000)
        c = ce + 1e-9; xr = np.sqrt(c - xi * xi + 0j); s = np.where(xr.real > 0, slackK(xr, P, beta), -1.0); k = int(np.argmax(s))
        wL = (1 - xi[k]) / ((1 + xi[k]) * beta); wR = (1 - xr[k]) / ((1 + xr[k]) * beta)
        dL = min(abs(wL - 1), abs(wL + 1)); dR = min(abs(wR - 1), abs(wR + 1))
    return (i, j, z1, z2, cs, ce, cc, which, dL, dR)
if __name__ == '__main__':
    nproc = int(sys.argv[1]); d = np.load(MAP_E); X, Y, rs, ra = d['X'], d['Y'], d['rho_s'], d['rho_a']
    jobs = [(i, j, float(xv), float(yv)) for i, yv in enumerate(Y) for j, xv in enumerate(X) if not (np.isnan(rs[i, j]) or rs[i, j] >= 0.9995 or yv <= xv)]
    print('grid points selected (rho_sym < 0.9995, z2 > z1):', len(jobs), flush=True); t0 = time.time()
    with Pool(nproc) as pool: res = pool.map(work, jobs, chunksize=16)
    col = lambda k, t: np.array([r[k] for r in res], dtype=t)
    np.savez_compressed(OUT, i=col(0, np.int64), j=col(1, np.int64), z1=col(2, float), z2=col(3, float),
                        c_sym=col(4, float), c_exact=col(5, float), c_extreme=col(6, float), extreme_sign=col(7, np.int64),
                        dist_L=col(8, float), dist_R=col(9, float))
    print('wrote %s in %.0f s' % (OUT, time.time() - t0))
