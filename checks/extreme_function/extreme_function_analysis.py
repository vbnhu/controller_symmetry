"""Analysis of the extreme-function check (long version, Section V-D, complex pair of Fig. 5(b)).

Statement checked: for the complex pair of Fig. 5(b) (poles 1 +- 0.5j, two real zeros z1 < z2), the better of rho*_sym and
the losses reached with one channel at an extreme function a = (1 -+ B_z)/(1 +- B_z) agrees with rho* from a separate
boundary search to within 1e-7 at all but 62 of the 15 405 grid points with z1 < z2 and rho*_sym < 0.9995; at 30 of them
the extreme function gives no advantage over rho*_sym; the largest shortfall is about 6.4e-4 (6.36e-4).
The paper quotes the 62 points and the largest shortfall.

Data: extreme_function_map.npz (from extreme_function_map.py) and the engine map maps/data/map_E_201.npz.
The script prints the analysis and exits with status 1 if the three numbers of the statement are not reproduced.
It also writes the 62 points to out/noncorner_points.npy (columns as in extreme_function_map.npz).

usage: python3 extreme_function_analysis.py"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
e = np.load(os.path.join(HERE, 'extreme_function_map.npz'))
d = np.load(os.path.join(HERE, '..', '..', 'maps', 'data', 'map_E_201.npz')); rs, ra = d['rho_s'], d['rho_a']
problems = []
if not (np.issubdtype(e['i'].dtype, np.integer) and np.issubdtype(e['j'].dtype, np.integer)):
    problems.append('the indices i, j are not integers')
A = np.column_stack([e[k] for k in ('i', 'j', 'z1', 'z2', 'c_sym', 'c_exact', 'c_extreme', 'extreme_sign', 'dist_L', 'dist_R')]).astype(float)
i, j = A[:, 0].astype(int), A[:, 1].astype(int); z1, z2, cs, ce, cc, which, dL, dR = A[:, 2:].T
rho_s = np.minimum(1, 2 - cs); rho_e = np.minimum(1, 2 - ce); rho_c = np.minimum(1, 2 - cc)
sh = rho_e - rho_c
# the stored search must correspond one-to-one to the current map E (same selection, same coordinates, same rho*_sym)
X, Y = d['X'], d['Y']
sel = sorted((ii, jj) for ii in range(len(Y)) for jj in range(len(X))
             if np.isfinite(rs[ii, jj]) and rs[ii, jj] < 0.9995 and Y[ii] > X[jj])
stored = sorted(zip(i.tolist(), j.tolist()))
if sel != stored: problems.append('index set differs from the selection on map E (%d vs %d points)' % (len(stored), len(sel)))
if not (np.allclose(z1, X[j], rtol=0, atol=1e-12) and np.allclose(z2, Y[i], rtol=0, atol=1e-12)): problems.append('coordinates differ from map E')
if np.abs(rho_s - rs[i, j]).max() > 1e-8: problems.append('rho*_sym differs from map E by %.1e' % np.abs(rho_s - rs[i, j]).max())
if not np.all(np.isfinite(A[:, :8])): problems.append('nonfinite values in the stored search')
if sh.min() < -1e-9: problems.append('the extreme-function value exceeds the boundary search by %.1e' % -sh.min())
# documented ordering: 1 <= c_exact <= c_extreme <= c_sym (searches restricted to c >= 1; the boundary search, column c_exact, gives the best value)
if not (np.all(ce >= 1 - 1e-12) and np.all(ce <= cc + 1e-9) and np.all(cc <= cs + 1e-12)):
    problems.append('stored values violate 1 <= c_exact <= c_extreme <= c_sym')
print('correspondence with map E:', 'ok' if not problems else '; '.join(problems))
print('map E: %d grid points (rho_sym < 0.9995, z2 > z1)' % len(A))
print('rho_sym here - stored engine map: max |.| %.1e;  boundary search - stored engine (tol 1e-4): min %.2e max %.2e' % (np.abs(rho_s - rs[i, j]).max(), (rho_e - ra[i, j]).min(), (rho_e - ra[i, j]).max()))
print('boundary search - extreme-function value (shortfall >= 0): min %.2e, max %.3e' % (sh.min(), sh.max()))
for t in (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 3e-4): print('   points with shortfall > %.0e: %d' % (t, np.sum(sh > t)))
print('   points where the extreme-function value is below the stored engine value by > 3e-4: %d' % np.sum(rho_c - ra[i, j] < -3e-4))
print('points where the optimum is the symmetric one (tie, |exact - sym| < 1e-9): %d;  extreme function optimal with advantage: %d;  capped at 1: %d' % (np.sum(np.abs(rho_e - rho_s) < 1e-9), np.sum((sh <= 1e-8) & (rho_e - rho_s > 1e-9)), np.sum(rho_e >= 1)))
k = np.argsort(-sh)[:12]
print('largest shortfalls:   z1       z2      rho_sym    extreme    exact     shortfall   stored engine   dist. of g_L, g_R from the corners')
for q in k: print('                   %.5f  %.5f  %.6f  %.6f  %.6f  %.2e   %.6f        %.3f  %.3f' % (z1[q], z2[q], rho_s[q], rho_c[q], rho_e[q], sh[q], ra[i[q], j[q]], dL[q], dR[q]))
nc = np.abs(sh) > 1e-7                       # disagreement in either direction
dmin = np.minimum(dL, dR)[nc]                   # there both channels are away from the extreme functions (checked below)
if not (np.all(np.isfinite(dmin)) and np.all(dmin > 1e-3)):
    problems.append('corner distances on the disagreement set are missing or not positive')
n_none = int(np.sum(nc & (np.abs(rho_c - rho_s) < 1e-9)))
print('points not reached by an extreme function (shortfall > 1e-7): %d;  range z1 in [%.3f, %.3f], z2 in [%.3f, %.3f];  smallest distance of either channel from a corner among them: %.3f' % (nc.sum(), z1[nc].min(), z1[nc].max(), z2[nc].min(), z2[nc].max(), np.minimum(dL[nc], dR[nc]).min()))
print('   of these, the extreme function is not even better than the symmetric optimum (rho_extreme = rho_sym) in %d' % n_none)
print('   relative size: max shortfall / (exact - rho_sym) at that point = %.2f; max over these points of shortfall/(exact - rho_sym) = %.2f' % (sh[k[0]] / (rho_e[k[0]] - rho_s[k[0]]), np.max(sh[nc] / (rho_e[nc] - rho_s[nc]))))

# the paper statement
n_pts, n_nc, smax = len(A), int(nc.sum()), float(sh.max())
print('stored evidence:', 'consistent' if not problems else '; '.join(problems))
ok = not problems and n_pts == 15405 and n_nc == 62 and n_none == 30 and round(smax, 6) == 6.36e-4
print()
print('paper statement: %d of %d points differ by more than 1e-7 (paper: 62 of 15 405); %d without advantage (paper: 30); '
      'largest shortfall %.2e (paper: about 6.4e-4)  ->  %s' % (n_nc, n_pts, n_none, smax, 'REPRODUCED' if ok else 'NOT REPRODUCED'))
if ok:                                          # the 62 points are written only for a consistent result
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    np.save(os.path.join(HERE, 'out', 'noncorner_points.npy'), A[nc])
sys.exit(0 if ok else 1)
