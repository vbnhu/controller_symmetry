# When Symmetric Plant Sets Need Asymmetric Controllers: code and data

This repository regenerates every figure and the numerical checks of the paper "When Symmetric Plant Sets Need
Asymmetric Controllers", in its long version and in its six-page letter version.

The papers consider a plant with two identical input channels, either of which, one at a time, can lose an unknown
constant fraction of its gain. The set of faulty plants is invariant under the swap of the channels, which suggests that
symmetric controllers (the same controller in both channels) suffice. They do not: for real gain uncertainty, some plants
admit an asymmetric controller that tolerates a strictly larger loss than every symmetric controller. For one simple
right-half-plane zero z and the unstable poles z e^{+-j pi/6}, the supremal tolerable loss is 50 % over symmetric
controllers and 100 % over all controllers. The papers characterize the supremal tolerable losses over all controllers
(rho\*) and over symmetric controllers (rho\*\_sym), state exactly when the two coincide for plants with one
right-half-plane zero, give both suprema in closed form for several classes of plants, and extend the results to any
number of identical channels and to simultaneous losses in several channels.

## Layout

```
run_all.py               regenerate all figures, run all checks, compare with reference PDFs, print a summary
requirements.txt         Python packages (tested versions)
maps/                    computational core
  two_channel_engine.py    numerical test for two unstable poles and any right-half-plane zeros (rho_pair): rho*_sym by
                           bisection on its exact condition, rho* as a lower estimate from a grid search
  coupled_pick.py          independent coupled Nevanlinna-Pick test (self-test of the engine only)
  closed_forms.py          closed forms for two real poles and one zero; exact 1-D test for two real poles
  exact_two_real.py        two real poles and any zeros: rho*_sym from the fixed point of T (weights in 60-digit
                           arithmetic), rho* from the exact one-dimensional characterization evaluated on a grid
                           with bisection (numerical; the setting of Theorem 5)
  exact_map_real_poles.py  map for poles 1 and 2 and two real zeros from the corner formula of Theorem 5, evaluated in
                           floating point (data of Fig. 5(a))
  grid_maps.py             engine maps on a grid (data of Fig. 5(b))
  data/                    stored 201 x 201 maps read by the figure scripts
    map_C_exact_201.npz      poles 1 and 2, two real zeros, corner formula (exact_map_real_poles.py)
    map_E_201.npz            poles 1 +- 0.5j, two real zeros, engine grid search (grid_maps.py E <nproc> 201)
    map_A_201.npz, map_B_201.npz, map_C_201.npz   engine maps for the optional cross-checks (grid_maps.py A|B|C)
figures/                 one script per figure; output in figures/out/
examples/                engineering examples (bicycle, compressor surge, REA1/REA2, interleaved converters)
checks/
  extreme_function/        boundary search behind the extreme-function statement of Section V-D
    boundary_search.py         independent boundary search (no code shared with maps/)
    extreme_function_map.py    the search on the grid of Fig. 5(b) (optional; writes extreme_function_map.npz)
    extreme_function_map.npz   stored result of the search (15 405 grid points)
    extreme_function_analysis.py   analysis of the stored result (the numbers quoted in the paper)
    extreme_function_certify.py    explicit pairs in 40-digit arithmetic at four of the points
  fault_patterns/
    k_of_m_example.py          example of the theorem on patterns of losses (any 2 of 3 channels at once)
certificates/            the ancillary files of the arXiv version: exact certificates and computer-algebra checks,
                         and high-precision evaluations of the symmetric infimum of Proposition 4 (the three kinds
                         of evidence are set apart below); certificates/README.md lists each paper statement with
                         its script and stored log
```

## Requirements and how to run

Python 3.9 or later with the packages in `requirements.txt` (the versions listed are the tested ones):

```
python3 -m pip install -r requirements.txt
python3 run_all.py
```

`run_all.py` runs every example, every figure script, the checks and the certificates, each from its own folder, and
prints a summary table; it exits with a nonzero status if any step fails. The output of each certificate is compared
with its stored log (lines reporting run times excluded). It then compares the figures in `figures/out/` with reference
PDFs: both are rendered at 150 dpi with `pdftoppm` (from poppler) and compared pixel by pixel (maximum and mean absolute
difference on the 0-255 scale). Give the reference folder with `--reference DIR` or the environment variable
`FIG_REFERENCE`; the reference files carry the names of `figures/out/`. By default, the source folders of the two
papers are used when this repository sits inside them; otherwise, or without `pdftoppm`, the comparison is skipped. Options: `--tol MEAN` (largest mean difference that passes, default 0.5),
`--no-compare`, `--verbose`.

Every script also runs on its own, e.g. `cd figures && python3 fig_maps_moving_zeros.py`. Figure scripts write to
`figures/out/` by default; the environment variable `OUT_DIR` changes the folder and `FIG_OUT` the output file (for the
scripts that draw both papers' versions, together with a version argument `long` or `letter`). The full run takes
about five minutes, most of it in two certificates (`certify_design.py design_pole1_zero2_deg18.json`, about two
minutes, and `appC_symbolic_identities.py`, under a minute).

The extreme-function check reads its stored result, `checks/extreme_function/extreme_function_map.npz`. Recomputing it,
`python3 extreme_function_map.py <nproc>` in that folder, overwrites the stored file; it takes about 0.05 s per grid
point, i.e. roughly 13 minutes on one core for the 15 405 points.

## Figures

| Paper        | Figure | Script                                  | Output                               |
|--------------|--------|-----------------------------------------|--------------------------------------|
| long version | Fig. 1 | block diagram in the LaTeX source        | -                                    |
| long version | Fig. 2 | `figures/fig_geometry_real_poles.py`    | `figures/out/fig_geometry.pdf`       |
| long version | Fig. 3 | `figures/fig_geometry_complex_pair.py`  | `figures/out/fig_geometry_complex.pdf` |
| long version | Fig. 4 | `figures/fig_maps_moving_poles.py`      | `figures/out/fig_maps.pdf`           |
| long version | Fig. 5 | `figures/fig_maps_moving_zeros.py`      | `figures/out/fig_maps2.pdf`          |
| long version | Fig. 6 | `examples/bicycle.py`                   | `figures/out/fig_bicycle.pdf` (via `run_all.py`; on its own it writes `examples/fig_bicycle.pdf` unless `FIG_OUT` is set) |
| long version | Fig. 7 | `figures/fig_sensitivity_order8.py`     | `figures/out/fig_sens.pdf`           |
| letter       | Fig. 1 | `figures/fig_geometry_real_poles.py`    | `figures/out/fig_geometry_letter.pdf` |
| letter       | Fig. 2 | `figures/fig_maps_moving_poles.py`      | `figures/out/fig_maps_letter.pdf`    |

Fig. 4 and the letter's Fig. 2 are drawn from closed forms. Fig. 5 reads the stored maps in `maps/data/`; to recompute
them, run `python3 exact_map_real_poles.py 201` and `python3 grid_maps.py E <nproc> 201` in `maps/`. The engine maps
A, B and C of `grid_maps.py` (stored as `maps/data/map_A_201.npz`, `map_B_201.npz` and `map_C_201.npz`) are used by
the optional cross-checks `figures/fig_maps_moving_poles.py --check`, `maps/exact_two_real.py` and
`maps/exact_map_real_poles.py`; the same command with `A`, `B` or `C` regenerates them. The engine maps are numerical:
rho\*\_sym follows from its exact condition by bisection, whereas rho\* is a lower estimate from a grid search.
`closed_forms.py` and `exact_map_real_poles.py` evaluate closed forms of the paper in floating point, and
`exact_two_real.py` evaluates the exact one-dimensional characterization on a grid. None of the scripts in `maps/` and
`figures/` uses exact rational or interval arithmetic; the exact certificates are in `certificates/` (not every script
there is one, see the three kinds of evidence below).

## Paper statements and the scripts behind them

Section, theorem and equation numbers refer to the long version (arXiv, v4.1).

The scripts give three kinds of evidence, which the table keeps apart:

1. **Exact certificates**: the statement is enclosed in exact rational arithmetic (Routh arrays, Sturm counts,
   Schur-Cohn tests, rational bisection brackets), in interval arithmetic, or proved by exact symbolic expansion.
2. **High-precision numerical evaluations of proved formulas**: a formula of the paper is evaluated in 40- to 60-digit
   arithmetic (mpmath). Far more digits are carried than are quoted, but the value is not enclosed.
3. **Numerical searches**: grid searches, boundary searches and local optimizations. They give lower estimates or
   numerical evidence, not proofs.

| Statement | Where in the long version | Script |
|-----------|---------------------------|--------|
| Exact certificates (kind 1): tolerated losses of the controllers of order one and two (Sec. VII-A); stability, closed-loop pole bounds and peak enclosures of the four explicit order-eight controllers of Table IV (Sec. XII; the hinfstruct row of the table is a local search without certificate), and stability and peak enclosures of the four further designs at the end of Sec. XII-A; the identities of Appendix C; the exact examples of Secs. IV, V-C, V-D and XI and of Remark 1 (Appendix A) | as listed | `certificates/low_order_controllers/`, `certificates/problem2_designs/` (`verify_order8_exact.py`, `certify_design.py`), `certificates/appC_identities/` (Part A), `certificates/exact_examples/` (see `certificates/README.md`) |
| High-precision numerical evaluations (kind 2): the symmetric infima of Proposition 4, e.g. 20.66704798 for the example of Sec. XII, from its formulas in 40-digit arithmetic; the same values in `sym_bound.py`, which also checks both sheets for the example in interval arithmetic; the 50-digit values of the example of Sec. V-C. The exact certificates of the designs compare their enclosed peaks with these evaluated infima; in `certify_design.py` the test that no symmetric controller reaches the certified level is a 60-digit Pick test, with interval arithmetic on sheet zero | Proposition 4, Sec. XII, Appendix H; Sec. V-C | `certificates/problem2_symmetric_infimum/`, `certificates/problem2_designs/sym_bound.py`, `certificates/exact_examples/curvature_counterexample_real_poles.py` |
| Numerical searches (kind 3): the corner formula of Theorem 5 against a direct optimization (Part B of `appC_symbolic_identities.py`); the engine maps (section Figures above) and the extreme-function boundary search (rows below). The searches that produced the certified controllers and designs are not part of the repository; only their results are, and these are certified | Appendix C; Secs. V-D, VII-A, XII | `certificates/appC_identities/` (Part B), `maps/`, `checks/extreme_function/` |
| Whipple benchmark bicycle: matrices from the 25 published parameters, weave speed 4.292 m/s and capsize speed 6.024 m/s reproduced; steer torque to steer angle: zero 3.135 rad/s; at 2 m/s rho\*\_sym = 56.4 % and rho\* = 100 % (threshold before the cap 1.107); thresholds 5.83 and 9.90 crossed at 2.63 and 2.17 m/s; Fig. 6 | Sec. VIII, Table III, Fig. 6 | `examples/bicycle.py` |
| Compressor surge (Greitzer model, parameters of Gravdahl's thesis): throttle gains 0.61, 0.54, 0.50; at 0.54 rho\*\_sym = 85.5 %, rho\* = 99.3 %; at 0.50 49.1 % and 52.4 % | Sec. VIII, Table III | `examples/compressor_surge.py` |
| Chemical reactor REA1 (COMPleib): gamma\* = 26.7, rho\*\_sym = 27.9 %, rho\* = 28.3 % | Sec. VIII, Table III | `examples/rea1.py` |
| Interleaved boost converter with a constant-power load: gamma\* = 1 + 8 zeta^2 = 1 + 2 W\_L/W\_C; published designs at gamma\* = 1.001 to 1.13 | Sec. VIII, eq. (32) | `examples/converter_rule.py` |
| The better of rho\*\_sym and the extreme-function losses agrees with rho\* to within 1e-7 at all but 62 of the 15 405 grid points (z1 < z2, rho\*\_sym < 0.9995); at 30 of them the extreme function gives no advantage; largest shortfall 6.36e-4 | Sec. V-D | `checks/extreme_function/extreme_function_analysis.py` (stored search; `extreme_function_map.py <nproc>` recomputes it) |
| At four of these points an explicit pair of channels, checked in 40-digit arithmetic, tolerates a loss above the extreme-function value | Sec. V-D | `checks/extreme_function/extreme_function_certify.py` |
| Example of Theorem 6 on patterns of losses: any 2 of 3 channels, phi = pi/6, c+ = (89, 32, 32)/400, c- = (9, 72, 72)/400, c\_h = 0.999; rho = 0.3818819... against the symmetric limit 0.375 | Sec. VI-B, Appendix F | `checks/fault_patterns/k_of_m_example.py` |
| Worst sensitivity peaks 18.344 (asymmetric, order 8) and 25.04 (symmetric); Fig. 7 | Sec. XII | `figures/fig_sensitivity_order8.py` |

## License

MIT, see `LICENSE`, except for the third-party code below.

### Third-party code

The function `canonical()` in `examples/bicycle.py`, which computes the matrices of the Whipple benchmark bicycle from
its 25 parameters, is adapted from the function `benchmark_par_to_canonical` of
[BicycleParameters](https://github.com/moorepants/BicycleParameters) (revision `de4386b6`), Copyright (c) 2011-2026,
BicycleParameters Authors, distributed under the BSD 2-Clause license; its full text is in
`third_party/BicycleParameters-LICENSE.txt`.

## How to cite

B. Vanek and P. Seiler, "When Symmetric Plant Sets Need Asymmetric Controllers," arXiv:TBD, 2026.

```
@misc{vanek_seiler_symmetric_2026,
  author = {Vanek, B{\'a}lint and Seiler, Peter},
  title  = {When Symmetric Plant Sets Need Asymmetric Controllers},
  year   = {2026},
  note   = {arXiv:TBD}
}
```
