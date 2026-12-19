# Ancillary files: When Symmetric Plant Sets Need Asymmetric Controllers

These files hold the coefficient vectors and the check scripts behind every statement of the paper that is
marked "certified", "exactly verified" or "(exact arithmetic)", and the computer-algebra check used in
Appendix C. Section, theorem and equation numbers are those of the arXiv version (v4.0). The same files, together with the scripts behind all figures and the engineering examples, are in the repository https://github.com/vbnhu/controller_symmetry.

## Requirements

- Python 3.9 or later with `sympy`, `mpmath`, `numpy`; `scipy` is needed only for Part B of
  `appC_identities/appC_symbolic_identities.py`.
- Tested with Python 3.9.6, SymPy 1.14.0, mpmath 1.3.0, NumPy 2.0.2, SciPy 1.13.1.
- `sec8_designs/example_order8.m` needs MATLAB with the Control System Toolbox (its last section also the
  Robust Control Toolbox). It is not needed for any certificate; the Python scripts read its coefficient
  vectors as text.

Run every script from its own folder, for example

    cd sec8_designs
    python3 -B verify_order8_exact.py

The `.log` files are the outputs of the scripts as provided here. Runtimes are for one core of a laptop.

## Claim map

| Statement in the paper | Files | Command | Runtime |
|---|---|---|---|
| Sec. VI-A, low controller order: tolerated losses 0.566 / 0.636 (order one) and 0.887 / 0.887 (order two), "certified in exact rational arithmetic" | `sec6a_low_order/controllers_order1_order2.json`, `certify_order1_order2.py`, `.log` | `python3 -B certify_order1_order2.py` | 1 s |
| Sec. VIII-A, example `P = (s-1)/(s^2-2s+2)`: non-symmetric pair of order eight with worst peak in [18.344230, 18.344231), symmetric controller of the same order at 25.04, closed-loop poles below 100 rad/s, symmetric controller pole near -186.91; "verified in exact rational arithmetic" | `sec8_designs/example_order8.m` (coefficients, 7-digit decimals), `designs_order8.json` (the same coefficients as rationals), `verify_order8_exact.py`, `.log` | `python3 -B verify_order8_exact.py` | 1 s |
| Sec. VIII-A, same plant, closed-loop pole magnitudes up to 1000 rad/s: 16.2 against 22.9 (both certified, including the pole-magnitude bound; the symmetric design exactly symmetric) | `sec8_designs/design_example_1000rad_nonsym.json`, `design_example_1000rad_sym.json`, `certify_design.py`, logs | `python3 -B certify_design.py design_example_1000rad_nonsym.json` (and `..._sym.json`) | 5 s each |
| Sec. VIII-A, last paragraph: pole 1, zero 2 (`gamma* = 3`): design 0.22 % below the symmetric infimum 6.21472, "exactly verified" | `sec8_designs/design_pole1_zero2_deg18.json`, `certify_design.py`, `rlib.py`, `sym_bound.py`, log | `python3 -B certify_design.py design_pole1_zero2_deg18.json` | 2 min |
| Sec. VIII-A, last paragraph: poles 0.5 ± j, zero 1 (`gamma* = 2.6`): design 8.7 % below 4.73266, "exactly verified" | `sec8_designs/design_poles0.5pmj_zero1.json`, same script, log | `python3 -B certify_design.py design_poles0.5pmj_zero1.json` | 15 s |
| Sec. VIII-A, last paragraph: poles 0.3 ± j and 0.2 ± j, zero 1: designs 3.1 % and 1.4 % below 2.53920 and 1.87308 | `sec8_designs/design_poles0.3pmj_zero1.json`, `design_poles0.2pmj_zero1.json`, same script, logs | as above | 15 s each |
| Proposition 7 and Sec. VIII: symmetric infima 3.00, 6.21, 11.58, 20.67, 36.19 (`gamma* = 2..6`), 20.66704798, 1.3452, 6.21472, 4.73266, 1.87308, 2.53920; the value 81.5; the bound 10 from (40) | `prop7_values/prop7_values.py`, `.log` | `python3 -B prop7_values.py` | 10 s |
| Proposition 7, sheet-zero optimum: the helper `Gamma0` of `sym_bound.py` (used by `certify_design.py`) from the modulus formula, against the ring geometry for `gamma* = 2.0001..6`, `Gamma0(2) = 3`, `Gamma0(80) = 1.16e19`; interval check of both sheets for the Sec. VIII example | `sec8_designs/sym_bound.py`, `sym_bound.log` | `python3 -B sym_bound.py` | 2 s |
| Appendix C, proof of Theorem 5: the identity for `N_9`, "verified by direct symbolic expansion ... with a computer algebra system" (item A7), and the other identities of the appendix (A1–A6); the formula (27) against a direct optimization (Part B) | `appC_identities/appC_symbolic_identities.py`, `.log` | `python3 -B appC_symbolic_identities.py` | 45 s |
| Sec. IV, discussion of Theorem 2(ii): weights -169/241, `(x*_sym)^2 = 1296/42025`, mean `c1` with `c < 0` "(exact arithmetic)"; Remark 1 (Sec. IX): the data at the poles 9 ± 40j admit `rho > 2` "(exact arithmetic)" | `exact_examples/multiplier_and_axis_pole_examples.py`, `.log` | `python3 -B multiplier_and_axis_pole_examples.py` | 1 s |
| Sec. V-B and Appendix D: poles 1, 2, zeros 8/25, 13/5: `Upsilon > 0.0068`, `rho*_sym < 0.349007868`, two channels with `rho = 0.349195` "(exact rational arithmetic)" | `exact_examples/curvature_counterexample_real_poles_exact.py` (rational bounds), `curvature_counterexample_real_poles.py` (50 digits; also `Q(e)` from (19) and the value of Theorem 5), logs | `python3 -B curvature_counterexample_real_poles_exact.py` | 1 s each |
| Sec. V-C: `p = 2 - j`, zeros 1.55, 7.4: `Gamma > 0.00106`, `rho*_sym < 0.46856920`, loss `rho = 2 - Re(a_L(p)^2 + a_R(p)^2)` ≈ 0.46870256, an exact rational number "(exact rational arithmetic)" | `exact_examples/curvature_counterexample_complex_pair.py`, `.log` | `python3 -B curvature_counterexample_complex_pair.py` | 1 s |
| Sec. VII, after Proposition 6: `epsilon = 48/125`, loss 27/250 against `rho*_sym = 40752/378125` "(exact arithmetic)"; `epsilon = 1/2`, 19/200 against 19/1210; the bound `epsilon <= 0.045` | `exact_examples/overeffectiveness_witnesses.py`, `.log` | `python3 -B overeffectiveness_witnesses.py` | 1 s |

## Notes on the data files

- `sec6a_low_order/controllers_order1_order2.json`: `k_L = nL/den`, `k_R = nR/den` with one shared monic
  denominator, coefficients highest power first. The numbers are IEEE doubles printed with 17 significant
  digits; the certificate converts each double to the rational number it represents, so the certified
  controller is exactly the one in the file. The plant is (33) with `tilde z = 2/5`.
- `sec8_designs/design_*.json`: `D`, `N1`, `N2` are the closed-loop characteristic polynomials of the nominal
  loop and of the two outage loops (highest power first), `poles` and `zeros` the plant data. `certify_design.py`
  converts the doubles to rationals, restores the interpolation conditions exactly (relative corrections of
  `1e-6` or less, printed in the log), recovers the controller `k_j = X_j/Y`, and certifies the three peaks by
  Routh arrays and Sturm counts, printing every bracket with outward rounding. For `design_example_1000rad_sym.json`,
  whose two outage polynomials are equal, the correction is common to both, so the certified controller is exactly
  symmetric. When a design file gives a bound `B` on the closed-loop pole magnitudes, the certificate also proves it
  (exact Schur-Cohn test). The script exits with status 1 if a stability or pole-magnitude check fails. The fields `single`, `sym_exact`, `hist`, `x`, `peak`, `mode`,
  `n` are records of the numerical search and are not used by the certificate, except that `sym_exact`
  is printed for comparison.
- In the logs and labels of `sec8_designs/` (written before the final terminology), "healthy" denotes the
  nominal loop and "jam", "jammed" or "out" a complete loss of one channel; Fig. 6 calls these loops "nominal",
  "left channel lost" and "right channel lost".
- The values 0.566 / 0.636 and 0.887 / 0.887 of Sec. VI-A are certified lower bounds for the controllers found,
  not optima; the numerical searches that produced the controllers and the scans mentioned in the paper as
  "numerical" are not part of these files.
