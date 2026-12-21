#!/usr/bin/env python3
"""Regenerate every figure and run the numerical checks of the papers; print a summary table.

Runs, each from its own folder and with the Python interpreter that runs this script:
  examples/*.py                    engineering examples (scripts with a main block; fig_bicycle.pdf goes to figures/out/)
  figures/fig_*.py                 all figures of both papers, written to figures/out/
  checks/extreme_function/         extreme_function_analysis.py (stored boundary search) and
                                   extreme_function_certify.py (40-digit pairs)
  checks/fault_patterns/           k_of_m_example.py
  certificates/                    the certificate scripts listed in CERTIFICATES below; the output of each is compared
                                   with its stored log, ignoring lines that report run times
Then compares the figures in figures/out/ with reference PDFs: both are rendered at 150 dpi with pdftoppm and the
pixels are compared (absolute difference on the 0-255 scale; a figure passes if the rasters have the same size and the
mean difference is at most --tol).

usage: python3 run_all.py [--reference DIR] [--tol MEAN] [--no-compare] [--verbose]
  --reference DIR   folder with reference PDFs named as in figures/out/ (fig_geometry.pdf, fig_geometry_letter.pdf, ...);
                    also taken from the environment variable FIG_REFERENCE. A missing reference PDF, or a missing
                    pdftoppm, then counts as a failure. Default: the source folders of the two papers next to this
                    repository, if present; otherwise the comparison is skipped.
  --tol MEAN        largest mean pixel difference that counts as a match (default 0.5; 0 demands identical rasters)
Exit status: 0 if every step passes (skipped steps do not count as failures), 1 otherwise.
Requires numpy for the comparison and pdftoppm (poppler) on the PATH; without pdftoppm the comparison is skipped."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_FINAL = os.path.join(ROOT, 'figures', 'out')
OUT = None                     # a fresh temporary folder for this run (set in main); expected files are copied to OUT_FINAL
# example scripts that must be present and pass (each asserts the values printed in the paper)
EXAMPLES = ['bicycle.py', 'compressor_surge.py', 'converter_rule.py', 'rea1.py']

# certificate scripts under certificates/: (script, arguments, stored log), paths relative to certificates/
CERTIFICATES = [
    ('low_order_controllers/certify_order1_order2.py', [], 'low_order_controllers/certify_order1_order2.log'),
    ('problem2_designs/verify_order8_exact.py', [], 'problem2_designs/verify_order8_exact.log'),
    ('problem2_symmetric_infimum/problem2_symmetric_infimum.py', [], 'problem2_symmetric_infimum/problem2_symmetric_infimum.log'),
    ('problem2_designs/sym_bound.py', [], 'problem2_designs/sym_bound.log'),
    ('appC_identities/appC_symbolic_identities.py', [], 'appC_identities/appC_symbolic_identities.log'),
    ('exact_examples/multiplier_and_axis_pole_examples.py', [], 'exact_examples/multiplier_and_axis_pole_examples.log'),
    ('exact_examples/overeffectiveness_witnesses.py', [], 'exact_examples/overeffectiveness_witnesses.log'),
    ('exact_examples/curvature_counterexample_complex_pair.py', [], 'exact_examples/curvature_counterexample_complex_pair.log'),
    ('exact_examples/curvature_counterexample_real_poles.py', [], 'exact_examples/curvature_counterexample_real_poles.log'),
    ('exact_examples/curvature_counterexample_real_poles_exact.py', [], 'exact_examples/curvature_counterexample_real_poles_exact.log'),
] + [('problem2_designs/certify_design.py', [j + '.json'], 'problem2_designs/certify_' + j + '.log')
     for j in ('design_example_1000rad_nonsym', 'design_example_1000rad_sym', 'design_poles0.5pmj_zero1',
               'design_poles0.3pmj_zero1', 'design_poles0.2pmj_zero1', 'design_pole1_zero2_deg18')]
TIME_WORDS = ('time', 'seconds', 'elapsed')

# figures/out/<name> -> (paper, file name in that paper's source folder)
FIGURES = {
    'fig_geometry.pdf':         ('long', 'fig_geometry.pdf'),          # long version, Fig. 2
    'fig_geometry_complex.pdf': ('long', 'fig_geometry_complex.pdf'),  # long version, Fig. 3
    'fig_maps.pdf':             ('long', 'fig_maps.pdf'),              # long version, Fig. 4
    'fig_maps2.pdf':            ('long', 'fig_maps2.pdf'),             # long version, Fig. 5
    'fig_sens.pdf':             ('long', 'fig_sens.pdf'),              # long version, Fig. 7
    'fig_geometry_letter.pdf':  ('letter', 'fig_geometry.pdf'),        # letter, Fig. 1
    'fig_maps_letter.pdf':      ('letter', 'fig_maps_letter.pdf'),     # letter, Fig. 2
    'fig_bicycle.pdf':          ('long', 'fig_bicycle.pdf'),           # long version, Fig. 6 (examples/bicycle.py)
}
# default reference folders: the source folders of the two papers, when this repository sits inside them
# (recognized by one of their figure files)
PAPER_DIRS = {'long': (os.path.join(ROOT, '..', '..'), 'fig_maps2.pdf'),
              'letter': (os.path.join(ROOT, '..', '..', '..', 'letter_6pp'), 'fig_maps_letter.pdf')}

rows = []          # (group, item, status, seconds, detail)


def inside(path, folder):
    """True if path (after resolving symbolic links) is the folder or lies inside it."""
    p, f = os.path.realpath(path), os.path.realpath(folder)
    return p == f or p.startswith(f + os.sep)


def reference_file(refdir, name):
    """Reference PDF for an expected figure: in the given folder, or in the paper folders found next to the repository."""
    if refdir:
        return os.path.join(refdir, name)
    paper, pubname = FIGURES[name]
    d, marker = PAPER_DIRS[paper]
    return os.path.join(d, pubname) if os.path.exists(os.path.join(d, marker)) else None


def publish(src, name):
    """Put a generated figure into figures/out as a fresh file: written next to the target and renamed over it, so an
    existing symbolic or hard link at the target is replaced, never followed or written through."""
    fd, tmp = tempfile.mkstemp(dir=OUT_FINAL, prefix='.' + name + '.')
    with os.fdopen(fd, 'wb') as f, open(src, 'rb') as g:
        shutil.copyfileobj(g, f)
    mask = os.umask(0); os.umask(mask)
    os.chmod(tmp, 0o666 & ~mask)                 # the usual permissions of a new file (mkstemp creates it owner-only)
    os.replace(tmp, os.path.join(OUT_FINAL, name))


def clean_env(**extra):
    """Environment for the scripts: assertions must stay active, so PYTHONOPTIMIZE is removed."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg', **extra)
    for k in ('PYTHONOPTIMIZE', 'FIG_OUT', 'FIG_PNG'):
        env.pop(k, None)
    return env


def run(group, path, args=(), env_extra=None, verbose=False):
    if not os.path.exists(path):
        rows.append((group, os.path.relpath(path, ROOT), 'FAIL', 0.0, 'missing'))
        print('%-5s %6.1f s  %s' % ('FAIL', 0.0, rows[-1][1]), flush=True)
        return
    env = clean_env(OUT_DIR=OUT)
    env.update(env_extra or {})
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.basename(path)] + list(args), cwd=os.path.dirname(path), env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    dt = time.time() - t0
    lines = [l for l in p.stdout.splitlines() if l.strip()]
    if verbose or p.returncode:
        print('---- %s (exit %d)' % (os.path.relpath(path, ROOT), p.returncode))
        print('\n'.join(lines if verbose else lines[-20:]))
    last = lines[-1].strip() if lines else ''
    last = last.replace(ROOT + os.sep, '')
    rows.append((group, os.path.relpath(path, ROOT), 'PASS' if p.returncode == 0 else 'FAIL', dt,
                 last if len(last) <= 72 else last[:69] + '...'))
    print('%-5s %6.1f s  %s' % (rows[-1][2], dt, rows[-1][1]), flush=True)


def run_cert(path, args, logpath, verbose=False):
    """Run a certificate script and compare its output with the stored log (lines reporting run times excluded)."""
    item = os.path.relpath(path, ROOT) + (' ' + ' '.join(args) if args else '')
    missing = [os.path.relpath(f, ROOT) for f in (path, logpath) if not os.path.exists(f)]
    if missing:
        rows.append(('cert', item, 'FAIL', 0.0, 'missing: ' + ', '.join(missing)))
        print('%-5s %6.1f s  %s' % ('FAIL', 0.0, item), flush=True)
        return
    env = clean_env()
    t0 = time.time()
    p = subprocess.run([sys.executable, '-B', os.path.basename(path)] + list(args), cwd=os.path.dirname(path), env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    dt = time.time() - t0
    keep = lambda txt: [l.rstrip() for l in txt.splitlines()
                        if l.strip() and not any(w in l.lower() for w in TIME_WORDS) and not l.rstrip().endswith(' s')]
    new, old = keep(p.stdout), keep(open(logpath).read())
    same = new == old
    detail = 'output equals %s' % os.path.relpath(logpath, ROOT) if same else \
        'output differs from %s (%d vs %d lines)' % (os.path.relpath(logpath, ROOT), len(new), len(old))
    if verbose or p.returncode or not same:
        print('---- %s %s (exit %d)' % (os.path.relpath(path, ROOT), ' '.join(args), p.returncode))
        if not same:
            import difflib
            print('\n'.join(list(difflib.unified_diff(old, new, 'stored', 'new', lineterm=''))[:30]))
    st = 'PASS' if (p.returncode == 0 and same) else 'FAIL'
    rows.append(('cert', os.path.relpath(path, ROOT) + (' ' + ' '.join(args) if args else ''), st, dt, detail))
    print('%-5s %6.1f s  %s' % (st, dt, rows[-1][1]), flush=True)


def has_main(path):
    with open(path) as fh:
        return '__main__' in fh.read()


def render(pdf, tmp, tag):
    """150-dpi raster of the first page as an (h, w, 3) uint8 array (pdftoppm writes binary PPM, parsed here)."""
    import numpy as np
    base = os.path.join(tmp, tag)
    subprocess.run(['pdftoppm', '-r', '150', '-singlefile', pdf, base], check=True)
    with open(base + '.ppm', 'rb') as fh:
        data = fh.read()
    fields, pos = [], 0
    while len(fields) < 4:                       # magic, width, height, maxval (comments are not written by pdftoppm)
        while data[pos:pos + 1].isspace():
            pos += 1
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        fields.append(data[pos:end]); pos = end
    assert fields[0] == b'P6' and int(fields[3]) == 255, fields
    w, h = int(fields[1]), int(fields[2])
    return np.frombuffer(data[pos + 1:pos + 1 + 3 * w * h], dtype=np.uint8).reshape(h, w, 3)


def compare(refdir, tol):
    """Compare every expected figure with its reference. With an explicitly given reference folder, a missing
    reference PDF or a missing pdftoppm is a failure; with the default folders it is a skip."""
    import numpy as np
    explicit = bool(refdir)
    if shutil.which('pdftoppm') is None:
        rows.append(('compare', 'figures/out/*.pdf', 'FAIL' if explicit else 'SKIP', 0.0, 'pdftoppm not found'))
        return
    for name, (paper, pubname) in FIGURES.items():
        out = os.path.join(OUT, name)
        ref = reference_file(refdir, name)
        item = 'figures/out/' + name
        if not os.path.exists(out):
            rows.append(('compare', item, 'FAIL', 0.0, 'not written'))
            continue
        if not ref or not os.path.exists(ref):
            rows.append(('compare', item, 'FAIL' if explicit else 'SKIP', 0.0, 'no reference PDF'))
            continue
        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            A = render(out, tmp, 'a').astype(int)
            B = render(ref, tmp, 'b').astype(int)
        if A.shape != B.shape:
            rows.append(('compare', item, 'FAIL', time.time() - t0, 'raster %s vs reference %s' % (A.shape[:2], B.shape[:2])))
            continue
        D = np.abs(A - B)
        ok = D.mean() <= tol
        rows.append(('compare', item, 'PASS' if ok else 'FAIL', time.time() - t0,
                     'max %d, mean %.4f, %dx%d px, vs %s' % (D.max(), D.mean(), A.shape[1], A.shape[0],
                                                              os.path.relpath(ref, ROOT) if not refdir else ref)))


def main():
    ap = argparse.ArgumentParser(description='Regenerate all figures and run the numerical checks.')
    ap.add_argument('--reference', default=os.environ.get('FIG_REFERENCE'),
                    help='folder with reference PDFs named as in figures/out/ (env FIG_REFERENCE)')
    ap.add_argument('--tol', type=float, default=0.5, help='largest mean pixel difference (0-255 scale) that passes')
    ap.add_argument('--no-compare', action='store_true', help='skip the comparison with reference PDFs')
    ap.add_argument('--verbose', action='store_true', help='print the full output of every script')
    a = ap.parse_args()
    if sys.flags.optimize:
        sys.exit('run_all.py must not run with -O or PYTHONOPTIMIZE: the checks rely on assertions')
    global OUT
    # figures/out must be a plain folder, and no reference (given or found) may lie in it or be reached through it
    if os.path.islink(OUT_FINAL) or os.path.islink(os.path.dirname(OUT_FINAL)):
        sys.exit('figures/out and figures/ must not be symbolic links')
    if a.reference and inside(a.reference, OUT_FINAL):
        sys.exit('the reference folder must not be figures/out or lie inside it: %s' % a.reference)
    for n in FIGURES:
        rf = reference_file(a.reference, n)
        if rf and os.path.lexists(rf) and inside(rf, OUT_FINAL):
            sys.exit('the reference %s resolves into figures/out' % rf)
    OUT = tempfile.mkdtemp(prefix='figures_out_')  # every figure is regenerated into a fresh, empty folder

    for f in EXAMPLES:
        p = os.path.join(ROOT, 'examples', f)
        run('example', p, env_extra={'FIG_OUT': os.path.join(OUT, 'fig_bicycle.pdf')} if f == 'bicycle.py' else None,
            verbose=a.verbose)
    for f in sorted(os.listdir(os.path.join(ROOT, 'figures'))):
        if f.startswith('fig_') and f.endswith('.py'):
            run('figure', os.path.join(ROOT, 'figures', f), verbose=a.verbose)
    for rel in ('checks/extreme_function/extreme_function_analysis.py',
                'checks/extreme_function/extreme_function_certify.py',
                'checks/fault_patterns/k_of_m_example.py'):
        run('check', os.path.join(ROOT, rel), verbose=a.verbose)

    cdir = os.path.join(ROOT, 'certificates')
    content = [f for f in os.listdir(cdir) if not f.startswith('.')] if os.path.isdir(cdir) else []
    if not CERTIFICATES:
        rows.append(('cert', 'certificates/', 'SKIP', 0.0,
                     'folder empty' if not content else 'no scripts listed in run_all.py (CERTIFICATES)'))
    for rel, args, log in CERTIFICATES:
        run_cert(os.path.join(cdir, rel), args, os.path.join(cdir, log), verbose=a.verbose)

    written = [n for n in FIGURES if os.path.exists(os.path.join(OUT, n))]
    rows.append(('figures', 'figures/out/ (%d expected)' % len(FIGURES), 'PASS' if len(written) == len(FIGURES) else 'FAIL', 0.0,
                 'all written' if len(written) == len(FIGURES) else 'missing: ' + ', '.join(sorted(set(FIGURES) - set(written)))))
    if a.no_compare:
        rows.append(('compare', 'figures/out/*.pdf', 'SKIP', 0.0, '--no-compare'))
    elif a.reference and not os.path.isdir(a.reference):
        rows.append(('compare', 'figures/out/*.pdf', 'FAIL', 0.0, 'reference folder not found: %s' % a.reference))
    else:
        if not a.reference and not any(os.path.exists(os.path.join(d, m)) for d, m in PAPER_DIRS.values()):
            rows.append(('compare', 'figures/out/*.pdf', 'SKIP', 0.0, 'no reference folder (use --reference DIR)'))
        else:
            compare(a.reference, a.tol)

    os.makedirs(OUT_FINAL, exist_ok=True)         # keep the expected figures in figures/out; nothing else is touched
    for n in FIGURES:
        if os.path.exists(os.path.join(OUT, n)):
            publish(os.path.join(OUT, n), n)
    shutil.rmtree(OUT, ignore_errors=True)
    print()
    print('%-8s %-55s %-5s %7s  %s' % ('group', 'item', 'state', 'time', 'detail'))
    print('-' * 150)
    for g, item, st, dt, det in rows:
        print('%-8s %-55s %-5s %6.1fs  %s' % (g, item, st, dt, det))
    n = {s: sum(r[2] == s for r in rows) for s in ('PASS', 'FAIL', 'SKIP')}
    print('-' * 150)
    print('%d passed, %d failed, %d skipped' % (n['PASS'], n['FAIL'], n['SKIP']))
    return 1 if n['FAIL'] else 0


if __name__ == '__main__':
    sys.exit(main())
