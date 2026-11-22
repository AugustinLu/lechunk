"""Compare the LAMMPS thermo of the deployments at equal size (a run folder of examples/04_lammps_ladder.sh). Only runs
marked ok in summary.tsv are used, and each must have both thermo blocks complete and finite: the warm-up run with
steps 0 and 10, then the timed run (after reset_timestep 0) with steps 0, 10 and 20, five columns each; a missing or
invalid one, or no ok run at all, gives exit status 1. For each size run by two or more arms: the spread across arms
of the step-0 energy and pressure, and of temperature, energy, pressure and volume after the 20 timed steps.

Without --check the spreads are only reported (a single arm is fine). With --check they must be within tolerances
(energies in eV per atom, pressures in bar, temperature in K, volume relative; options below), and at least one size
must have two arms or more: exit status 1 otherwise. The defaults allow float32 rounding; a difference in physics is
far larger.
usage: python examples/05_compare.py RUN_FOLDER [--check [--tol-e0 X] [--tol-p0 X] [--tol-t X] [--tol-e X] [--tol-p X] [--tol-v X]]"""
import argparse
import csv
import math
import os
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument('run_folder')
ap.add_argument('--check', action='store_true', help='fail if a spread across arms exceeds its tolerance')
for name, default, what in (('e0', 2e-6, 'step-0 energy, eV/atom'), ('p0', 0.5, 'step-0 pressure, bar'),
                            ('t', 0.01, 'temperature after the run, K'), ('e', 5e-6, 'energy after the run, eV/atom'),
                            ('p', 2.0, 'pressure after the run, bar'), ('v', 1e-5, 'volume after the run, relative')):
    ap.add_argument(f'--tol-{name}', type=float, default=default, help=f'{what} (default {default:g})')
args = ap.parse_args()
d = args.run_folder
try:
    with open(os.path.join(d, 'summary.tsv')) as fh:
        ok = {(r['arm'], int(r['n'])) for r in csv.DictReader(fh, delimiter='\t') if r['status'] == 'ok'}
except (OSError, KeyError, TypeError, ValueError) as e:
    sys.exit(f'05_compare: cannot read {os.path.join(d, "summary.tsv")}: {e}')
if not ok:
    sys.exit('05_compare: summary.tsv has no successful run')
rows, bad = {}, []
for arm, n in sorted(ok):
    f = os.path.join(d, f'{arm}_n{n}.log')
    if not os.path.isfile(f):
        bad.append(f'{arm}_n{n}.log (missing)'); continue
    with open(f) as fh:
        blocks = re.findall(r'Step\s+Temp\s+PotEng\s+Press\s+Volume\s*\n(.*?)Loop time', fh.read(), re.S)
    try:
        tab = [[[float(x) for x in l.split()] for l in b.strip().splitlines()] for b in blocks]
        good = (len(tab) == 2 and [r[0] for r in tab[0]] == [0, 10] and [r[0] for r in tab[1]] == [0, 10, 20] and
                all(len(r) == 5 and all(math.isfinite(v) for v in r) for b in tab for r in b))
    except (ValueError, IndexError):           # text or an empty line inside a thermo block
        good = False
    if not good:
        bad.append(f'{arm}_n{n}.log'); continue
    rows.setdefault(n, {})[arm] = (tab[0][0], tab[1][-1])      # step 0 of the trajectory, end of the timed run
print(f'{"atoms":>8} {"arms":24} {"E0 eV":>14} {"dE0":>8} {"dP0 bar":>8} {"dT K":>8} {"dE eV":>8} {"dP bar":>8} {"dV":>8}')
over, compared = [], 0
for n in sorted(rows):
    r, atoms = rows[n], 12 * n ** 3
    spread = lambda i, k: max(v[i][k] for v in r.values()) - min(v[i][k] for v in r.values())
    e0 = next(iter(r.values()))[0][2]
    if len(r) < 2:
        print(f'{atoms:8d} {",".join(r):24} {e0:14.4f}   (one arm; energy per atom {e0 / atoms:.5f} eV)')
        continue
    compared += 1
    print(f'{atoms:8d} {",".join(sorted(r)):24} {e0:14.4f} {spread(0, 2):8.4f} {spread(0, 3):8.3f} '
          f'{spread(1, 1):8.2e} {spread(1, 2):8.4f} {spread(1, 3):8.3f} {spread(1, 4):8.3f}')
    for what, value, tol, unit in (
            ('step-0 energy', spread(0, 2) / atoms, args.tol_e0, 'eV/atom'),
            ('step-0 pressure', spread(0, 3), args.tol_p0, 'bar'),
            ('temperature', spread(1, 1), args.tol_t, 'K'),
            ('energy', spread(1, 2) / atoms, args.tol_e, 'eV/atom'),
            ('pressure', spread(1, 3), args.tol_p, 'bar'),
            ('volume', spread(1, 4) / next(iter(r.values()))[1][4], args.tol_v, 'relative')):
        if value > tol:
            over.append(f'{atoms} atoms: {what} differs by {value:.3g} {unit} (tolerance {tol:g})')
fail = bool(bad)
if bad:
    print('INVALID (marked ok in summary.tsv, but thermo missing, incomplete or not finite):', ', '.join(bad))
if args.check:
    for line in over:
        print('ABOVE TOLERANCE', line)
    if not compared:
        print('NOTHING TO CHECK: no size was run by two arms or more')
    fail = fail or bool(over) or not compared
    print('COMPARE', 'FAILED' if fail else f'passed ({compared} sizes)')
sys.exit(1 if fail else 0)
