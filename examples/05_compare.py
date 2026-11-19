"""Compare the LAMMPS thermo of the deployments at equal size (a run folder of examples/04_lammps_ladder.sh). Only runs
marked ok in summary.tsv are used, and only if both thermo blocks are complete and finite: the warm-up run with steps
0 and 10, then the timed run (after reset_timestep 0) with steps 0, 10 and 20, five columns each. For each size run by two or more arms: the spread across arms of the step-0 energy and pressure, and of
temperature, energy, pressure and volume after the 20 timed steps. Spreads at float32 rounding (energies equal to the
printed digits, pressures within a fraction of a bar of ~1e5 bar) mean the deployments give the same results.
usage: python examples/05_compare.py RUN_FOLDER"""
import csv
import math
import os
import re
import sys

d = sys.argv[1]
with open(os.path.join(d, 'summary.tsv')) as fh:
    ok = {(r['arm'], int(r['n'])) for r in csv.DictReader(fh, delimiter='\t') if r['status'] == 'ok'}
rows, bad = {}, []
for arm, n in sorted(ok):
    f = os.path.join(d, f'{arm}_n{n}.log')
    if not os.path.isfile(f):
        bad.append(f'{arm}_n{n}.log (missing)'); continue
    with open(f) as fh:
        blocks = re.findall(r'Step\s+Temp\s+PotEng\s+Press\s+Volume\s*\n(.*?)Loop time', fh.read(), re.S)
    try:
        tab = [[[float(x) for x in l.split()] for l in b.strip().splitlines()] for b in blocks]
    except ValueError:
        tab = []
    good = (len(tab) == 2 and [r[0] for r in tab[0]] == [0, 10] and [r[0] for r in tab[1]] == [0, 10, 20] and
            all(len(r) == 5 and all(math.isfinite(v) for v in r) for b in tab for r in b))
    if not good:
        bad.append(f'{arm}_n{n}.log'); continue
    rows.setdefault(n, {})[arm] = (tab[0][0], tab[1][-1])      # step 0 of the trajectory, end of the timed run
print(f'{"atoms":>8} {"arms":24} {"E0 eV":>14} {"dE0":>8} {"dP0 bar":>8} {"dT K":>8} {"dE eV":>8} {"dP bar":>8} {"dV":>8}')
for n in sorted(rows):
    r = rows[n]
    spread = lambda i, k: max(v[i][k] for v in r.values()) - min(v[i][k] for v in r.values())
    e0 = next(iter(r.values()))[0][2]
    if len(r) < 2:
        print(f'{12 * n ** 3:8d} {",".join(r):24} {e0:14.4f}   (one arm; energy per atom {e0 / (12 * n ** 3):.5f} eV)')
        continue
    print(f'{12 * n ** 3:8d} {",".join(sorted(r)):24} {e0:14.4f} {spread(0, 2):8.4f} {spread(0, 3):8.3f} '
          f'{spread(1, 1):8.2e} {spread(1, 2):8.4f} {spread(1, 3):8.3f} {spread(1, 4):8.3f}')
if bad:
    print('not used (incomplete or not finite thermo):', ', '.join(bad))
