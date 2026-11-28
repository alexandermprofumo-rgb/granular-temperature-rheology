"""Three-dimensional finite-size scan (Amendment 8a), statistic of section 5.1.

sweep_size3d holds N = 2000, 8000, 16000 spheres at mu_g = 0 and 0.3; the
production N = 4000 cells come from sweep_steady3d, same deck and protocol.
Weighted slope of n against ln N at a common Theta_0, per friction; PASS if
|slope| < 2 sigma. Jamming gate Z >= D + 1 = 4.

Usage (from RESEARCH_LAMMPS):  python3 ../REPO_DRAFT/src/analyze_size3d.py
"""
import glob
import os
import re

import numpy as np

import analyze_size_restitution as A

A.ZMIN = 4.0                       # D + 1 in three dimensions


def main():
    RXN = r'log\.N(?P<N>[0-9]+)_mu(?P<mu>[0-9.]+)_T(?P<T>[0-9.eE+-]+)_s(?P<s>\d+)$'
    S = A.cells('sweep_size3d', RXN, 'N')
    base = {}
    for p in glob.glob('sweep_steady3d/log.mu*'):
        m = re.match(r'log\.mu(?P<mu>[0-9.]+)_T(?P<T>[0-9.eE+-]+)_s(?P<s>\d+)$',
                     os.path.basename(p))
        if not m:
            continue
        q = A.parse_extra(p)
        if not q:
            continue
        q['Tgran'] = float(m.group('T'))
        base.setdefault(float(m.group('mu')), []).append(q)
    extra = {mg: (4000.0, base[mg]) for mg in (0.0, 0.3) if mg in base}
    A.report('3D FINITE SIZE   n vs ln N   (Amendment 8a, statistic of 5.1)',
             S, (0.0, 0.3), 'N', np.log, extra)


if __name__ == '__main__':
    main()
