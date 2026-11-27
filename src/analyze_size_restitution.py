"""Finite-size and restitution scans, run exactly as pre-registered.

ANALYSIS_PROTOCOL.md was written 2026-08-19 09:13, before either sweep existed:

  section 5.1  finite size    statistic: weighted slope of n against ln N, at a
                              common Theta_0, per friction. PASS if |slope| <
                              2 sigma at all three frictions.
                              Prediction on record: PASS.
  section 5.2  restitution    statistic: weighted slope of n against e, per
                              friction. PASS if |slope| < 2 sigma.
                              Prediction on record: none.

Both jamming-gated (Z >= 3), calibrated errors, slope covariance propagated
from the per-cell errors and never rescaled by residuals.

Also reports Theta_rot/Theta, which these runs carry for the first time -- the
input to the section 5.4 test on rotational temperature.

Usage:  python3 analyze_size_restitution.py
"""
import glob
import os
import re

import numpy as np

import nfit

ZMIN = 3.0


def parse_extra(path):
    """parse_log plus the rotational temperature column, if present."""
    q = nfit.parse_log(path)
    if q is None:
        return None
    L = open(path).readlines()
    i = next((k for k, l in enumerate(L) if 'BEGIN MEASUREMENT WINDOW' in l), None)
    h, rows = None, []
    for l in L[i:]:
        t = l.split()
        if t and t[0] == 'Step':
            h = t
            continue
        if h is None:
            continue
        try:
            v = [float(x) for x in t]
        except ValueError:
            if rows:
                break
            continue
        if len(v) == len(h):
            rows.append(v)
    if rows and h and 'v_Trot' in h:
        a = np.array(rows)[len(rows) // 3:]
        q['Trot'] = float(a[:, h.index('v_Trot')].mean())
    return q


def cells(sweep, rx, keyname):
    out = {}
    for p in glob.glob(f'{sweep}/log.*'):
        m = re.match(rx, os.path.basename(p))
        if not m:
            continue
        q = parse_extra(p)
        if not q:
            continue
        q['Tgran'] = float(m.group('T'))
        out.setdefault((float(m.group(keyname)), float(m.group('mu'))), []).append(q)
    return out


def jammed(runs):
    Ts, byT = nfit.surviving_setpoints(runs, z_min=ZMIN)
    return [t for t in Ts
            if not [x['Z'] for x in byT[t] if 'Z' in x]
            or np.mean([x['Z'] for x in byT[t] if 'Z' in x]) >= ZMIN]


def wslope(x, y, e):
    x = np.asarray(x, float); y = np.asarray(y, float); e = np.asarray(e, float)
    A = np.vstack([np.ones_like(x), x]).T
    W = np.diag(1 / e ** 2)
    cov = np.linalg.inv(A.T @ W @ A)
    c = cov @ A.T @ W @ y
    chi2 = float((((y - A @ c) / e) ** 2).sum()) / max(len(x) - 2, 1)
    return float(c[1]), float(np.sqrt(cov[1, 1])), chi2


def report(title, C, mus, xlabel, xform, extra_cells=None):
    print('=' * 74)
    print(title)
    print('=' * 74)
    verdicts = []
    for mg in mus:
        arr = sorted((k[0], v) for k, v in C.items() if abs(k[1] - mg) < 1e-9)
        if extra_cells and mg in extra_cells:
            arr = sorted(arr + [extra_cells[mg]])
        if len(arr) < 3:
            print(f'  mu_g = {mg}: only {len(arr)} points'); continue
        pool = [v for _, v in arr]
        got = nfit.common_theta0(pool)
        if got is None:
            print(f'  mu_g = {mg}: no common Theta range'); continue
        T0, _ = got
        xs, ys, es, rot = [], [], [], []
        for xv, v in arr:
            ts = jammed(v)
            r = nfit.fit_local_sys(v, T0, restrict_to=ts, z_min=ZMIN) if len(ts) >= 4 else None
            if not r:
                print(f'     {xlabel}={xv:<8g} VOID ({len(ts)} jammed setpoints)')
                continue
            xs.append(xform(xv)); ys.append(r['n']); es.append(r['tot'])
            _, byT = nfit.surviving_setpoints(v, z_min=ZMIN, restrict_to=ts)
            tr = [x['Trot'] / x['Theta'] for t in ts for x in byT.get(t, [])
                  if 'Trot' in x and x['Theta'] > 0]
            rot.append(np.mean(tr) if tr else np.nan)
            print(f'     {xlabel}={xv:<8g} n = {r["n"]:+.4f} +/- {r["tot"]:.4f}'
                  f'   [{r["k"]} setpoints]'
                  + (f'   Theta_rot/Theta = {rot[-1]:.2f}' if np.isfinite(rot[-1]) else ''))
        if len(xs) < 3:
            print(f'  mu_g = {mg}: too few fittable\n'); continue
        s, se, c2 = wslope(xs, ys, es)
        ok = abs(s) / se < 2
        verdicts.append(ok)
        print(f'  mu_g = {mg}:  slope = {s:+.4f} +/- {se:.4f}  '
              f'({abs(s)/se:.1f} sigma)  chi2/dof {c2:.2f}   '
              f'-> {"PASS" if ok else "FAIL"}   [Theta_0 = {T0:.2e}]\n')
    if verdicts:
        print(f'  VERDICT: {"PASS" if all(verdicts) else "FAIL"} '
              f'({sum(verdicts)}/{len(verdicts)} frictions within 2 sigma)\n')


def main():
    RXN = r'log\.N(?P<N>[0-9]+)_mu(?P<mu>[0-9.]+)_T(?P<T>[0-9.eE+-]+)_s(?P<s>\d+)$'
    RXE = r'log\.e(?P<e>[0-9.]+)_mu(?P<mu>[0-9.]+)_T(?P<T>[0-9.eE+-]+)_s(?P<s>\d+)$'
    S = cells('sweep_size2d', RXN, 'N')
    R = cells('sweep_restit', RXE, 'e')

    # the existing N = 4000 production cells, same deck and protocol
    base = {}
    for p in glob.glob('sweep_steady2d/log.mu*'):
        m = re.match(r'log\.mu(?P<mu>[0-9.]+)_T(?P<T>[0-9.eE+-]+)_s(?P<s>\d+)$',
                     os.path.basename(p))
        if not m:
            continue
        q = parse_extra(p)
        if not q:
            continue
        q['Tgran'] = float(m.group('T'))
        base.setdefault(float(m.group('mu')), []).append(q)
    extra = {mg: (4000.0, base[mg]) for mg in (0.0, 0.15, 0.3, 1.0) if mg in base}

    # Frictional N = 16000 runs were added after the plan (run_gaps_overnight.sh,
    # 2026-11-26). The sections that existed before keep their N set, so their
    # verdicts are unchanged; the extension is reported on its own in 5.1c.
    S_plan = {k: v for k, v in S.items() if k[1] == 0.0 or k[0] <= 8000}
    has = lambda C, mg: any(abs(k[1] - mg) < 1e-9 for k in C)

    report('SECTION 5.1  FINITE SIZE   n vs ln N   (prediction on record: PASS)',
           S_plan, (0.0, 0.15, 1.0), 'N', np.log, extra)
    # mu_g = 0.3 was added after the analysis plan (run_finite_size_mu03.sh,
    # 2026-11-26), because most of the Letter's results are measured there.
    # It is reported separately so the pre-registered verdict above is unchanged.
    if has(S_plan, 0.3):
        report('SECTION 5.1b FINITE SIZE AT mu_g = 0.3   (added after the plan)',
               S_plan, (0.3,), 'N', np.log, extra)
    if any(k[0] > 8000 and k[1] > 0 for k in S):
        report('SECTION 5.1c FRICTIONAL SIZES TO N = 16000   (added after the plan)',
               S, tuple(m for m in (0.15, 0.3, 1.0) if has(S, m)), 'N', np.log, extra)
    report('SECTION 5.2  RESTITUTION   n vs e      (no prediction on record)',
           R, (0.0, 0.15, 1.0), 'e', lambda v: v)
    if has(R, 0.3):
        report('SECTION 5.2b RESTITUTION AT mu_g = 0.3   (added after the plan)',
               R, (0.3,), 'e', lambda v: v)

    # Amendment 8 (2026-11-27, after seeing 5.2b): e = 0.7, 0.8, 0.95 and two
    # more packings at e = 0.9, at mu_g = 0.15 and 0.3, in sweep_restit2. The
    # pre-stated question is whether n changes steadily with e or only near
    # e = 1: the weighted slope over e <= 0.8 alone, |slope| < 2 sigma meaning
    # the dependence is confined to nearly elastic grains.
    R2 = cells('sweep_restit2', RXE, 'e')
    if R2:
        F = {k: list(v) for k, v in R.items() if k[1] in (0.15, 0.3)}
        for k, v in R2.items():
            F.setdefault(k, []).extend(v)
        mus = tuple(m for m in (0.15, 0.3) if has(F, m))
        report('SECTION 5.2c RESTITUTION, ALL VALUES   (Amendment 8)',
               F, mus, 'e', lambda v: v)
        report('SECTION 5.2c TEST: e <= 0.8 ONLY   (Amendment 8; PASS = confined to e >= 0.9)',
               {k: v for k, v in F.items() if k[0] <= 0.8 + 1e-9}, mus, 'e', lambda v: v)


if __name__ == '__main__':
    main()
