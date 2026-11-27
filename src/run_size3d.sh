#!/bin/bash
# ---------------------------------------------------------------------------
# THREE-DIMENSIONAL FINITE-SIZE SCAN (drafted 2026-11-26, after the analysis
# plan; report as such). The 3D box was never scanned: 4000 spheres span only
# about 15 grain diameters. This runs N = 2000, 8000 and 16000 spheres (about
# 12, 19 and 25 diameters) against the production N = 4000 cells, at
# mu_g = 0 (the mechanism rests on its small n) and 0.3 (most results), on the
# production 3D protocol: the same twelve bath temperatures, two packings,
# strain 0.5 + 0.5, P = 10, gdot = 1e-3.
#
# 144 runs, roughly 13 h at 12 jobs; N = 16000 dominates. Restartable.
# ---------------------------------------------------------------------------
set -u
cd "$(dirname "$0")"
NJOBS=${1:-12}
D=sweep_size3d; mkdir -p $D
if [ -z "${PY:-}" ]; then
  _venv="$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)/.venv/bin/python"
  if [ -x "$_venv" ]; then PY="$_venv"; else PY=python3; fi
fi
T3D=(0.0005 0.001 0.0015 0.003 0.005 0.008 0.013 0.02 0.03 0.05 0.08 0.12)
for N in 2000 8000 16000; do for s in 1 2; do
  f="$D/data.N${N}_seed${s}"
  [ -f "$f" ] || $PY gen_data_3d.py --N $N --phi 0.60 --seed $s --out "$f"
done; done

throttle(){ while [ "$(jobs -rp | wc -l)" -ge "$NJOBS" ]; do wait -n 2>/dev/null || sleep 1; done; }
launch(){ local lab=$1; shift
  if [ -f "$D/log.${lab}" ] && grep -q "^DONE" "$D/log.${lab}"; then return; fi
  rm -f "$D/log.${lab}"
  ( cd "$D" && nice -n 5 lmp_serial "$@" -var label "$lab" </dev/null > "run.${lab}.out" 2>&1 ) &
  throttle; }

# largest first, so the long runs are not left for the end
for N in 16000 8000 2000; do for mg in 0.3 0.0; do
 for T in "${T3D[@]}"; do for s in 1 2; do
  launch "N${N}_mu${mg}_T${T}_s${s}" -in ../in.granular_3d_ss \
    -var datafile "data.N${N}_seed${s}" -var mu_g $mg -var gdot 1.0e-3 \
    -var Pconf 10.0 -var Tgran $T -var seed $s \
    -var nequil 500000 -var nmeas 500000 -var cdump_every 50000
done; done; done; done
wait
echo "SIZE3D_COMPLETE"
