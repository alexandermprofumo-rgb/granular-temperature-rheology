#!/bin/bash
# ---------------------------------------------------------------------------
# FINITE-SIZE SCAN AT mu_g = 0.3, two dimensions (added 2026-11-26).
#
# run_finite_size.sh scanned N at mu_g = 0, 0.15 and 1, the three frictions the
# analysis plan named. mu_g = 0.3 carries most of the Letter's results but was
# never scanned. This adds it on exactly the same protocol: N = 1000, 2000 and
# 8000 against the production N = 4000 cells, the same nine bath temperatures,
# the same two packings per N (reusing the data files already in sweep_size2d),
# strain 0.5 + 0.5, P = 10, gdot = 1e-3. It is an addition after the plan, and
# must be reported as such.
#
# 54 runs. N = 8000 dominates; roughly a third of the original scan's ~4.6 h at
# 12 jobs, so about 1.5 to 2 h on mains power.
# ---------------------------------------------------------------------------
set -u
cd "$(dirname "$0")"
NJOBS=${1:-12}
D=sweep_size2d; mkdir -p $D
NEQ=500000; NME=500000; CDUMP=25000
if [ -z "${PY:-}" ]; then
  _venv="$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)/.venv/bin/python"
  if [ -x "$_venv" ]; then PY="$_venv"; else PY=python3; fi
fi
TG=(0.0005 0.001 0.0015 0.003 0.005 0.008 0.013 0.02 0.03)

for N in 1000 2000 8000; do for s in 1 2; do
  f="$D/data.N${N}_seed${s}"
  [ -f "$f" ] || $PY gen_data.py --N $N --phi 0.80 --seed $s --out "$f"
done; done

throttle(){ while [ "$(jobs -rp | wc -l)" -ge "$NJOBS" ]; do wait -n 2>/dev/null || sleep 1; done; }
launch(){ local lab=$1; shift
  if [ -f "$D/log.${lab}" ] && grep -q "^DONE" "$D/log.${lab}"; then return; fi
  rm -f "$D/log.${lab}"
  ( cd "$D" && nice -n 5 lmp_serial "$@" -var label "$lab" > "run.${lab}.out" 2>&1 ) &
  throttle; }

mg=0.3
for N in 1000 2000 8000; do
 for T in "${TG[@]}"; do for s in 1 2; do
  launch "N${N}_mu${mg}_T${T}_s${s}" -in ../in.granular_2d_ss \
    -var datafile "data.N${N}_seed${s}" -var mu_g $mg -var gdot 1.0e-3 \
    -var Pconf 10.0 -var Tgran $T -var seed $s \
    -var nequil $NEQ -var nmeas $NME -var cdump_every $CDUMP
done; done; done
wait
echo "FINITE_SIZE_MU03_COMPLETE"
