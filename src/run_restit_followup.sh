#!/bin/bash
# ---------------------------------------------------------------------------
# RESTITUTION FOLLOW-UP (Amendment 8, 2026-11-27; added after seeing 5.2b).
# At mu_g = 0.3 the slope of n against restitution was 2.7 sigma from zero,
# all of it from e = 0.9. These runs ask whether n changes steadily with e or
# only near e = 1:
#   e = 0.7, 0.8, 0.95 at mu_g = 0.15 and 0.3, packings 1-2       108 runs
#   e = 0.9 at mu_g = 0.15 and 0.3, packings 3-4                    36 runs
# Same deck and protocol as run_restitution.sh. Written to sweep_restit2 so
# the planned sections (5.2, 5.2b) keep exactly their original runs; 5.2c
# pools both directories. e = 0.95 is expected to lose more cold
# temperatures to unjamming; a cell left with fewer than 4 is reported VOID.
# 144 runs, roughly 4-5 h at 12 jobs. Restartable.
# ---------------------------------------------------------------------------
set -u
cd "$(dirname "$0")"
NJOBS=${1:-12}
D=sweep_restit2; mkdir -p $D
NEQ=500000; NME=500000; CDUMP=25000
for s in 1 2 3 4; do
  [ -f "$D/data.re_seed${s}" ] || cp sweep_matched2d/data.m2d_seed${s} "$D/data.re_seed${s}"
done
TG=(0.0005 0.001 0.0015 0.003 0.005 0.008 0.013 0.02 0.03)

throttle(){ while [ "$(jobs -rp | wc -l)" -ge "$NJOBS" ]; do wait -n 2>/dev/null || sleep 1; done; }
launch(){ local lab=$1; shift
  if [ -f "$D/log.${lab}" ] && grep -q "^DONE" "$D/log.${lab}"; then return; fi
  rm -f "$D/log.${lab}"
  ( cd "$D" && nice -n 5 lmp_serial "$@" -var label "$lab" </dev/null > "run.${lab}.out" 2>&1 ) &
  throttle; }
run(){ local e=$1 mg=$2 s=$3
  for T in "${TG[@]}"; do
    launch "e${e}_mu${mg}_T${T}_s${s}" -in ../in.granular_2d_sens_ss \
      -var datafile "data.re_seed${s}" -var mu_g $mg -var gdot 1.0e-3 \
      -var Pconf 10.0 -var Tgran $T -var seed $s -var e_rest $e -var kt_spec NULL \
      -var nequil $NEQ -var nmeas $NME -var cdump_every $CDUMP
  done; }

for mg in 0.3 0.15; do
  for e in 0.95 0.8 0.7; do for s in 1 2; do run $e $mg $s; done; done
  for s in 3 4; do run 0.9 $mg $s; done
done
wait
echo "RESTIT_FOLLOWUP_COMPLETE"
