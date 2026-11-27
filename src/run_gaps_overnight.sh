#!/bin/bash
# ---------------------------------------------------------------------------
# GAP-CLOSING RUNS (added 2026-11-26, after the analysis plan; report as such).
#
# Three gaps behind main-text claims, on exactly the existing protocols:
#  1. Velocity profiles at mu_g = 1 (run_velprofile.sh covered 0, 0.15, 0.3).
#     Coldest and hottest kept setpoints at mu_g = 1, 0.003 and 0.03, two
#     packings: 4 runs into sweep_velprof.
#  2. Restitution at mu_g = 0.3 (run_restitution.sh covered 0, 0.15, 1; only
#     0 and 0.15 were fittable). e = 0.1, 0.5, 0.9, same deck and packings:
#     54 runs into sweep_restit.
#  3. Frictional finite size at N = 16000 (the scan stopped at 8000 for
#     mu_g > 0). mu_g = 0.15 and 1 first (the narrow passes), then 0.3,
#     reusing the N = 16000 packings already in sweep_size2d: 54 runs.
#
# Restartable: finished runs are skipped. Roughly 10-12 h at 12 jobs; the
# N = 16000 runs dominate (~2 h each when 12 run at once).
# ---------------------------------------------------------------------------
set -u
cd "$(dirname "$0")"
NJOBS=${1:-12}
TG=(0.0005 0.001 0.0015 0.003 0.005 0.008 0.013 0.02 0.03)

throttle(){ while [ "$(jobs -rp | wc -l)" -ge "$NJOBS" ]; do wait -n 2>/dev/null || sleep 1; done; }
launch(){ local D=$1 lab=$2; shift 2
  if [ -f "$D/log.${lab}" ] && grep -q "^DONE" "$D/log.${lab}"; then return; fi
  rm -f "$D/log.${lab}"
  ( cd "$D" && nice -n 5 lmp_serial "$@" -var label "$lab" </dev/null > "run.${lab}.out" 2>&1 ) &
  throttle; }

# 1. velocity profiles at mu_g = 1
D=sweep_velprof
for T in 0.003 0.03; do for s in 1 2; do
  launch $D "mu1.0_T${T}_s${s}" -in ../in.granular_2d_ss_prof \
    -var datafile "data.m2d_seed${s}" -var mu_g 1.0 -var gdot 1.0e-3 \
    -var Pconf 10.0 -var Tgran $T -var seed $s \
    -var nequil 500000 -var nmeas 500000 -var cdump_every 250000
done; done

# 2. restitution at mu_g = 0.3
D=sweep_restit
for e in 0.1 0.5 0.9; do for T in "${TG[@]}"; do for s in 1 2; do
  launch $D "e${e}_mu0.3_T${T}_s${s}" -in ../in.granular_2d_sens_ss \
    -var datafile "data.re_seed${s}" -var mu_g 0.3 -var gdot 1.0e-3 \
    -var Pconf 10.0 -var Tgran $T -var seed $s -var e_rest $e -var kt_spec NULL \
    -var nequil 500000 -var nmeas 500000 -var cdump_every 25000
done; done; done

# 3. frictional N = 16000
D=sweep_size2d
for mg in 0.15 1.0 0.3; do for T in "${TG[@]}"; do for s in 1 2; do
  launch $D "N16000_mu${mg}_T${T}_s${s}" -in ../in.granular_2d_ss \
    -var datafile "data.N16000_seed${s}" -var mu_g $mg -var gdot 1.0e-3 \
    -var Pconf 10.0 -var Tgran $T -var seed $s \
    -var nequil 500000 -var nmeas 500000 -var cdump_every 25000
done; done; done

wait
echo "GAPS_OVERNIGHT_COMPLETE"
