#!/bin/bash
# Exp 1: E2E-style XGB direct dispatch (arm xgb_direct), case118, H = 1 6 24.
# - XGB forecasts Pg (in-service gens) + Vm (all buses) directly: own-target + total-load lags, own HPO
# - eval: ex-post AC-PF with Q limits -> corrected_gap (raw / rebalanced gap, violations)
#   + volume_alloc (Pg volume / allocation, Pg + Vm RMSE); thesis arms re-run through volume_alloc for the RMSE columns
# Stage 1 (capella login):            bash scripts/exp1_direct_submit.sh forecast
# Stage 2 (login1.barnard, after 1):  bash scripts/exp1_direct_submit.sh evaluate
set -euo pipefail
cd ~/Thesis_Repo
CASE=case118_ieee
D=/data/horse/ws/tibo990i-thesis_data/exp1_direct
O=$D/forecasters          # = expost_pf.DIRECT
X=$D/expost_pf_v4_qlim
R=eval/results/_exp1_direct

forecast() {
  mkdir -p $O logs
  for H in 1 6 24; do
    for v in Pg Vm; do
      local s=${v,,}
      j=$(CASE=$CASE HORIZON=$H OUT=$O/${CASE}_horizon${H}_$s.parquet TIMING=$O/timing_${CASE}_h${H}_$s.csv \
          TAG=_exp1_$s sbatch --parsable --nodes=1 --gres=gpu:1 --cpus-per-task=16 --mem=160G --time=08:00:00 \
          -J exp1_${s}_h${H} scripts/phase1b.sbatch --skip-sarima --target $v --xgb_total_load_lags)
      echo "$v h$H: $j"
    done
  done
}

evaluate() {
  mkdir -p $R logs
  pf=$(CASE=$CASE ARMS=xgb_direct Q_LIMITS=1 OUT_DIR=$X sbatch --parsable -J exp1_expost scripts/expost_pf.sbatch)
  echo "expost_pf: $pf"
  m=$(sbatch --parsable -p barnard -c 8 --mem=64G -t 02:00:00 -J exp1_metrics -o logs/exp1_metrics_%j.out \
      --dependency=afterok:$pf --wrap "
module --force purge; module load release/2026 GCC/14.2.0; set -e  # -e after module (non-zero returns there)
export PYTHON_JULIAPKG_OFFLINE=yes JULIA_PKG_PRECOMPILE_AUTO=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source ~/thesis_env/bin/activate
python eval/generate_metrics/corrected_gap.py --cases $CASE --expost-dir $X --out $R/corrected_gap_qlim.csv \
    --ccdf-out $R/violation_ccdf.csv
python eval/generate_metrics/volume_alloc.py --cases $CASE --expost-dir $X --out $R/volume_alloc.csv
python eval/generate_metrics/volume_alloc.py --cases $CASE --out $R/volume_alloc_thesis_arms.csv")
  echo "metrics: $m"
}

"${1:?usage: $0 forecast|evaluate}"
