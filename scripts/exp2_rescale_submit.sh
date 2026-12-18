#!/bin/bash
# Exp 2: 2-step with per-bus Pd rescaled to a total-demand forecast, case118, H = 1 6 24.
# - xgb_tot_rs_joint: xgb_tot + virtual total bus (A2 params), rescaled to its own total
# - xgb_tot_rs_sep / sarima_rs_sep: thesis xgb_tot (A2) / sarima forecasts, rescaled to a separate total XGB (own HPO)
# - refit: xgb_tot with A2 params + saved model -> feature-importance check (xgb_importance.py)
# Stage 1 (capella login):            bash scripts/exp2_rescale_submit.sh forecast
# Stage 2 (login1.barnard, after 1):  bash scripts/exp2_rescale_submit.sh opf
set -euo pipefail
cd ~/Thesis_Repo
CASE=case118_ieee
B=forecasting/output/2019-2021     # thesis forecasts: sarima (<case>_horizon<H>.parquet), xgb_tot (xgb_totlag/A2)
D=/data/horse/ws/tibo990i-thesis_data/exp2_rescale
O=$D/forecasters                        # new forecaster outputs (off /home quota)
ARMS=(xgb_tot_rs_joint xgb_tot_rs_sep sarima_rs_sep)

forecast() {
  mkdir -p $O/{refit,joint,total} logs
  for H in 1 6 24; do
    local p=$B/xgb_totlag/A2/${CASE}_horizon${H}.xgb_params.json
    sub() {  # sub <arm> <python args...>
      local arm=$1; shift
      CASE=$CASE HORIZON=$H OUT=$O/$arm/${CASE}_horizon${H}.parquet TIMING=$O/$arm/timing_${CASE}_h${H}.csv \
        TAG=_exp2_$arm sbatch --parsable --nodes=1 --gres=gpu:1 --cpus-per-task=16 --mem=160G --time=08:00:00 \
        -J exp2_${arm}_h${H} scripts/phase1b.sbatch --skip-sarima --save-model "$@"
    }
    echo "h$H refit $(sub refit --xgb_total_load_lags --xgb-params $p)"
    echo "h$H joint $(sub joint --xgb_total_load_lags --xgb-total-target --xgb-params $p)"
    echo "h$H total $(sub total --total-series)"
  done
}

opf() {
  mkdir -p $D/{forecasts,importance} logs
  # rescale (3 arms x H) + feature importance (refit, joint), then phase 1c per arm x H
  prep=$(sbatch --parsable -p barnard -c 4 --mem=64G -t 01:00:00 -J exp2_prep -o logs/exp2_prep_%j.out --wrap "
module --force purge; source ~/thesis_env/bin/activate; set -e  # -e after module/activate (unbound vars there)
for H in 1 6 24; do
  P=${CASE}_horizon\$H
  python scripts/rescale_forecasts.py --bus-parquet $O/joint/\$P.parquet --bus-col xgb \
    --total-parquet $O/joint/\$P.total.parquet --out-col xgb_tot_rs_joint --out $D/forecasts/xgb_tot_rs_joint_\$P.parquet
  python scripts/rescale_forecasts.py --bus-parquet $B/xgb_totlag/A2/\$P.parquet --bus-col xgb \
    --total-parquet $O/total/\$P.parquet --out-col xgb_tot_rs_sep --out $D/forecasts/xgb_tot_rs_sep_\$P.parquet
  python scripts/rescale_forecasts.py --bus-parquet $B/\$P.parquet --bus-col sarima \
    --total-parquet $O/total/\$P.parquet --out-col sarima_rs_sep --out $D/forecasts/sarima_rs_sep_\$P.parquet
  for arm in refit joint; do
    python forecasting/xgb_importance.py --model $O/\$arm/\$P.xgb_model.ubj --out-csv $D/importance/\${arm}_\$P.csv
  done
done")
  echo "prep: $prep"
  for H in 1 6 24; do
    for arm in "${ARMS[@]}"; do
      j=$(CASE=$CASE HORIZON=$H MODELS=$arm METHODS=$arm \
          DATA_IN_PARQUET=$D/forecasts/${arm}_${CASE}_horizon${H}.parquet \
          PRECOMPUTED_DIR=$D/precomputed/${arm}_${CASE}_horizon${H} RESULTS_DIR=eval/results/_exp2_rescale/${CASE}_horizon${H}_${arm} \
          sbatch --parsable -J exp2_${arm}_h${H} --dependency=afterok:$prep scripts/phase1c.sbatch)
      echo "$arm h$H: $j"
    done
  done
}

"${1:?usage: $0 forecast|opf}"
