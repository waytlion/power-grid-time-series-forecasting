# Thesis_Repo

All code in this repo is mine: It contains data generation, load forecasters, 2-step AC/DC-OPF arms, evaluation, thesis figures/tables.

## FOLDERS
- data_gen/: load profiles -> AC-OPF ground truth, using the gridfm-datakit library
- forecasting/: load forecasters XGB, SARIMA, SNaive
- eval/
    - generate_metrics/: metrics of all arms
        - compare.py: 2-step AC/DC vs ground trut
        - aggregate_results.py: all arms -> one combined CSV
        - expost_pf.py: ex-post AC-PF on  true load
        - corrected_gap.py: rebalanced gap + constraint violations
    - thesis_plots/: all  figures + tables
    - ml_surrogate/: forecasts -> eval sets for the surrogate arm
- scripts/: cluster jobs (SLURM) for each pipeline step

## RUN ORDER
Step by step in run_order_readme.txt.
! run_order_readme.txt and the files in scripts/ use <phase> names from development:
    - 1a = data generation, 1b = forecasting, 1c = 2-step OPF + evaluation
