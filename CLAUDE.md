# CLAUDE.md — Thesis_Repo

## Purpose
My thesis pipeline (100% mine, free to rewrite): OPF ground-truth generation, load forecasters, exact + 2-step
(AC/DC) arms, cross-arm aggregation, thesis plots/tables. The ML arms live in `~/gridfm-graphkit-dev`.
Thesis context + global rules: `~/CLAUDE.md`. Results/rationale: `docs/findings.md`.
Full pipeline, step by step: `run_order_readme.txt` (all commands assume CWD = Thesis_Repo root).

## Map
```
data_gen/                phase 1a: realistic load profiles → datakit AC-OPF ground truth (configs/phase1_config.yaml)
forecasting/             phase 1b: forecasters. run_benchmark_temporal.py (XGB + Optuna, SARIMA, SNaive, TinyTGT);
                         src/{data_processing,evaluation,models,splitting}.py; experiments/ = local ablation drivers (untracked)
                         xgb_importance.py: split/gain shares per feature group of a --save-model booster
                         exp 2 (rescaled 2-step): --xgb-total-target (joint) / --total-series (separate) →
                         scripts/rescale_forecasts.py; runs: scripts/exp2_rescale_submit.sh forecast|opf
                         exp 1 (direct dispatch): --target Pg|Vm → eval arm xgb_direct (expost_pf.load_direct;
                         corrected_gap / volume_alloc); runs: scripts/exp1_direct_submit.sh forecast|evaluate
eval/generate_metrics/
  compare.py             exact + 2-step arms → results/<run>/<forecaster>/<case>_metrics.csv (AC + DC in one CSV, 'AC '/'DC ' prefix)
  aggregate_results.py   all arms from their native locations (compare.py tree + mlruns eval CSVs) → one tidy long CSV
  metrics.py, loaders.py, config.py   shared metric helpers / datakit loaders / paths
  expost_pf.py           ex-post AC-PF (pypowsybl, distributed slack): PF-solved dispatch = rebalanced dispatch + feasibility;
                         h<H>/elements/: one row per violating element (≥ expost_pf_v3);
                         --q-limits (sbatch Q_LIMITS=1): PV→PQ at the Q limit, |V| at all buses (→ expost_pf_v4_qlim)
                         ablations: --experiments <exp> --e2e-prefix <prefix> (sbatch EXPERIMENTS, E2E_PREFIX) + own OUT_DIR
  corrected_gap.py       rebalanced opt gap + Q3 shares from the expost_pf outputs (AC/DC 2-step, surrogate, E2E);
                         per-element median/P99/max + violation_ccdf.csv (exceedance curves) from elements/
  dispatch_diag.py       diagnostics: Pg error by unit class (2-step vs E2E), Pg vs total demand, cross-bus Pd error corr
  volume_alloc.py        Pg volume / allocation split (MW, all arms + seeds, barnard ~40 min) → results/combined/volume_alloc.csv (table 8)
eval/ml_surrogate/build_eval_set.py   forecast profiles → graphkit HeteroData eval sets (only Pd_forecast + Qd_derived in bus.x)
eval/thesis_plots/       ALL thesis figures/tables (make_latex_tables.py, plot_*.py, run_residual_pipeline_h1.py,
                         extract_residuals_2step.py) → thesis_plots/figures/; tables_to_svg.py (local, needs
                         latex + dvisvgm) → figures/tables/*.svg + flags tables wider than the thesis text width;
                         make_nophys_table.py: physics-loss ablation (table13 rows; in: results/_ablation_nophys/);
                         plot_gap.py supply_error_h6 needs the per-timestep ex-post outputs (cluster, or EXPOST_DIR);
                         Q2/Q3 outputs use the Q-limit ex-post (corrected_gap_qlim.csv); EXPOST_VARIANT=v3 → limits off;
                         seed std of tables 8/10/11 from results/combined/seeds/corrgap_qlim_s{0,1,2}.csv
                         (corrected_gap.py --seeds <s>; redo after new seeds)
                         tables → MA-tex: copy only results/combined/<table>_rows.tex; MA-tex/tables/results/<table>.tex
                         is a hand-edited wrapper (caption, label, header) that \inputs the rows → edit captions there
eval/results/            compare.py output; _archiv/ = superseded runs; _e2e_pd/, _dispatch_diag/ = control arm +
                         copies of <data>/.../dispatch_diag_final step1 outputs (slide plots; '_' -> not aggregated)
scripts/                 sbatch + helpers: phase1a_*, phase1b.sbatch, phase1c*.sbatch, phase1c_transform_forecasts.py,
                         phase1c_surrogate_eval.sbatch, surrogate_smoke.sbatch, state_dump_eval.sbatch, expost_pf.sbatch,
                         backup_pack.sh + backup_manifest.txt (tiered tar of results/mlruns/configs, see ~/CLAUDE.md)
tests/                   phase1b_1c/ regression vs golden CSVs; scripts/phase1c_preflight.py, check_true_residual.py
```

## Run & validate
```bash
sbatch scripts/phase1a_run_datakit.sh                    # 1a: AC-OPF ground truth (barnard CPU)
sbatch scripts/phase1b.sbatch                            # 1b: forecasters
CASE=case500_goc HORIZON=6 sbatch scripts/phase1c.sbatch   # 1c: 2-step AC/DC solves on forecasts (env: MODELS,
                                                         # METHODS, DATA_IN_PARQUET, PRECOMPUTED_DIR, RESULTS_DIR)
CASE_DIR=case500_goc HORIZON=6 sbatch scripts/phase1c_step3.sbatch   # compare.py only (default case118 h1)
CASE=case14_ieee SEEDS="0 1 2" sbatch scripts/phase1c_surrogate_eval.sbatch   # 1c: surrogate eval (env: HORIZONS, FORECASTERS, SEEDS, FORECAST_DIR)
sbatch scripts/surrogate_smoke.sbatch                    # smoke: surrogate, seed 0, h=1, true forecaster
sbatch tests/phase1b_1c/phase1b_1c_test.sbatch           # regression: case14, 10% data, vs tests/phase1b_1c/golden/
python tests/scripts/phase1c_preflight.py                # before phase1c eval runs
python eval/generate_metrics/aggregate_results.py --results-root eval/results \
    --mlruns-dir <data>/mlruns/764191360493391788 <data>/mlruns/108250444742230565 \
    --timing-csv forecasting/output/2019-2021/timing_benchmark.csv \
    --xgb-tot-timing forecasting/output/2019-2021/xgb_totlag/A2/timing_*_h*.csv \
    --datakit-out-dir <data>/2019-2021/phase_1c/data_out --out eval/results/combined/case118_combined.csv
                                                         # tidy cross-arm CSV (mean/std/count over seeds); then make_latex_tables
sbatch scripts/backup_pack.sh core                       # backup tar after every final run (from login1.barnard)
```

## Rules & traps
- `expost_pf.py --arms exact --forecasters e2e_pd` misaligns silently (E2E sample set ≠ 2-step); needs a forecasts override first.
- 2-step forecaster set of every figure / table = `thesis_plots/plot_rmse.keep_forecasters` (EXCLUDED_FC: oracle
  `true` + plain `xgb`; XGB+D `xgb_tot` is the thesis's XGB arm, user decision 2026-11-08). Never filter locally.
  Labels (2026-11-09): `xgb_tot` = "XGB"; optimizers = "2-step AC/DC/surrogate" (`colors.OPT_LABELS`).
- Never pick ML runs newest-by-name: stale / ablation runs share names (case500 old naming, case118 h24 Qg-MSE ablation).
  Pin (experiment, run name) via `dispatch_diag.e2e_run` / `E2E_RUNS`.
- /home quota 50 GB (exceeding it locks sbatch until the nightly check): bulk/scratch output goes to `<data>`, e.g.
  precomputed profiles → `<data>/temp_precomputed_profiles/` (phase1c*, surrogate_smoke).
- **aggregate_results identity = paths + run names only** (no MLflow tags):
  - exact/2-step: `<results-root>/<run>/<forecaster>/<case>_metrics.csv`; ONE run generation per
    (case, horizon, forecaster). Archive superseded dirs under `eval/results/_archiv/` (any `_`-prefixed dir is skipped).
  - ML arms: E2E `base_e2e_<case>_h<H>_s<S>`, surrogate `surrogate_<case>_<fc>_h<H>_s<S>` (`_ml_identity`, anchored
    both ends); other names are skipped. Only canonical CSVs (marker metric "Mean Optimality Gap") are ingested.
  - Output: one tidy row per (case, horizon, optimizer, forecaster, metric), aggregated over seed only.
  - Duplicate run names in one experiment get averaged as extra seeds → archive old runs first.
- Timing: "per sample" = per SCENARIO (one dispatch decision) in every arm. Details: `docs/findings.md`.
- `timing_benchmark.csv` has a schema guard: if you change timing columns, archive the old file first.
- Plots: vector PDF for line/bar plots (pdflatex + Overleaf); PNG only for raster figures.
- `--sarima-fit-hours` default is 26280 (3yr) but all reported results used 17520 (2yr).
- case500 is `case500_goc` on disk / as network key; phase1a needs SCALE ≈ 1.22 for it.
- Check sum(PMIN) vs scenario demand before blaming the solver when a scale sweep fails.
- Barnard jobs: submit via `ssh tu-barnard` from the laptop (no ssh key from capella). Romeo whole-node (`--exclusive`)
  jobs can wait > 1 day → small non-exclusive jobs (`--wrap "bash scripts/<x>.sbatch"`) or barnard.
