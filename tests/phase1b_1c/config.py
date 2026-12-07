"""Settings of the phase1b -> phase1c regression test."""

from pathlib import Path

# paths (relative to Thesis_Repo)

GROUND_TRUTH_DIR = Path(
    "/data/horse/ws/tibo990i-thesis_data"
    "/2019-2021/phase_1a/data_out/case14_ieee/raw"
)

DATA_PATH = Path(
    "/data/horse/ws/tibo990i-thesis_data"
    "/2019-2021/phase_1a/data_out/case14_ieee/raw"
)

DATAKIT_BASE_YAML = Path("eval/configs/base_yaml_phase_1c.yaml")

# workspace, not tracked
TMP_DIR           = Path("tests/phase1b_1c/tmp")

FORECASTS_PARQUET = TMP_DIR / "forecasts.parquet"
PROFILES_DIR      = TMP_DIR / "profiles"
OPF_OUT_DIR       = TMP_DIR / "opf_out"
RESULTS_DIR       = TMP_DIR / "results"

# golden file, tracked
GOLDEN_DIR  = Path("tests/phase1b_1c/golden")
GOLDEN_FILE = GOLDEN_DIR / "case14_h6_baseline.csv"

# phase 1b

CASE          = "case14"
CASE_DIR      = "case14_ieee"
HORIZON       = 6
SEED          = 42

# 0.10 -> ~52 test origins x 6 steps x 3 models = 936 OPF solves on case14, below 0.09 the test set is empty
SUBSET_PERCENT = 0.10


MODELS = ["xgb", "sarima", "snaive"]

# phase 1c

# parallel Ipopt processes (--num-processes or SLURM_CPUS_PER_TASK override)
DEFAULT_NUM_PROCESSES = 1

# lenient on purpose: catches logic bugs, not solver noise

REL_TOL = 0.05
ABS_TOL_GAP_PCT = 0.05  # percentage points

CHECKED_METRICS = [
    "mae_pd",
    "rmse_pd",
    "mae_pg",
    "rmse_pg_gen",
    "mean_optimality_gap_pct",
    "avg_active_res_mw",
    "avg_reactive_res_mvar",
]
