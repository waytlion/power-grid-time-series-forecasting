"""Loading and aligning datakit outputs for compare.py."""

import pandas as pd
from pathlib import Path
from typing import Tuple, Dict
import config 
from config import (
    PARQUET_FILES, FORECASTS_PARQUET,
    BUS_COLUMNS, GEN_COLUMNS,
    DC_BUS_COLUMNS, DC_GEN_COLUMNS, DC_BRANCH_COLUMNS,
)


def load_forecasts(forecasts_parquet: Path = FORECASTS_PARQUET) -> pd.DataFrame:
    """All forecasts from the unified parquet (columns true, xgb, snaive, tgt, sarima)."""
    df = pd.read_parquet(forecasts_parquet)
    
    required_cols = {"load_scenario_idx", "bus_id", "true"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns in forecasts.parquet: {missing_cols}")
    
    return df


def load_datakit_bus(parquet_dir: Path) -> pd.DataFrame:
    path = parquet_dir / PARQUET_FILES["bus"]
    df = pd.read_parquet(path)
    
    missing_cols = set(BUS_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns in bus_data.parquet: {missing_cols}")
    
    keep = [
        "load_scenario_idx", "bus", "Pd", "Qd", "Pg", "Qg", "Vm", "Va", 
        "PQ", "PV", "REF", "min_vm_pu", "max_vm_pu", "GS", "BS", "Va_dc", "Pg_dc"
    ]
    existing = [c for c in keep if c in df.columns]
    return df[existing].copy()


def load_datakit_gen(parquet_dir: Path) -> pd.DataFrame:
    path = parquet_dir / PARQUET_FILES["gen"]
    df = pd.read_parquet(path)
    
    missing_cols = set(GEN_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns in gen_data.parquet: {missing_cols}")
    # out-of-service gens still carry cp0 (case500_goc), graphkit drops them too
    df = df[df["in_service"] == 1]

    keep = [
        "load_scenario_idx", "idx", "bus", "p_mw", "q_mvar", "min_p_mw", "max_p_mw",
        "min_q_mvar", "max_q_mvar",
        "cp0_eur", "cp1_eur_per_mw", "cp2_eur_per_mw2", "p_mw_dc"
    ]
    existing = [c for c in keep if c in df.columns]
    return df[existing].copy()


def load_datakit_branch(parquet_dir: Path) -> pd.DataFrame:
    path = parquet_dir / PARQUET_FILES["branch"]
    df = pd.read_parquet(path)
    keep = [
        "load_scenario_idx", "idx", "from_bus", "to_bus", "pf", "qf", "pt", "qt", 
        "Yff_r", "Yff_i", "Yft_r", "Yft_i", "Ytf_r", "Ytf_i", "Ytt_r", "Ytt_i", 
        "ang_min", "ang_max", "rate_a", "pf_dc", "pt_dc"
    ]
    existing = [c for c in keep if c in df.columns]
    return df[existing].copy()


def has_dc_columns(bus_df: pd.DataFrame, gen_df: pd.DataFrame) -> bool:
    """True if DC-OPF columns are present."""
    bus_has_dc = all(col in bus_df.columns for col in DC_BUS_COLUMNS)
    gen_has_dc = all(col in gen_df.columns for col in DC_GEN_COLUMNS)
    return bus_has_dc and gen_has_dc


def align_opf_results(
    pred_bus: pd.DataFrame,
    true_bus: pd.DataFrame,
    pred_gen: pd.DataFrame,
    true_gen: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Merge predicted and true bus/gen data (_pred, _true suffixes)."""
    bus_merged = pred_bus.merge(
        true_bus,
        on=["load_scenario_idx", "bus"],
        how="inner",
        suffixes=("_pred", "_true"),
    )
    
    gen_merged = pred_gen.merge(
        true_gen,
        on=["load_scenario_idx", "idx"],
        how="inner",
        suffixes=("_pred", "_true"),
    )
    
    # all predicted scenarios must exist in the ground truth
    pred_scenarios = set(pred_bus["load_scenario_idx"].unique())
    true_scenarios = set(true_bus["load_scenario_idx"].unique())
    
    missing_from_true = pred_scenarios - true_scenarios
    if missing_from_true:
        raise ValueError(
            f"Predicted scenarios not found in ground truth: {sorted(missing_from_true)[:5]}"
        )
    
    return bus_merged, gen_merged


def align_branch_results(
    pred_branch: pd.DataFrame,
    true_branch: pd.DataFrame,
) -> pd.DataFrame:
    """Merge predicted and true branch data, DC columns keep their names."""
    branch_merged = pred_branch.merge(
        true_branch,
        on=["load_scenario_idx", "idx"],
        how="inner",
        suffixes=("_pred", "_true"),
    )
    return branch_merged

