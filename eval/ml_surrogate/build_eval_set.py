"""
Eval sets for the 2-step surrogate arm (graphkit raw/ dirs, one per forecast model).
Input load = forecast, labels = Phase 1a OPF at the target step (origin + horizon_step),
Pd_true / Qd_true = true load for the residual.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BUS_OUT_COLS = [
    "scenario", "load_scenario_idx", "bus",
    "Pd", "Qd", "Pd_true", "Qd_true",  # forecast + true load
    "Qg", "Vm", "Va",  # labels
    "PQ", "PV", "REF", "min_vm_pu", "max_vm_pu", "GS", "BS", "vn_kv",
]
GEN_COPY_COLS = [
    "idx", "bus", "p_mw", "q_mvar", "min_p_mw", "max_p_mw",
    "min_q_mvar", "max_q_mvar", "cp0_eur", "cp1_eur_per_mw", "cp2_eur_per_mw2",
    "in_service",
]
BRANCH_COPY_COLS = [
    "idx", "from_bus", "to_bus", "pf", "qf", "pt", "qt",
    "Yff_r", "Yff_i", "Yft_r", "Yft_i", "Ytf_r", "Ytf_i", "Ytt_r", "Ytt_i",
    "tap", "ang_min", "ang_max", "rate_a", "br_status",
]


def build_parser():
    p = argparse.ArgumentParser(description="Build 2-step surrogate eval datasets.")
    p.add_argument("--data-in-dir", type=Path, required=True,
                   help="Dir of <model>.csv forecasts (phase1c_transform_forecasts.py output)")
    p.add_argument("--ground-truth-dir", type=Path, required=True,
                   help="Phase 1a raw/ dir (bus_data/gen_data/branch_data.parquet)")
    p.add_argument("--out-dir", type=Path, required=True,
                   help="Output base: <out>/<model>/<network>/raw/")
    p.add_argument("--network-name", type=str, required=True, help="e.g. case118_ieee")
    p.add_argument("--models", nargs="+", default=["xgb", "sarima", "snaive", "tgt", "true"])
    p.add_argument("--limit-scenarios", type=int, default=None,
                   help="Process only the first N flattened scenarios (debug).")
    return p


def build_bus(fc, gt_bus):
    fc = fc.copy()
    fc["target"] = fc["load_scenario_idx"].astype(int) + fc["horizon_step"].astype(int)
    m = fc.merge(
        gt_bus,
        left_on=["target", "load"], right_on=["scenario", "bus"],
        how="left", suffixes=("", "_gt"),
    )
    if m["Pd"].isna().any():
        raise ValueError("Forecast (target, bus) not found in ground truth bus_data.")
    out = pd.DataFrame({
        "scenario": m["load_scenario"].astype(int),  # 0..S-1
        "load_scenario_idx": m["target"].astype(int),  # target timestep
        "bus": m["load"].astype(int),
        "Pd": m["p_mw"].astype(float),  # forecast
        "Qd": m["q_mvar"].astype(float),
        "Pd_true": m["Pd"].astype(float),
        "Qd_true": m["Qd"].astype(float),
        "Qg": m["Qg"], "Vm": m["Vm"], "Va": m["Va"],
        "PQ": m["PQ"], "PV": m["PV"], "REF": m["REF"],
        "min_vm_pu": m["min_vm_pu"], "max_vm_pu": m["max_vm_pu"],
        "GS": m["GS"], "BS": m["BS"], "vn_kv": m["vn_kv"],
    })
    return out[BUS_OUT_COLS]


def replicate_by_target(sc_map, gt_df, copy_cols):
    """Copy Phase 1a gen/branch rows for each flat scenario."""
    m = sc_map.merge(gt_df, left_on="target", right_on="scenario", how="left", suffixes=("", "_gt"))
    out = m[["load_scenario", "target"] + copy_cols].rename(
        columns={"load_scenario": "scenario", "target": "load_scenario_idx"}
    )
    return out


def main(argv=None):
    args = build_parser().parse_args(argv)
    gt = args.ground_truth_dir
    gt_bus = pd.read_parquet(gt / "bus_data.parquet")
    gt_gen = pd.read_parquet(gt / "gen_data.parquet")
    gt_branch = pd.read_parquet(gt / "branch_data.parquet")

    for model in args.models:
        csv = args.data_in_dir / f"{model}.csv"
        if not csv.exists():
            print(f"Skip {model}: missing {csv}")
            continue
        print(f"\n=== {model} ===")
        fc = pd.read_csv(csv)
        if args.limit_scenarios is not None:
            keep = fc["load_scenario"] < args.limit_scenarios
            fc = fc[keep]

        sc_map = fc[["load_scenario", "load_scenario_idx", "horizon_step"]].drop_duplicates("load_scenario").copy()
        sc_map["target"] = sc_map["load_scenario_idx"].astype(int) + sc_map["horizon_step"].astype(int)
        sc_map = sc_map[["load_scenario", "target"]]

        bus = build_bus(fc, gt_bus)
        gen = replicate_by_target(sc_map, gt_gen, GEN_COPY_COLS)
        branch = replicate_by_target(sc_map, gt_branch, BRANCH_COPY_COLS)

        # graphkit needs scenarios 0..S-1
        n = bus["scenario"].nunique()
        assert bus["scenario"].min() == 0 and bus["scenario"].max() == n - 1, "non-contiguous scenario"

        out_raw = args.out_dir / model / args.network_name / "raw"
        out_raw.mkdir(parents=True, exist_ok=True)
        bus.to_parquet(out_raw / "bus_data.parquet", index=False)
        gen.to_parquet(out_raw / "gen_data.parquet", index=False)
        branch.to_parquet(out_raw / "branch_data.parquet", index=False)
        print(f"  scenarios={n} | bus={len(bus)} gen={len(gen)} branch={len(branch)} -> {out_raw}")

    print("\nDone.")


if __name__ == "__main__":
    main()
