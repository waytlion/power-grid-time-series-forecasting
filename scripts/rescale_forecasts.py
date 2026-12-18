"""
Exp 2: rescale per-bus Pd forecasts to a total-demand forecast before the OPF.
- Pd_i <- Pd_i * D_hat / sum_j Pd_j, per (scenario, horizon step)
- total parquet: joint run (<stem>.total.parquet, --xgb-total-target) or --total-series run (bus_id 0 = total)
- out: load_scenario_idx, bus_id, horizon_step, true, <out-col> -> phase1c (DATA_IN_PARQUET, MODELS=<out-col>)

Usage: python scripts/rescale_forecasts.py --bus-parquet <p> --bus-col xgb --total-parquet <p> \
           --out-col xgb_tot_rs_sep --out <p>
"""

import argparse

import numpy as np
import pandas as pd

KEYS = ["load_scenario_idx", "horizon_step"]


def main():
    ap = argparse.ArgumentParser(description="Rescale per-bus Pd forecasts to a total-demand forecast.")
    ap.add_argument("--bus-parquet", required=True, help="per-bus forecast parquet (phase1b output)")
    ap.add_argument("--bus-col", required=True, help="forecast column to rescale, e.g. xgb, sarima")
    ap.add_argument("--total-parquet", required=True, help="total-demand forecast parquet")
    ap.add_argument("--total-col", default="xgb", help="forecast column in the total parquet")
    ap.add_argument("--out-col", required=True, help="name of the rescaled arm, e.g. xgb_tot_rs_sep")
    ap.add_argument("--out", required=True, help="output parquet")
    a = ap.parse_args()

    bus = pd.read_parquet(a.bus_parquet, columns=KEYS + ["bus_id", "true", a.bus_col])
    tot = pd.read_parquet(a.total_parquet, columns=KEYS + ["true", a.total_col])
    tot = tot.rename(columns={"true": "tot_true", a.total_col: "tot_pred"})

    sums = bus.groupby(KEYS, sort=False)[["true", a.bus_col]].sum().reset_index()
    m = sums.merge(tot, on=KEYS, how="left", validate="one_to_one")
    if m["tot_pred"].isna().any():
        raise ValueError(f"{int(m['tot_pred'].isna().sum())} (scenario, horizon) keys missing in total parquet")
    # alignment: both truths = same realized demand
    if not np.allclose(m["tot_true"], m["true"], rtol=1e-4):
        raise ValueError(f"total truth != sum of bus truth (max rel diff "
                         f"{(m['tot_true'] / m['true'] - 1).abs().max():.2e}): misaligned parquets")
    m["factor"] = m["tot_pred"] / m[a.bus_col]
    if bus[a.bus_col].isna().any() or not (np.isfinite(m["factor"]) & (m["factor"] > 0)).all():
        raise ValueError("NaN bus forecast or non-positive/non-finite rescale factor")

    out = bus.merge(m[KEYS + ["factor"]], on=KEYS, how="left", validate="many_to_one")
    out[a.out_col] = out[a.bus_col] * out["factor"]

    # diagnostics
    q = m["factor"].quantile([0.01, 0.5, 0.99]).round(4).tolist()
    tot_mae = [(m[a.bus_col] - m["true"]).abs().mean(), (m["tot_pred"] - m["true"]).abs().mean()]
    rmse = [np.sqrt(((out[c] - out["true"]) ** 2).mean()) for c in (a.bus_col, a.out_col)]
    print(f"rows={len(out)}, keys={len(m)}, factor q01/q50/q99={q}")
    print(f"total-demand MAE [MW]: {a.bus_col} {tot_mae[0]:.3f} -> {a.out_col} {tot_mae[1]:.3f}")
    print(f"per-bus Pd RMSE [MW]: {a.bus_col} {rmse[0]:.4f} -> {a.out_col} {rmse[1]:.4f}")

    out[["load_scenario_idx", "bus_id", "horizon_step", "true", a.out_col]].to_parquet(a.out, index=False)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
