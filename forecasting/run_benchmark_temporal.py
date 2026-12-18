import argparse
import gc
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import xgboost as xgb
from sklearn.multioutput import MultiOutputRegressor
from torch.utils.data import DataLoader
import optuna
from sklearn.metrics import mean_squared_error

try:
    import cupy as cp
except ImportError:
    cp = None

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from src.data_processing import generate_cyclical_features, scale_data_selectively
from src.evaluation import (
    RollingDataset,
    get_scaling_factors,
    prepare_xgb_data,
    print_metrics,
    run_evaluation,
)
from src.models import GlobalFitLocalApplySARIMA, TinyTGT
from src.splitting import get_temporal_splits

CONFIG = {
    "START_DATE": "2019-01-01",
    "FREQUENCY": "h",
    "DATA_PATH": "../../data/data_out/Three_Years_2019-2021/case118_ieee/raw",
    "USE_SUBSET": False,
    "SUBSET_PERCENT": 0.01,
    "USE_ONLY_LOAD": True,
    "BINARY_ADJACENCY": True,
    "BATCH_SIZE": 64,
    "EPOCHS": 10,
    "INPUT_WINDOW": 336,
    "FORECAST_HORIZON": 1,
    "EVAL_HOUR": None,
    "SNAIVE_LAG": 48,
}

LOGGER = logging.getLogger(__name__)


def as_xgb_input(array, device: str):
    if device == "cuda" and cp is not None:
        return cp.asarray(array)
    return array


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run temporal benchmark.")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--use-subset", action="store_true")
    parser.add_argument("--subset-percent", type=float, default=CONFIG["SUBSET_PERCENT"])
    parser.add_argument("--epochs", type=int, default=CONFIG["EPOCHS"])
    parser.add_argument("--batch-size", type=int, default=CONFIG["BATCH_SIZE"])
    parser.add_argument("--input-window", type=int, default=CONFIG["INPUT_WINDOW"])
    parser.add_argument("--forecast-horizon", type=int, default=CONFIG["FORECAST_HORIZON"])
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--xgb-device", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--output-path", default="benchmark_results.parquet")
    parser.add_argument("--timing-output", default="timing_results.csv", help="CSV path to append timing metrics")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--skip-tgt", action="store_true", help="Skip TinyTGT training")
    parser.add_argument(
        "--xgb_input_all_opf_var",
        action="store_true",
        help="Feed all historical OPF state vars (Pd,Qd,Qg,Vm,Va) as XGB lag features. Target is Pd. Writes to the same output paths as the baseline.",
    )
    parser.add_argument(
        "--xgb_total_load_lags",
        action="store_true",
        help="Extra XGB lag channel: total demand D_t (as bus-mean Pd, Pd scaler) broadcast to every bus. Target is Pd.",
    )
    parser.add_argument(
        "--xgb-params",
        default=None,
        help="JSON of tuned XGB params -> skip Optuna (fixed-param ablations). Tuned params are always written to "
             "<output-path stem>.xgb_params.json.",
    )
    parser.add_argument(
        "--xgb-total-target",
        action="store_true",
        help="Joint total forecast: virtual bus N (Pd channel := D channel) as extra XGB row per timestep; "
             "its forecast (total demand [MW]) -> <output-path stem>.total.parquet. Needs --xgb_total_load_lags.",
    )
    parser.add_argument(
        "--total-series",
        action="store_true",
        help="Forecast total demand only: load matrix -> its row sum (one 'bus'); output bus_id 0 = total [MW].",
    )
    parser.add_argument(
        "--target",
        choices=["Pd", "Pg", "Vm"],
        default="Pd",
        help="Forecast target (exp 1, direct dispatch). Pg: in-service gens, output bus_id = position in sorted gen "
             "idx; Vm: all buses. Lags = own target (+ --xgb_total_load_lags, still from Pd).",
    )
    parser.add_argument("--save-model", action="store_true", help="Save XGB booster to <output-path stem>.xgb_model.ubj")
    parser.add_argument("--skip-sarima", action="store_true", help="Skip SARIMA training and evaluation")
    parser.add_argument(
        "--no-time-feats",
        action="store_true",
        help="Drop the 6 cyclical calendar channels from the input tensor (XGB ablation; "
             "SARIMA is unaffected since it only ever sees the Pd channel).",
    )
    parser.add_argument("--n-jobs", type=int, default=1, help="Number of jobs for XGBoost")
    parser.add_argument(
        "--sarima-fit-hours",
        type=int,
        default=26_280,
        help="Max training hours fed to SARIMA fit (default 26280 = 3 years). "
             "Use None-equivalent 0 to use ALL training data (may OOM on long series).",
    )
    return parser.parse_args()



def xgb_fixed_params(xgb_device, seed, n_jobs=1):
    return {
        "objective": "reg:squarederror",
        "multi_strategy": "multi_output_tree",
        "device": xgb_device,
        "tree_method": "hist",
        "random_state": seed,
        "n_jobs": n_jobs
    }


def run_xgb_hyperparam_opt(X_train, Y_train, X_val, Y_val, xgb_device, seed, n_jobs=1):
    fixed_params = xgb_fixed_params(xgb_device, seed, n_jobs)
    def objective(trial):
        tunable_params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 5.0, log=True),
        }
        full_params = {**fixed_params, **tunable_params}
        model = xgb.XGBRegressor(**full_params)
        X_val_eval = as_xgb_input(X_val, xgb_device)
        
        model.fit(X_train, Y_train)
        preds = model.predict(X_val_eval)
        
        rmse = np.sqrt(mean_squared_error(Y_val, preds))
        return rmse

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=20)
    
    LOGGER.info("Optuna opt complete. Best val RMSE: %.6f", study.best_value)
    return {**fixed_params, **study.best_params}

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    if args.xgb_total_target and (not args.xgb_total_load_lags or args.xgb_input_all_opf_var):
        raise ValueError("--xgb-total-target needs --xgb_total_load_lags and no --xgb_input_all_opf_var")
    if args.total_series and (args.xgb_total_load_lags or args.xgb_input_all_opf_var):
        raise ValueError("--total-series is a single series: no extra lag channels")
    if args.target != "Pd" and (args.xgb_input_all_opf_var or args.xgb_total_target or args.total_series):
        raise ValueError("--target Pg/Vm: own-target lags (+ --xgb_total_load_lags) only")

    train_times = {"xgb": 0.0, "tgt": 0.0, "sarima": 0.0}

    config = CONFIG.copy()
    if args.data_path is not None:
        config["DATA_PATH"] = args.data_path
    config["USE_SUBSET"] = bool(args.use_subset)
    config["SUBSET_PERCENT"] = float(args.subset_percent)
    config["EPOCHS"] = int(args.epochs)
    config["BATCH_SIZE"] = int(args.batch_size)
    config["INPUT_WINDOW"] = int(args.input_window)
    config["FORECAST_HORIZON"] = int(args.forecast_horizon)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.xgb_device:
        xgb_device = args.xgb_device
    else:
        xgb_device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.seed is not None:
        set_seed(args.seed)
        LOGGER.info("Seed set to %s", args.seed)

    LOGGER.info("Device: %s", device)

    data_source = "cli" if args.data_path is not None else "default"
    resolved_data_path = Path(config["DATA_PATH"]).expanduser().resolve()
    LOGGER.info("Using DATA_PATH (source=%s): %s", data_source, resolved_data_path)

    data_path = resolved_data_path
    if not data_path.exists():
        raise FileNotFoundError(f"Data path not found: {data_path}")

    bus_df = pd.read_parquet(data_path / "bus_data.parquet")
    branch_df = pd.read_parquet(data_path / "branch_data.parquet")

    structure = branch_df[branch_df["load_scenario_idx"] == 0].sort_values("idx")
    edge_index = list(structure[["from_bus", "to_bus"]].itertuples(index=False, name=None))

    m = len(edge_index)
    n = bus_df["bus"].nunique()
    LOGGER.info("Topology loaded: n=%s nodes, m=%s edges", n, m)

    XGB_FULLSTATE_COLS = ["Qd", "Qg", "Vm", "Va"] if args.xgb_input_all_opf_var else []
    config["n_state"] = len(XGB_FULLSTATE_COLS) + int(args.xgb_total_load_lags)

    pd_pivot = bus_df.pivot(index="load_scenario_idx", columns="bus", values="Pd").fillna(0)
    flows_pivot = branch_df.pivot(index="load_scenario_idx", columns="idx", values="pf").fillna(0)
    if args.target == "Pg":
        gen_df = pd.read_parquet(data_path / "gen_data.parquet", columns=["load_scenario_idx", "idx", "p_mw", "in_service"])
        loads_pivot = gen_df[gen_df.in_service == 1].pivot(index="load_scenario_idx", columns="idx", values="p_mw")
    elif args.target == "Vm":
        loads_pivot = bus_df.pivot(index="load_scenario_idx", columns="bus", values="Vm")
    else:
        loads_pivot = pd_pivot
    assert loads_pivot.index.equals(pd_pivot.index) and not loads_pivot.isna().any().any(), "incomplete target grid"

    pd_matrix = pd_pivot.values.astype(np.float32)  # source of the total-load lags
    loads_matrix = loads_pivot.values.astype(np.float32)
    if args.total_series:
        loads_matrix = loads_matrix.sum(axis=1, keepdims=True)  # one 'bus' = total demand
    flows_matrix = flows_pivot.values.astype(np.float32)
    LOGGER.info("Matrix shapes: loads=%s, flows=%s", loads_matrix.shape, flows_matrix.shape)

    state_matrix = None
    if len(XGB_FULLSTATE_COLS):
        state_matrix = np.stack(
            [bus_df.pivot(index="load_scenario_idx", columns="bus", values=c).fillna(0).values.astype(np.float32)
             for c in XGB_FULLSTATE_COLS],
            axis=2,
        )
        LOGGER.info("Full-state channels %s stacked: shape=%s", XGB_FULLSTATE_COLS, state_matrix.shape)

    if config["USE_SUBSET"]:
        subset_size = int(len(loads_matrix) * config["SUBSET_PERCENT"])
        loads_matrix = loads_matrix[:subset_size]
        pd_matrix = pd_matrix[:subset_size]
        flows_matrix = flows_matrix[:subset_size]
        if state_matrix is not None:
            state_matrix = state_matrix[:subset_size]
        LOGGER.info("Using subset: %s samples (%.1f%%)", subset_size, config["SUBSET_PERCENT"] * 100)

    A = np.zeros((n, n), dtype=bool)
    for i, j in edge_index:
        A[i, j] = True
        A[j, i] = True
    for i in range(n):
        A[i, i] = True
    A_mask = torch.from_numpy(A).to(device)

    T = loads_matrix.shape[0]
    time_features_global = generate_cyclical_features(
        T, config["START_DATE"], config["FREQUENCY"]
    )
    LOGGER.info("Time features generated with shape=%s", time_features_global.shape)

    load_tensor = loads_matrix[:, :, np.newaxis]
    time_tensor_expanded = np.broadcast_to(
        time_features_global[:, np.newaxis, :],
        (time_features_global.shape[0], loads_matrix.shape[1], time_features_global.shape[1]),
    )
    # channels: Pd, state channels, time features
    time_channels = [] if args.no_time_feats else [time_tensor_expanded]
    channels = [load_tensor] + ([state_matrix] if state_matrix is not None else []) + time_channels
    X = np.concatenate(channels, axis=2)
    LOGGER.info("Final input tensor shape=%s (time, buses, features)", X.shape)
    if args.no_time_feats:
        LOGGER.info("--no-time-feats set: cyclical calendar channels dropped from input tensor")

    train_idx, val_idx, test_idx = get_temporal_splits(T)
    LOGGER.info("Split sizes: train=%s, val=%s, test=%s", len(train_idx), len(val_idx), len(test_idx))

    scaled_tensor, scaler = scale_data_selectively(X, train_idx)
    if args.xgb_total_load_lags:
        # scaled bus-mean Pd (total load), added as last lag channel; target Pg/Vm -> own Pd scaler
        pd_scaled = (scaled_tensor[:, :, :1] if args.target == "Pd"
                     else scale_data_selectively(pd_matrix[:, :, np.newaxis], train_idx)[0])
        d_ch = np.broadcast_to(pd_scaled.mean(axis=1, keepdims=True), (T, scaled_tensor.shape[1], 1))
        k = config["n_state"]
        scaled_tensor = np.concatenate([scaled_tensor[:, :, :k], d_ch, scaled_tensor[:, :, k:]], axis=2)
        LOGGER.info("Total-load lag channel added at index %s: shape=%s", k, scaled_tensor.shape)
    if args.xgb_total_target:
        # virtual bus n: Pd channel := D channel (lags + target), time feats of bus 0
        v = scaled_tensor[:, :1].copy()
        v[:, :, 0] = v[:, :, config["n_state"]]
        scaled_tensor = np.concatenate([scaled_tensor, v], axis=1)
        LOGGER.info("Virtual total-demand bus added at index %s: shape=%s", n, scaled_tensor.shape)
    LOGGER.info("Scaled mean (load)=%.4f", scaled_tensor[:, :, 0].mean())
    if not args.no_time_feats:
        LOGGER.info(
            "Scaled mean (hour_sin)=%.4f (expected near 0 but unscaled)",
            scaled_tensor[:, :, 1 + config["n_state"]].mean(),
        )

    train_dataset = RollingDataset(
        scaled_tensor, train_idx, config["INPUT_WINDOW"], config["FORECAST_HORIZON"]
    )
    val_dataset = RollingDataset(
        scaled_tensor, val_idx, config["INPUT_WINDOW"], config["FORECAST_HORIZON"]
    )

    generator = None
    if args.seed is not None:
        generator = torch.Generator()
        generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["BATCH_SIZE"],
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["BATCH_SIZE"],
        shuffle=False,
        generator=generator,
    )

    x_batch, y_batch = next(iter(train_loader))
    LOGGER.info("Batch shapes: X=%s, Y=%s", x_batch.shape, y_batch.shape)

    X_train_xgb, Y_train_xgb = prepare_xgb_data(
        scaled_tensor,
        train_idx,
        config["INPUT_WINDOW"],
        config["FORECAST_HORIZON"],
        step_size=1,
        n_state=config["n_state"],
    )
    LOGGER.info("XGB training data shape=%s", X_train_xgb.shape)
    if args.xgb_params:
        # tuned params from file, device/seed/n_jobs from this run
        t0_xgb = time.time()
        best_params = {**json.loads(Path(args.xgb_params).read_text()),
                       **xgb_fixed_params(xgb_device, args.seed, args.n_jobs)}
    else:
        X_val_xgb, Y_val_xgb = prepare_xgb_data(
            scaled_tensor,
            val_idx,
            config["INPUT_WINDOW"],
            config["FORECAST_HORIZON"],
            step_size=1,
            n_state=config["n_state"],
        )

        # HPO on train/val
        t0_xgb = time.time()
        best_params = run_xgb_hyperparam_opt(
            X_train_xgb, Y_train_xgb, 
            X_val_xgb, Y_val_xgb, 
            xgb_device=xgb_device, seed=args.seed, n_jobs=args.n_jobs
        )

        del X_val_xgb
        del Y_val_xgb
        gc.collect()
    params_path = Path(args.output_path).with_suffix(".xgb_params.json")
    params_path.write_text(json.dumps(best_params, indent=1))
    LOGGER.info("XGB params %s -> %s", best_params, params_path)

    # final model
    xgb_model = xgb.XGBRegressor(**best_params)

    LOGGER.info("Training XGBoost model with HPO params...")
    xgb_model.fit(X_train_xgb, Y_train_xgb)
    train_times["xgb"] = time.time() - t0_xgb
    if args.save_model:
        model_path = Path(args.output_path).with_suffix(".xgb_model.ubj")
        xgb_model.save_model(model_path)
        LOGGER.info("XGB model -> %s", model_path)

    LOGGER.info("XGBoost training complete")
    del X_train_xgb
    del Y_train_xgb
    gc.collect()
    torch.cuda.empty_cache()

    tgt_model = None
    if (args.xgb_input_all_opf_var or args.xgb_total_load_lags) and not args.skip_tgt:
        LOGGER.info("XGB lag channels widened: skipping TinyTGT (fixed in_feat incompatible with widened state tensor)")
    if args.no_time_feats and not args.skip_tgt:
        LOGGER.info("--no-time-feats set: skipping TinyTGT (fixed in_feat=7 incompatible with narrowed tensor)")
    if not args.skip_tgt and not args.xgb_input_all_opf_var and not args.xgb_total_load_lags and not args.no_time_feats:
        tgt_model = TinyTGT(
            n_nodes=14,
            d_model=64,
            n_heads=4,
            in_feat=7,
            out_steps=config["FORECAST_HORIZON"],
        ).to(device)
        opt = optim.Adam(tgt_model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()

        t0_tgt = time.time()
        for ep in range(1, config["EPOCHS"] + 1):
            tgt_model.train()
            train_loss, batch_count = 0.0, 0

            for xb, yb in train_loader:
                xb = xb.float().to(device)
                yb = yb.float().to(device)

                opt.zero_grad()
                yhat = tgt_model(xb, A_mask)
                loss = loss_fn(yhat, yb[..., 0])
                loss.backward()
                opt.step()

                train_loss += loss.item()
                batch_count += 1

            tgt_model.eval()
            val_loss, val_batches = 0.0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.float().to(device)
                    y_true = yb[..., 0].float().to(device)
                    yhat = tgt_model(xb, A_mask)
                    val_loss += loss_fn(yhat, y_true).item()
                    val_batches += 1

            LOGGER.info(
                "Epoch %s: train_mse=%.6f | val_mse=%.6f",
                ep,
                train_loss / batch_count,
                val_loss / val_batches,
            )
        train_times["tgt"] = time.time() - t0_tgt
    else:
        LOGGER.info("Skipping TinyTGT training (--skip-tgt flag set)")

    sarima_model = None
    if not args.skip_sarima:
        sarima_model = GlobalFitLocalApplySARIMA(order=(2, 0, 0), seasonal_order=(1, 0, 1, 24), n_jobs=args.n_jobs)
        sarima_fit_hours = args.sarima_fit_hours if args.sarima_fit_hours > 0 else None
        LOGGER.info(
            "SARIMA fit window: %s hours (%s)",
            sarima_fit_hours,
            f"{sarima_fit_hours / 8760:.1f} years" if sarima_fit_hours else "ALL training data",
        )
        t0_sarima = time.time()
        sarima_model.fit(scaled_tensor.astype(np.float32), train_idx, max_fit_hours=sarima_fit_hours)
        train_times["sarima"] = time.time() - t0_sarima
    else:
        LOGGER.info("Skipping SARIMA training (--skip-sarima flag set)")

    denom_mae, denom_mse = get_scaling_factors(scaled_tensor[:, :n], train_idx, scaler, m=24)
    LOGGER.info("Scaling baseline (train): MAE=%.4f, MSE=%.4f", denom_mae, denom_mse)

    results, starts, infer_times = run_evaluation(
        scaled_tensor,
        test_idx,
        xgb_model,
        tgt_model,
        sarima_model,
        A_mask,
        scaler,
        config,
        device=device,
    )
    total = None
    if args.xgb_total_target:
        # split off virtual bus n: bus-mean Pd [MW] -> total = n * mean
        total = {m: n * results[m][:, n, :] for m in ("true", "xgb")}
        results = {m: r[:, :n] for m, r in results.items()}

    n_evals, n_buses, n_horizon = results["true"].shape
    scenario_indices = loads_pivot.index.values

    data_list = []
    for eval_idx, t in enumerate(starts):
        scenario_id = scenario_indices[t]
        for bus_id in range(n_buses):
            for h in range(n_horizon):
                row = {
                    "load_scenario_idx": scenario_id,
                    "bus_id": bus_id,
                    "horizon_step": h,
                    "true": results["true"][eval_idx, bus_id, h],
                    "xgb": results["xgb"][eval_idx, bus_id, h],
                    "snaive": results["snaive"][eval_idx, bus_id, h],
                }
                if "tgt" in results:
                    row["tgt"] = results["tgt"][eval_idx, bus_id, h]
                if "sarima" in results:
                    row["sarima"] = results["sarima"][eval_idx, bus_id, h]
                data_list.append(row)

    df_results = pd.DataFrame(data_list)
    df_results.to_parquet(args.output_path, index=False, compression="snappy")
    LOGGER.info("Results saved to %s", args.output_path)
    LOGGER.info("Result shape=%s", df_results.shape)
    LOGGER.info("Preview:\n%s", df_results.head().to_string(index=False))
    if total is not None:
        total_path = Path(args.output_path).with_suffix(".total.parquet")
        pd.DataFrame([
            {"load_scenario_idx": scenario_indices[t], "horizon_step": h,
             "true": total["true"][i, h], "xgb": total["xgb"][i, h]}
            for i, t in enumerate(starts) for h in range(n_horizon)
        ]).to_parquet(total_path, index=False)
        LOGGER.info("Total-demand forecast -> %s", total_path)

    print_metrics(results, denom_mae, denom_mse)

    case_name = resolved_data_path.parent.name
    horizon = config["FORECAST_HORIZON"]

    train_timesteps = len(train_idx)
    val_timesteps = len(val_idx)
    test_timesteps = len(starts)
    
    n_train_samples = train_timesteps * n_buses
    n_infer_samples = test_timesteps * n_buses
    
    timing_data = {
        "case": [case_name],
        "forecast_horizon": [horizon],
        "n_buses": [n_buses],
        "train_timesteps": [train_timesteps],
        "val_timesteps": [val_timesteps],
        "test_timesteps": [test_timesteps],
        "xgb_train_time": [train_times["xgb"]],
        "tgt_train_time": [train_times["tgt"]],
        "sarima_train_time": [train_times["sarima"]],
        "xgb_infer_time": [infer_times["xgb"]],
        "tgt_infer_time": [infer_times["tgt"]],
        "sarima_infer_time": [infer_times["sarima"]],
        "xgb_amortized_train": [train_times["xgb"] / n_train_samples if n_train_samples > 0 else 0],
        "tgt_amortized_train": [train_times["tgt"] / n_train_samples if n_train_samples > 0 else 0],
        "sarima_amortized_train": [train_times["sarima"] / n_train_samples if n_train_samples > 0 else 0],
        "xgb_amortized_infer": [infer_times["xgb"] / n_infer_samples if n_infer_samples > 0 else 0],
        "tgt_amortized_infer": [infer_times["tgt"] / n_infer_samples if n_infer_samples > 0 else 0],
        "sarima_amortized_infer": [infer_times["sarima"] / n_infer_samples if n_infer_samples > 0 else 0],
        # per dispatch = per timestep (whole grid)
        "xgb_infer_per_scenario": [infer_times["xgb"] / test_timesteps if test_timesteps > 0 else 0],
        "tgt_infer_per_scenario": [infer_times["tgt"] / test_timesteps if test_timesteps > 0 else 0],
        "sarima_infer_per_scenario": [infer_times["sarima"] / test_timesteps if test_timesteps > 0 else 0],
    }
    
    df_timing = pd.DataFrame(timing_data)
    timing_output = Path(args.timing_output).resolve()
    timing_output.parent.mkdir(parents=True, exist_ok=True)
    
    if timing_output.exists():
        with open(timing_output) as f:
            existing_cols = f.readline().strip().split(",")
        if existing_cols != list(df_timing.columns):
            raise RuntimeError(
                f"{timing_output} has a different column schema than this run "
                f"(existing: {existing_cols}, new: {list(df_timing.columns)}). "
                "Archive the old file before writing under the new schema."
            )
        df_timing.to_csv(timing_output, mode='a', header=False, index=False)
    else:
        df_timing.to_csv(timing_output, mode='w', header=True, index=False)
        
    LOGGER.info("Timing results appended to %s", timing_output)

    gc.collect()


if __name__ == "__main__":
    main()
